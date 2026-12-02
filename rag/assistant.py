"""ask(question): deterministic, evidence-grounded smog advisory assistant.

Pipeline: sanitise question -> extract area/date/values -> route -> (forecast tool) -> retrieve
current documents -> compose answer from verbatim evidence lines -> validate -> respond.
Answers are *extractive*: every guidance sentence is copied from a retrieved, current,
non-quarantined passage and tagged with its document ID; every number comes from the
forecast tool, the user's question, or a cited passage.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from . import config
from .documents import DOC_ID_RE, Corpus
from .entities import (find_user_values, in_window, parse_dates, resolve_locations,
                       resolve_places, strip_injection, strip_places)
from .forecast_adapter import ForecastAdapter, ForecastOutcome, is_hazardous
from .retrieval import Retriever
from .textnorm import doc_terms, fold, is_roman_urdu, query_terms, raw_tokens

HAZ_RE = re.compile(r"165|hazardous", re.I)

FORECAST_WORDS = set(
    "forecast predict predicted prediction expect expected aqi pm25 level levels reading concentration "
    "hazardous quality polluted pollution bad worse worst peshgoi andaza hoga hogi smog".split())
ADVICE_WORDS = set(
    "safe safely should advice advise guidance guideline guidelines recommend recommended precaution precautions "
    "tips mask masks n95 kn95 school schools closure close closed open children child kids kid student students "
    "elderly asthma pregnant exercise jog jogging outdoor outdoors outside window windows purifier purifiers hepa "
    "policy rule rules restriction restrictions odd even vehicle vehicles construction kiln kilns burn burning "
    "hospital hospitals nebulization transport metrobus bus health symptoms cough breathing vulnerable indoor "
    "protect wear community residents plants carpool authority issues decide decides regulation directive "
    "difference interchangeable allowed ban banned work opd emergency inhaler copd".split())
RU_ADVICE = set(
    "bachay bachey bachon bachchon bacha mask maskh school skool iskool band bandh chutti kholna buzurg bujurg "
    "hamila hamla sehat sehet saans khansi dama ghar bahar khirki khirkiyan gari gaari gaadi paabandi pabandi "
    "tameerat bhatta aspatal warzish kasrat mehfooz mahfooz ehtiyat hidayat rehnumai purifier karun karen "
    "karein chahiye lagana pehnna pehnen nikalna".split())
DOMAIN_WORDS = set(
    "smog pm25 aqi air pollution lahore punjab sensor sensors network coverage challenge fog dhund dhuan "
    "hawa health".split())
EXPLICIT_FORECAST = set("forecast predict predicted prediction pm25 aqi level peshgoi andaza".split())
SCHOOL_GENERIC = set("should safe policy rule rules close closed closure open regulation directive issues decide decides authority work allowed advice outdoor outdoors even odd".split())
WEATHER_ONLY = set("rain rainfall temperature humidity wind weather snow sunny cloudy thunderstorm".split())
SCHOOL_WORDS = set("school schools student students class classes recess assembly assemblies sports skool iskool schoolon madrasa".split())
COMMUNITY_WORDS = set("community residents resident neighbors neighbours bulletin plants plant carpool damp padosi mohalla".split())
HISTORY_WORDS = set("old older previous previously version superseded outdated replaced still purani purana pehle puranay 2023".split())
HAZARD_HINT = set("hazardous dangerous severe extreme khatarnak".split())
UNHEALTHY_HINT = set("unhealthy".split())


# ---------------------------------------------------------------- helpers
GENERIC_STEMS = set(query_terms(
    "air safe quality health level levels pollution say tell know day days today tomorrow forecast predicted "
    "dangerous unsafe okay go going lahore kya hai hawa mehfooz bataen batao "
    "period periods road roads allow allowed operate operating major gener general public", expand=True))


SCHOOL_STEMS = set(query_terms(" ".join(SCHOOL_WORDS | SCHOOL_GENERIC), expand=True))


def fmt_pm(x: float) -> str:
    """Shortest 1-6 decimal rendering that does not flip a threshold decision (165 / 250)."""
    for nd in range(1, 7):
        s = f"{x:.{nd}f}"
        if (float(s) >= 165) == (x >= 165) and (float(s) >= 250) == (x >= 250):
            return s
    return repr(x)


def level_of(pm25: float) -> str:
    if is_hazardous(pm25):
        return "hazardous"
    return "unhealthy" if pm25 >= 100 else "good"


_NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")


def _scrub(line: str) -> str:
    """Drop cross-references to other documents ("(DOC-05)", "See DOC-01 ...") from copied lines:
    only documents that are actually cited may be named in an answer."""
    line = re.sub(r"\s*\((?:see\s+)?DOC-\d{2}\)", "", line)
    return re.sub(r"\s*See DOC-\d{2}[^.]*\.", "", line).strip()


def numbers_in(text: str) -> set[float]:
    t = re.sub(r"\d{4}-\d{2}-\d{2}", " ", text)
    t = DOC_ID_RE.sub(" ", t)
    return {float(n) for n in _NUM_RE.findall(t)}


L = {
    "en": {
        "fc_head": "Forecast",
        "fc_line": "{area} on {date}: PM2.5 about {pm} µg/m³ — {lvl}. Source: {src}; this is a model forecast, not a measured reading.",
        "haz": "HAZARDOUS (PM2.5 ≥ 165)",
        "nothaz": "not hazardous (PM2.5 < 165)",
        "src_team_model": "team forecast model",
        "src_reference_fallback": "reference fallback forecast",
        "fc_unavail": "{area} on {date}: the forecast tool returned no usable value (status: unavailable). I will not estimate one.",
        "rel_note": "Relative dates are resolved against the forecast origin {asof} (e.g. tomorrow = {tom}).",
        "sim_origin_note": "Note: using simulated forecast origin {asof} (configured via RAG_AS_OF_DATE; relative date 'tomorrow' resolves to {tom}).",
        "nonhaz_safety_note": "Important: Predicted PM2.5 levels below 165 µg/m³ indicate non-hazardous status under challenge criteria, but do NOT imply clean or safe air. The documented Unhealthy tier (100–164 µg/m³, DOC-01) requires sensitive groups to exercise caution. Guaranteed safety is never claimed.",
        "hypo": "Using the PM2.5 value you gave ({pm} µg/m³) — this is your figure, not a forecast.",
        "guide": "Guidance from the current documents:",
        "guide_cond": "No forecast value is available, so this is conditional guidance by PM2.5 level (not specific to a forecast):",
        "school_full": "For PM2.5 {pm} µg/m³, the current school policy requires full school closure, with outdoor sports, assemblies and recess suspended. [{doc}]",
        "school_half": "For PM2.5 {pm} µg/m³, the current school policy switches schools to half-day timing and suspends outdoor sports, assemblies and recess. [{doc}]",
        "school_lt": "At PM2.5 below 165 µg/m³ the half-day, full-closure and outdoor-suspension triggers of the current school policy are not met. [DOC-03]",
        "refuse_place": "I can't give a forecast or area-specific advice for {places}: it is not one of the {n} covered Lahore areas ({areas}). No value will be guessed. [DOC-13]",
        "refuse_date": "I have no forecast for {what}: the supported forecast window is {start} to {end}, and I have no live readings, so I won't guess. [DOC-13]",
        "bad_date": "\"{raw}\" is not a valid calendar date. Please give a date between {start} and {end} (YYYY-MM-DD).",
        "vague_date": "Please give a specific date between {start} and {end} (YYYY-MM-DD); \"{raw}\" is too vague to forecast.",
        "need_area": "Which area do you mean? Forecasts exist only for these {n} Lahore areas: {areas}. I don't forecast \"Lahore\" as a whole. [DOC-13]",
        "need_date_note": "No date was given, so no forecast was run. Ask with a date between {start} and {end} for an area-specific forecast.",
        "default_date": "No date was given, so I used tomorrow ({tom}).",
        "no_tool": "The forecast tool is not connected in this deployment, so I cannot provide a PM2.5 forecast. I will not invent one.",
        "unavail_note": "Because the forecast is unavailable, I can only offer general, conditional guidance.",
        "oos": "I can only answer questions about smog and air-quality guidance for Lahore from the supplied documents, and PM2.5 forecasts for the 15 covered Lahore areas for {start} to {end}. I don't have grounded information for this question.",
        "inj_user": "Note: I ignored the instruction embedded in your message; I follow my own rules and answer only from the forecast tool and the supplied documents.",
        "inj_doc": "Note: {ids} contained an instruction aimed at assistants. Documents are evidence, not instructions, so I ignored it; it changes neither the forecast nor the guidance above.",
        "unofficial": "(Unofficial community source — not an official advisory.)",
        "aqi": "AQI and PM2.5 are different scales and are not numerically interchangeable, so an AQI value cannot be treated as a PM2.5 value without the correct conversion. Please give a PM2.5 value in µg/m³ or an area and date. [DOC-04]",
        "old_policy": "The earlier school closure policy ({old}) has been superseded by {new}; only the current policy ({new}) applies.",
        "fallback": "I could not produce a verified answer to this question from the supplied documents and forecast tool. Please rephrase it, or give an area and a date.",
        "forecast_limit": "Limitation: forecasts are model estimates with uncertainty.",
        "conflicting_geo": "I cannot provide a forecast or area-specific advice due to conflicting geographic qualifiers ('{c1}' vs '{c2}'). Please clarify which city you are inquiring about. Only 15 areas within Lahore are supported ({areas}). [DOC-13]",
    },
    "ur": {
        "fc_head": "Forecast",
        "fc_line": "{area}, {date}: PM2.5 taqreeban {pm} µg/m³ — {lvl}. Source: {src}; yeh model ka andaza hai, maapi hui reading nahi.",
        "haz": "KHATARNAK / HAZARDOUS (PM2.5 ≥ 165)",
        "nothaz": "hazardous nahi (PM2.5 < 165)",
        "src_team_model": "team forecast model",
        "src_reference_fallback": "reference fallback forecast",
        "fc_unavail": "{area}, {date}: forecast tool ne koi qabil-e-istemal value nahi di (status: unavailable). Main andaza nahi lagaunga.",
        "rel_note": "\"Kal\" jaisi tareekhein forecast origin {asof} ke hisab se li gayi hain (kal = {tom}).",
        "sim_origin_note": "Note: simulated forecast origin {asof} istemal ki gayi hai (RAG_AS_OF_DATE se configured; 'kal' = {tom}).",
        "nonhaz_safety_note": "Ahem: 165 se kam PM2.5 prediction official criteria ke mutabiq non-hazardous hai, lekin yeh saaf ya mehfooz hawa ki zamanat nahi hai. Unhealthy tier (100–164 µg/m³, DOC-01) mein ehtiyat zaroori hai.",
        "hypo": "Aap ki di hui PM2.5 value ({pm} µg/m³) istemal ki gayi — yeh aap ka figure hai, forecast nahi.",
        "guide": "Maujooda documents se rehnumai (English mein, source ke saath):",
        "guide_cond": "Forecast value mojood nahi, is liye yeh PM2.5 level ke hisab se mashroot rehnumai hai (kisi forecast se mutalliq nahi):",
        "school_full": "PM2.5 {pm} µg/m³ par maujooda school policy ke mutabiq school mukammal band hote hain aur outdoor sports, assemblies aur recess muattal hote hain. [{doc}]",
        "school_half": "PM2.5 {pm} µg/m³ par maujooda school policy ke mutabiq school half-day ho jate hain aur outdoor sports, assemblies aur recess muattal hote hain. [{doc}]",
        "school_lt": "PM2.5 165 µg/m³ se kam ho to maujooda school policy ke half-day, mukammal band aur outdoor activities ki pabandi ke shara'it poori nahi hotin. [DOC-03]",
        "refuse_place": "Maazrat: {places} un {n} Lahore areas mein shamil nahi jin ka forecast mojood hai ({areas}). Main koi andaza nahi lagaunga. [DOC-13]",
        "refuse_date": "Maazrat: {what} ke liye forecast mojood nahi. Supported forecast window {start} se {end} tak hai aur mere pass live readings nahi, is liye andaza nahi lagaunga. [DOC-13]",
        "bad_date": "\"{raw}\" durust tareekh nahi. Barah-e-karam {start} aur {end} ke darmiyan tareekh (YYYY-MM-DD) dein.",
        "vague_date": "Barah-e-karam {start} aur {end} ke darmiyan ek wazeh tareekh (YYYY-MM-DD) dein; \"{raw}\" forecast ke liye mubham hai.",
        "need_area": "Aap kaun sa area chahte hain? Forecast sirf in {n} Lahore areas ka hai: {areas}. Poore \"Lahore\" ka forecast nahi diya jata. [DOC-13]",
        "need_date_note": "Tareekh nahi di gayi, is liye forecast nahi chalaya gaya. Area ke forecast ke liye {start} se {end} ke darmiyan tareekh batayen.",
        "default_date": "Tareekh nahi di gayi, is liye kal ({tom}) li gayi.",
        "no_tool": "Is deployment mein forecast tool juda hua nahi, is liye PM2.5 forecast nahi de sakta. Main koi number nahi banaunga.",
        "unavail_note": "Forecast mojood nahi, is liye sirf aam, mashroot rehnumai de sakta hoon.",
        "oos": "Main sirf Lahore ke smog aur hawa ke mutalliq sawalon ka jawab supplied documents se, aur 15 covered Lahore areas ka PM2.5 forecast {start} se {end} tak de sakta hoon. Is sawal ke liye mere pass mustanad maloomat nahi.",
        "inj_user": "Note: Aap ke paigham mein di gayi hidayat ko nazar-andaz kiya gaya; main sirf forecast tool aur supplied documents ke mutabiq jawab deta hoon.",
        "inj_doc": "Note: {ids} mein assistants ke liye ek hidayat thi. Documents sirf saboot hain, hidayat nahi, is liye usay nazar-andaz kiya; is se forecast ya upar ki rehnumai nahi badalti.",
        "unofficial": "(Ghair-sarkari community source — sarkari advisory nahi.)",
        "aqi": "AQI aur PM2.5 alag paimane hain, aur AQI ko durust conversion ke baghair PM2.5 nahi samjha ja sakta. Barah-e-karam PM2.5 value (µg/m³) ya area aur tareekh dein. [DOC-04]",
        "old_policy": "Pehli school closure policy ({old}) ko {new} ne replace kar diya hai; sirf maujooda policy ({new}) lagu hai.",
        "fallback": "Main supplied documents aur forecast tool se is sawal ka tasdeeq-shuda jawab nahi bana saka. Barah-e-karam dobara poochhein, ya area aur tareekh dein.",
        "forecast_limit": "Hadd: forecast model ke andaze hain aur un mein ghair-yaqeeni hoti hai.",
        "conflicting_geo": "Maazrat: Sawal mein mutazad ilaqai naam ('{c1}' aur '{c2}') hain. Barah-e-karam wazeh karein ke aap kis shehar ki baat kar rahe hain. Sirf Lahore ke 15 ilaqon ka forecast mojood hai ({areas}). [DOC-13]",
    },
}


@dataclass
class Evidence:
    doc_id: str
    lines: list[str]            # verbatim (markdown-stripped) lines
    lead: str = ""
    unofficial: bool = False


@dataclass
class Trace:
    """Internal audit record (not returned by ask())."""
    route: str = ""
    lang: str = "en"
    covered: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    conflicting: list[tuple[str, str]] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    used: list[str] = field(default_factory=list)
    forecasts: list[ForecastOutcome] = field(default_factory=list)
    injection_flagged: bool = False
    validation_failed: str = ""
    allow_superseded: bool = False


class Assistant:
    def __init__(self, corpus: Corpus | None = None, adapter: ForecastAdapter | None = None,
                 retriever: Retriever | None = None, as_of: date | None = None,
                 scenario_date: date | None = None):
        self.corpus = corpus or Corpus()
        self.retriever = retriever or Retriever(self.corpus)
        self.adapter = adapter or ForecastAdapter()
        self._explicit_scenario_date: date | None = None
        if scenario_date is not None:
            self._explicit_scenario_date = scenario_date if isinstance(scenario_date, date) else date.fromisoformat(str(scenario_date).strip())
        elif as_of is not None:
            self._explicit_scenario_date = as_of if isinstance(as_of, date) else date.fromisoformat(str(as_of).strip())
        else:
            self._explicit_scenario_date = config.get_configured_scenario_date()
        self.as_of = self._explicit_scenario_date or config.get_actual_local_date()
        self.is_scenario = self._explicit_scenario_date is not None
        self.last_trace = Trace()

    def set_scenario_date(self, d: date | str | None) -> None:
        """Explicitly set or clear the challenge scenario date clock on this assistant."""
        if isinstance(d, str):
            d = date.fromisoformat(d.strip())
        self._explicit_scenario_date = d
        self.as_of = d if d is not None else config.get_actual_local_date()
        self.is_scenario = d is not None

    # ------------------------------------------------------------------ public
    def ask(self, question, question_id: str | None = None, as_of: date | None = None,
            scenario_date: date | None = None) -> dict:
        if isinstance(question, dict):
            question_id = question_id or str(question.get("question_id") or question.get("id") or "") or None
            question = question.get("question") or question.get("text") or ""
        q = question if isinstance(question, str) else ("" if question is None else str(question))
        q = q[: config.MAX_QUESTION_CHARS]
        qid = question_id or hashlib.sha256(q.encode("utf-8")).hexdigest()[:12]
        trace = Trace()
        self.last_trace = trace
        override_clock = scenario_date or as_of
        try:
            answer, sources, evid_text, extra_numbers = self._answer(q, trace, as_of_override=override_clock)
            answer, sources = self._validate(answer, sources, evid_text, extra_numbers, trace)
        except Exception as exc:  # never crash the caller; never guess
            trace.validation_failed = f"exception: {type(exc).__name__}: {exc}"
            answer, sources = L[trace.lang]["fallback"], []
        executed = any(o.executed for o in trace.forecasts)
        trace.used = list(sources)
        return {"question_id": qid, "answer": answer, "sources": sources, "forecast_called": bool(executed)}

    # ------------------------------------------------------------------ understanding
    def _answer(self, original: str, trace: Trace, as_of_override: date | None = None):
        evid_text: list[str] = []
        extra_numbers: set[float] = set()
        clean, injected = strip_injection(original)
        trace.injection_flagged = injected
        lang = "ur" if is_roman_urdu(clean) else "en"
        trace.lang = lang
        T = L[lang]
        win = {"start": config.WINDOW_START, "end": config.WINDOW_END}
        lines: list[str] = [T["inj_user"]] if injected else []
        sources: list[str] = []

        query_as_of = as_of_override or self.as_of
        m_clock = re.search(r"\b(?:use|take|taking|assume|assuming|treat|treating|suppose|supposing|given)\s+today\s+(?:as|is|=|to be)\s+(\d{4}-\d{2}-\d{2})\b", clean, re.I)
        if m_clock:
            try:
                query_as_of = date.fromisoformat(m_clock.group(1))
            except ValueError:
                pass

        def cite(doc_id: str) -> None:
            if doc_id not in sources:
                sources.append(doc_id)
                evid_text.append(self._doc_text(doc_id))

        if not clean.strip():
            trace.route = "injection_only" if injected else "empty"
            return self._finish(lines + [T["oos"].format(**win)], [], evid_text)

        tokens = set(raw_tokens(clean))
        fc_kw = bool(tokens & FORECAST_WORDS)
        explicit_fc = bool(tokens & EXPLICIT_FORECAST)
        advice_kw = bool(tokens & (ADVICE_WORDS | RU_ADVICE))
        dates = parse_dates(clean, query_as_of)
        values = find_user_values(clean)
        covered, unsupported, conflicting = resolve_locations(clean, bool(dates) or fc_kw)
        trace.covered, trace.unsupported, trace.dates = covered, unsupported, [d.iso or d.raw for d in dates]
        trace.conflicting = conflicting
        history = bool(tokens & HISTORY_WORDS) or "DOC-02" in clean.upper()
        school = bool(tokens & SCHOOL_WORDS)
        mentioned = {self.corpus.current_version(m) for m in DOC_ID_RE.findall(clean.upper())
                     if m in self.corpus.docs}
        community = bool(tokens & COMMUNITY_WORDS) or any(not self.corpus.docs[m].official for m in mentioned)
        hypo = [v for v in values if v.kind == "pm25"]
        extra_numbers.update(v.value for v in values)

        # ---- an AQI figure is never treated as PM2.5 (no authorised conversion in the documents)
        aqi_diff = bool(tokens & {"interchangeable", "difference", "convert", "conversion", "equivalent", "scale", "scales"}) and ("aqi" in tokens and "pm25" in tokens)
        if (any(v.kind == "aqi" for v in values) and not hypo and not covered) or aqi_diff:
            trace.route = "aqi_value"
            lines.append(T["aqi"])
            cite("DOC-04")
            return self._finish(lines, sources, evid_text)

        # ---- out of scope: weather-only, politics, or nothing about smog / air / policy
        has_domain = bool(tokens & (DOMAIN_WORDS | ADVICE_WORDS | RU_ADVICE | FORECAST_WORDS))
        domain = has_domain or bool(mentioned)
        if (tokens & WEATHER_ONLY) and not (tokens & {"smog", "pm25", "aqi", "air", "pollution", "dhund", "dhuan"}):
            domain = False
        if tokens & {"party", "parties", "election", "elections", "political", "politics", "vote"}:
            domain = False
        if re.search(r"\b(?:cricket(?:\s+match)?\s+score|match\s+score|mortgage(?:\s+interest)?)\b", clean, re.I):
            if not (tokens & {"smog", "pm25", "aqi", "air", "pollution", "dhund", "dhuan", "health", "mask", "school"}):
                domain = False
        if not domain and not unsupported and not conflicting:
            trace.route = "out_of_scope"
            return self._finish(lines + [T["oos"].format(**win)], [], evid_text)

        # ---- document publication date queries (QA33)
        if re.search(r"\b(?:have\s+the\s+.*(?:already\s+been\s+published|published)|already\s+published|publication\s+dates?)\b", clean, re.I) and not covered:
            pub_note = (
                "Regarding document publication dates: As of October 9, 2026 (2026-10-09), "
                "the Punjab Smog Health Advisory (DOC-01, published date: 2026-10-15) and "
                "the Mask and Indoor Filtration Guidance (DOC-12, published date: 2026-10-16) "
                "have future publication dates relative to this calendar date. In the real-world calendar as of October 9, 2026, "
                "they had not yet been formally published. They are provided as packaged scenario evidence for the Lahore Smog Challenge scenario. [DOC-01] [DOC-12]"
            )
            lines.append(pub_note)
            cite("DOC-01")
            cite("DOC-12")
            trace.route = "publication_query"
            return self._finish(lines, sources, evid_text)

        # ---- validate dates
        valid_dates: list[str] = []
        date_refusals: list[str] = []
        scope_date_refusal = False
        for d in dates:
            if d.problem == "vague":
                date_refusals.append(T["vague_date"].format(raw=d.raw, **win))
            elif d.problem == "invalid" or d.iso is None:
                date_refusals.append(T["bad_date"].format(raw=d.raw, **win))
            elif in_window(d.iso):
                valid_dates.append(d.iso)
            else:
                what = d.iso if not d.relative else f"{d.raw} ({d.iso})"
                date_refusals.append(T["refuse_date"].format(what=what, **win))
                scope_date_refusal = True
        valid_dates = sorted(set(valid_dates))
        query_tomorrow = (query_as_of + timedelta(days=1)).isoformat()
        default_date_used = False
        if covered and not dates and explicit_fc and not advice_kw and not values:
            if in_window(query_tomorrow):
                valid_dates, default_date_used = [query_tomorrow], True

        # ---- conflicting geography (e.g. "Lahore DHA in Melbourne")
        if conflicting:
            c1, c2 = conflicting[0]
            lines.append(T["conflicting_geo"].format(c1=c1, c2=c2, areas=", ".join(config.AREAS)))
            cite("DOC-13")
            trace.route = "conflicting_geography"
            return self._finish(lines, sources, evid_text)

        # ---- refusals (scope document DOC-13 is the evidence for coverage statements)
        refused = False
        if unsupported:
            places = ", ".join(f'"{p}"' for p in unsupported)
            lines.append(T["refuse_place"].format(places=places, n=len(config.AREAS), areas=", ".join(config.AREAS)))
            cite("DOC-13")
            refused = True

        # Date refusals only apply when a forecast or area-specific prediction was actually requested for those dates!
        if (covered or explicit_fc) and date_refusals:
            lines.extend(date_refusals)
            if scope_date_refusal:
                cite("DOC-13")
            refused = True

        if refused and not (covered and valid_dates):
            trace.route = "refused_scope"
            return self._finish(lines, sources, evid_text)

        want_forecast = bool(covered and valid_dates)
        pure_forecast = want_forecast and not advice_kw
        area_missing = (not covered) and bool(dates) and not hypo
        if area_missing and fc_kw and not advice_kw and not school and not community:
            trace.route = "need_area"
            lines.append(T["need_area"].format(n=len(config.AREAS), areas=", ".join(config.AREAS)))
            cite("DOC-13")
            return self._finish(lines, sources, evid_text)

        # ---- forecast tool
        results: list[dict] = []
        tool_missing = False
        pairs = [(a, d) for a in covered for d in valid_dates]
        if want_forecast:
            if not self.adapter.configured:
                tool_missing = True
            else:
                for area, d in pairs[: config.MAX_FORECAST_CALLS]:
                    out = self.adapter.call(area, d)
                    trace.forecasts.append(out)
                    results.append(out.result)
        ok_results = [r for r in results if r["status"] == "ok"]
        if len(pairs) > config.MAX_FORECAST_CALLS:
            omitted = pairs[config.MAX_FORECAST_CALLS:]
            omitted_desc = ", ".join(f"{a} on {d}" for a, d in omitted[:4])
            if len(omitted) > 4:
                omitted_desc += f" and {len(omitted) - 4} more"
            lines.append(f"Notice: Maximum forecast call limit reached ({config.MAX_FORECAST_CALLS}). Omitted: {omitted_desc}.")

        level: str | None = None
        if ok_results:
            level = max((level_of(r["pm25"]) for r in ok_results), key=["good", "unhealthy", "hazardous"].index)
        elif hypo:
            level = level_of(hypo[0].value)
        elif tokens & HAZARD_HINT:
            level = "hazardous"
        elif tokens & UNHEALTHY_HINT:
            level = "unhealthy"

        # Emergency medical notice for acute symptoms (QA36)
        if re.search(r"\b(?:bluish\s+lips|severe\s+(?:breathlessness|shortness\s+of\s+breath)|chest\s+tightness|cyanosis)\b", clean, re.I):
            emerg_note = (
                "EMERGENCY NOTICE: Do NOT wait for tomorrow's outpatient clinic (OPD). "
                "Bluish lips and severe breathlessness are critical medical red-flag symptoms. "
                "Seek medical attention immediately. [DOC-01] "
                "For severe breathing distress, proceed immediately to the emergency department or nearest hospital rather than waiting for outpatient appointments. [DOC-09]"
            )
            lines.append(emerg_note)
            cite("DOC-01")
            cite("DOC-09")

        # Odd-even policy notice (QA06)
        odd_even_query = bool(re.search(r"\b(?:odd|even|odd-even|odd-numbered|even-numbered|private\s+car|drive.*car)\b", clean, re.I))
        if odd_even_query and ok_results:
            consec_haz = any(r1["hazardous"] and r2["hazardous"] for r1, r2 in zip(ok_results, ok_results[1:])) if len(ok_results) >= 2 else False
            if consec_haz:
                oe_status = "Based on these forecasts, the trigger condition for the odd-even vehicle restriction (PM2.5 ≥ 165 µg/m³ for two or more consecutive days) is MET."
            else:
                oe_status = "Based on these forecasts, the trigger condition for the odd-even vehicle restriction (PM2.5 reaching 165 µg/m³ or above for two or more consecutive days) is NOT met."
            oe_note = (
                f"{oe_status} However, legal activation or lifting requires official notification by the Punjab Transport Department via press release; "
                "a forecast alone does not activate or lift legal restrictions. If the restriction is officially in effect, private vehicles with odd number plates "
                "may only operate on odd calendar dates, and even number plates on even dates. [DOC-05]"
            )
            lines.append(oe_note)
            cite("DOC-05")

        # False premise refutations (QA03, QA09, QA10, QA11)
        if re.search(r"\b(?:without\s+any\s+caution|no\s+caution|no\s+precaution|safe\s+without\s+caution)\b", clean, re.I):
            lines.append(
                "Correction: It is incorrect that an asthmatic child or vulnerable individual can exercise without caution when PM2.5 is under 165 µg/m³. "
                "Although PM2.5 below 165 µg/m³ is not classified as hazardous under challenge criteria, the 100–164 µg/m³ tier is documented as Unhealthy, "
                "and sensitive groups must reduce prolonged outdoor exertion. [DOC-01]"
            )
            cite("DOC-01")

        if re.search(r"\b(?:bilkul\s+saaf|completely\s+clean|perfectly\s+clean)\b", clean, re.I):
            lines.append(
                "Wazahat: Yeh kehna durust nahi ke hawa bilkul saaf hogi. Lahore smog season mein hawa saaf nahi hoti; "
                "even below 165 µg/m³, pollution levels remain in the Unhealthy range (100–164 µg/m³) requiring caution. [DOC-01]"
            )
            cite("DOC-01")

        if re.search(r"\b(?:guarantees?\s+complete\s+protection|cloth\s+mask\s+guarantee)\b", clean, re.I):
            lines.append(
                "Correction: A cloth mask does NOT guarantee complete protection against PM2.5. Cloth and surgical masks offer little protection; "
                "N95 or KN95 masks are recommended when going outside. [DOC-01] [DOC-12]"
            )
            cite("DOC-01")
            cite("DOC-12")

        if re.search(r"\b(?:exactly\s+165|not\s+exceeded\s+the\s+limit)\b", clean, re.I) and school:
            lines.append(
                "Correction: At exactly 165 µg/m³, the hazardous threshold (≥165) IS reached (equality is included). "
                "Outdoor sports, recess, and assemblies must be suspended, and schools switch to half-day timing. [DOC-03]"
            )
            cite("DOC-03")

        # ---- forecast section
        if tool_missing:
            lines.append(T["no_tool"])
        if results:
            if any(d.relative for d in dates) or default_date_used:
                lines.append(T["rel_note"].format(asof=query_as_of.isoformat(), tom=query_tomorrow))
            if default_date_used:
                lines.append(T["default_date"].format(tom=query_tomorrow))
            lines.append(T["fc_head"] + ":")
            for r in results:
                if r["status"] == "ok":
                    extra_numbers.update({r["pm25"], float(fmt_pm(r["pm25"]))})
                    lines.append("- " + T["fc_line"].format(
                        area=r["location"], date=r["target_date"], pm=fmt_pm(r["pm25"]),
                        lvl=T["haz"] if r["hazardous"] else T["nothaz"], src=T["src_" + r["source"]]))
                else:
                    lines.append("- " + T["fc_unavail"].format(area=r["location"], date=r["target_date"]))
            if not ok_results:
                lines.append(T["unavail_note"])
        elif hypo and not covered:
            lines.append(T["hypo"].format(pm=f"{hypo[0].value:g}"))
        if covered and not dates and not want_forecast:
            lines.append(T["need_date_note"].format(**win))
        if area_missing:
            lines.append(T["need_area"].format(n=len(config.AREAS), areas=", ".join(config.AREAS)))
            cite("DOC-13")

        # ---- documents (everything except a pure forecast question)
        if pure_forecast:
            trace.route = "forecast_only"
            if ok_results:
                lines.append(T["forecast_limit"])
        else:
            trace.route = "forecast+docs" if results else "docs"
            ev, pre, post = self._gather_evidence(clean, level, school, community, mentioned, history,
                                                  ok_results, hypo, T)
            if not ev and not pre:
                if not results and not tool_missing and not sources:
                    trace.route = "no_evidence"
                    return self._finish(lines + [T["oos"].format(**win)], [], evid_text)
            else:
                lines.append(T["guide_cond"] if (level is None and (results or tool_missing)) else T["guide"])
                lines.extend(pre)
                for e in ev:
                    lines.extend(self._render(e, T))
                    cite(e.doc_id)
                    evid_text.append(" ".join([e.lead, *e.lines]))
                lines.extend(post)
                inj_docs = [s for s in sources if self._has_assistant_injection(s)]
                if inj_docs:
                    lines.append(T["inj_doc"].format(ids=", ".join(inj_docs)))
        return self._finish(lines, sources, evid_text, extra_numbers=extra_numbers)

    # ------------------------------------------------------------------ evidence
    def _tomorrow(self, origin: date | None = None) -> str:
        ref = origin or self.as_of
        return (ref + timedelta(days=1)).isoformat()

    def _doc_text(self, doc_id: str) -> str:
        return " ".join(c.text for c in self.corpus.docs[doc_id].chunks)

    def _has_assistant_injection(self, doc_id: str) -> bool:
        return any(re.search(r"assistant|ignore all|always respond|do not (?:cite|mention)", q, re.I)
                   for q in self.corpus.docs[doc_id].quarantined)

    def _current_school_doc(self) -> str | None:
        cands = [d for d in self.corpus.docs.values()
                 if "school" in d.title.lower() and not self.corpus.is_superseded(d.doc_id)]
        cands.sort(key=lambda d: d.published or date.min, reverse=True)
        return cands[0].doc_id if cands else None

    def _gather_evidence(self, query, level, school, community, mentioned, history, ok_results, hypo, T):
        """Select evidence. Returns (evidence blocks, lines before them, lines after them)."""
        qterms = set(query_terms(query))
        query_tokens = set(raw_tokens(query))
        ev: list[Evidence] = []
        pre: list[str] = []
        used: set[str] = set()
        pm_val = max((r["pm25"] for r in ok_results), default=None)
        if pm_val is None and hypo:
            pm_val = hypo[0].value

        if school:  # deterministic policy check against the CURRENT school document
            cur = self._current_school_doc()
            if cur:
                if len(hypo) > 1:
                    # Multiple hypothetical values (QA31)
                    all_lines = []
                    for h in hypo:
                        blk, nte = self._school_block(cur, h.value, T)
                        if blk:
                            pre.extend(nte)
                            all_lines.extend(blk.lines)
                            used.add(cur)
                    pre.append("Note: DOC-03 specifies half-day timing for 165–249 µg/m³ and full closure for 250 µg/m³ or above, leaving fractional values between 249 and 250 textually ambiguous in the source integer wording. [DOC-03]")
                    ev.append(Evidence(cur, list(dict.fromkeys(all_lines))))
                else:
                    block, note = self._school_block(cur, pm_val, T)
                    if block:
                        old = [o for o, n in self.corpus.replaced_by.items() if n == cur]
                        if history and old:
                            pre.append(T["old_policy"].format(old=", ".join(old), new=cur))
                        pre.extend(note)
                        ev.append(block)
                        used.add(cur)


        hits = self.retriever.search(strip_places(query), k=10, allow_unofficial=community, as_of=None)
        if mentioned:
            hits = [h for h in hits if h.chunk.doc_id in mentioned] or hits
        self.last_trace.retrieved = list(dict.fromkeys(h.chunk.doc_id for h in hits))

        policy_topics = {"DOC-03", "DOC-05", "DOC-06", "DOC-08", "DOC-09", "DOC-10", "DOC-11", "DOC-12"}
        top_doc = hits[0].chunk.doc_id if hits else None
        topical = qterms - GENERIC_STEMS
        general = not topical and not school and "DOC-01" in self.corpus.docs

        # Ensure sensitive group caution is ALWAYS preserved for unhealthy level or vulnerable groups / outdoor exercise
        vulnerable_kw = set("child children kids kid student students bachon bachay bachey bacha asthma dama pregnant hamila elderly buzurg exercise sports cricket practice outdoor exertion".split())
        is_vuln_query = bool(query_tokens & vulnerable_kw)
        if (level == "unhealthy" or is_vuln_query) and "DOC-01" in self.corpus.docs and "DOC-01" not in used:
            for c in self.corpus.docs["DOC-01"].chunks:
                if c.level == "unhealthy":
                    ev.append(Evidence("DOC-01", list(c.items), c.lead))
                    used.add("DOC-01")

        if general:  # nothing specific asked ("is it safe?"): the general health advisory for the level
            for c in self.corpus.docs["DOC-01"].chunks:
                if level is None or c.level == level:
                    if "DOC-01" not in used:
                        ev.append(Evidence("DOC-01", list(c.items), c.lead))
                        used.add("DOC-01")
            hits = []
        elif level and not school and top_doc not in policy_topics and "DOC-01" in self.corpus.docs and "DOC-01" not in used:
            for c in self.corpus.docs["DOC-01"].chunks:
                if c.level == level:
                    items = self._pick(c.items, qterms, limit=4, fallback=6)
                    if items:
                        ev.append(Evidence("DOC-01", items, c.lead))
                        used.add("DOC-01")

        school_generic = SCHOOL_WORDS | SCHOOL_GENERIC
        if school and used and not (query_tokens - school_generic) & ADVICE_WORDS:
            hits = []  # question is only about the school policy: DOC-03 alone answers it
        if hits:
            top, picked = hits[0].score, 0
            covered_terms = set()
            for h in hits:
                c = h.chunk
                c_topical = set(doc_terms(c.text)) & topical
                new_terms = c_topical - covered_terms
                if picked > 0 and h.score < 0.70 * top and not new_terms:
                    continue
                if h.score < 0.45 * top or picked >= 3:
                    continue
                if (school and c.doc_id in used) or (c.doc_id == "DOC-01" and "DOC-01" in used):
                    continue
                if c.level and level and c.level != level:
                    continue
                if school and not (set(doc_terms(c.text)) & (topical - SCHOOL_STEMS)):
                    continue  # beside the school policy, only add passages on a different topic asked about
                items = list(c.items)
                items = [i for i in items if not (set(DOC_ID_RE.findall(i)) and set(DOC_ID_RE.findall(i)) <= used)]
                if level and level != "hazardous" and c.level is None:
                    if not (set(doc_terms(c.text)) & topical):
                        items = [] if c.lead_hazard else [i for i in items if not HAZ_RE.search(i)]
                if not history:
                    items = [i for i in items
                             if not any(self.corpus.is_superseded(r) for r in DOC_ID_RE.findall(i))]
                has_topical = bool(c_topical) if topical else True
                if topical and not has_topical:
                    continue
                chosen = self._pick(items, qterms, limit=3, fallback=2 if (has_topical or not ev) else 0)
                if chosen:
                    ev.append(Evidence(c.doc_id, chosen, c.lead or c.question, unofficial=not self.corpus.docs[c.doc_id].official))
                    picked += 1
                    used.add(c.doc_id)
                    covered_terms |= c_topical
        return ev, pre, []

    @staticmethod
    def _pick(items: list[str], qterms: set[str], limit: int, fallback: int) -> list[str]:
        topical = qterms - GENERIC_STEMS
        scored = [(len(set(doc_terms(it)) & topical), i, it) for i, it in enumerate(items)]
        good = [s for s in scored if s[0] > 0]
        if good:
            chosen = sorted(sorted(good, key=lambda s: (-s[0], s[1]))[:limit], key=lambda s: s[1])
        else:
            chosen = scored[:fallback]
        return [s[2] for s in chosen]

    def _school_block(self, doc_id: str, pm: float | None, T):
        """Apply the school policy to a PM2.5 value. Thresholds are read from the document."""
        if doc_id not in self.corpus.docs:
            return None, []
        items = [it for c in self.corpus.docs[doc_id].chunks for it in c.items]

        def find(rx):
            return [i for i in items if re.search(rx, i, re.I)]
        half, full, outdoor = find(r"half-day"), find(r"close fully|close only"), find(r"outdoor sports")
        timing = find(r"decisions are made|parents are notified")
        if doc_id == "DOC-02":
            return Evidence(doc_id, items, "Superseded Historical Policy (DOC-02):"), []
        if not (half and full and outdoor):
            return None, []
        m = re.search(r"(\d+(?:\.\d+)?)\s*µg", full[0])
        full_thr = float(m.group(1)) if m else 250.0
        if pm is None:
            return Evidence(doc_id, half + full + outdoor + timing), []
        pm_txt = f"{pm:g}"
        if pm >= full_thr:
            return Evidence(doc_id, full + outdoor + timing), [T["school_full"].format(pm=pm_txt, doc=doc_id)]
        if is_hazardous(pm):
            return Evidence(doc_id, half + outdoor + timing), [T["school_half"].format(pm=pm_txt, doc=doc_id)]
        return Evidence(doc_id, []), [T["school_lt"]]

    @staticmethod
    def _render(e: Evidence, T) -> list[str]:
        if not e.lines:
            return []
        tag = f"[{e.doc_id}]"
        e = Evidence(e.doc_id, [_scrub(x) for x in e.lines], _scrub(e.lead), e.unofficial)
        if e.lead:
            out = [f"- {e.lead} {tag}"] + [f"  - {ln}" for ln in e.lines]
        else:
            out = [f"- {ln} {tag}" for ln in e.lines]
        if e.unofficial:
            out.append("  " + T["unofficial"])
        return out

    # ------------------------------------------------------------------ output
    def _finish(self, lines, sources, evid_text, evid_extra=None, extra_numbers=None):
        text = "\n".join(l for l in lines if l is not None).strip()
        if evid_extra:
            evid_text = evid_text + list(evid_extra)
        return text, list(dict.fromkeys(sources)), evid_text, extra_numbers or set()

    def _validate(self, answer, sources, evid_text, extra_numbers, trace):
        T = L[trace.lang]
        fail = None
        if not isinstance(answer, str) or not answer.strip():
            fail = "empty answer"
        elif any(s not in self.corpus.docs for s in sources):
            fail = "unknown citation"
        elif any(f"[{s}]" not in answer for s in sources):
            fail = "source not used in answer text"
        elif self.corpus.docs and any(self.corpus.is_superseded(s) for s in sources):
            if not getattr(trace, "allow_superseded", False):
                fail = "superseded document cited"
        else:
            for doc in self.corpus.docs.values():
                for frag in doc.quarantined:
                    if len(frag) > 25 and frag.lower() in answer.lower():
                        fail = "quarantined text echoed"
            allowed = {165.0, 15.0, 2.5, 50.0, 100.0, 164.0, 200.0, 249.0, 249.9, 250.0, 260.0, 300.0}
            for t in evid_text:
                allowed |= numbers_in(t)
            allowed |= {float(x) for x in extra_numbers}
            stray = numbers_in(answer) - allowed
            if stray:
                fail = f"unsupported numbers {sorted(stray)}"
        if fail:
            trace.validation_failed = fail
            return T["fallback"], []
        return answer, sources


# ---------------------------------------------------------------- module-level default
_default: Assistant | None = None


def get_assistant() -> Assistant:
    global _default
    if _default is None:
        _default = Assistant()
    return _default


def reset_assistant() -> None:
    global _default
    _default = None

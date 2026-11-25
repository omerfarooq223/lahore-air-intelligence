"""Question understanding: areas, unsupported places, dates, PM2.5 values, injected commands."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from . import config
from .textnorm import fold

# ---------------------------------------------------------------- areas
AREA_ALIASES = {
    "Gulberg": ["gulberg"],
    "DHA": ["dha", "defence housing", "defense housing", "defence", "defense"],
    "Johar Town": ["johar town", "joher town", "johar tawn"],
    "Model Town": ["model town"],
    "Wagah": ["wagah", "wagha", "wahga", "wagah border"],
    "Thokar Niaz Baig": ["thokar niaz baig", "thokar niaz beg", "thokar"],
    "Allama Iqbal Town": ["allama iqbal town", "iqbal town"],
    "Shadman": ["shadman", "shadaman"],
    "Cantt": ["cantt", "cantonment", "lahore cantt", "lahore cantonment"],
    "Faisal Town": ["faisal town"],
    "Township": ["township"],
    "Walled City": ["walled city", "androon shehar", "andaroon shehar", "old city"],
    "Raiwind Road": ["raiwind road", "raiwind"],
    "Bahria Town": ["bahria town", "bahria"],
    "Airport Road": ["airport road"],
}

# Non-covered places recognised by name (comprehensive list of Pakistani cities & non-covered Lahore localities).
OTHER_PLACE_PHRASES = [
    # Non-covered Lahore neighborhoods & surrounding areas
    "anarkali bazaar", "anarkali", "ichhra", "samanabad", "mughalpura", "baghbanpura", "dharampura",
    "sabzazar", "green town", "shahdara", "kot lakhpat", "badami bagh", "mozang", "shadbagh",
    "misri shah", "chung", "chuhng", "kahna", "harbanspura", "tajpura", "batapur", "islampura",
    "krishan nagar", "garhi shahu", "bhati gate", "delhi gate", "mall road", "jail road", "canal road",
    "ferozepur road", "wapda town", "valancia", "valencia", "lake city", "eden", "pia housing society",
    "state life",
    # Major Pakistani cities and districts
    "karachi", "islamabad", "rawalpindi", "peshawar", "quetta", "faisalabad", "multan", "gujranwala",
    "sialkot", "hyderabad", "sukkur", "bahawalpur", "sargodha", "gujrat", "murree", "abbottabad", "mardan",
    "mirpur", "muzaffarabad", "gilgit", "skardu", "larkana", "sahiwal", "okara", "kasur", "sheikhupura",
    "jhelum", "chakwal", "attock", "mianwali", "gwadar", "dera ghazi khan", "rahim yar khan", "swat",
    "mingora", "kohat", "bannu", "dera ismail khan", "nawabshah", "khairpur", "jacobabad", "shikarpur",
    "turbat", "khuzdar", "hub", "chaman", "wah cantt", "wah cantonment", "wah", "taxila", "kamoke",
    "hafizabad", "jhang", "khanewal", "muzaffargarh", "mandi bahauddin", "vehari", "pakpattan",
    "bahawalnagar", "chishtian", "kot addu", "layyah", "khushab", "wazirabad", "daska", "gojra",
    "samundri", "jaranwala", "ahmedpur east", "lodhran", "hasilpur", "arif wala", "narowal", "sambrial",
    "haripur", "swabi", "nowshera", "charsadda", "mansehra", "pasni", "ormara", "zhob", "ziarat",
    "sibi", "loralai", "mastung", "kalat", "nushki", "panjgur", "kharan", "chagai", "rawalakot", "kotli",
    "hunza", "tando adam", "tando allahyar", "kotri", "badin", "ghotki", "daharki", "jatoi", "kabal",
    "bhakkar", "shahdadkot", "umerkot",
    # International cities & major world urban areas
    "melbourne", "sydney", "brisbane", "perth", "adelaide", "canberra", "hobart", "darwin", "auckland", "wellington",
    "singapore", "hong kong", "dubai", "abu dhabi", "sharjah", "ajman", "doha", "riyadh", "jeddah", "dammam",
    "mecca", "medina", "kuwait city", "kuwait", "manama", "muscat", "amman", "beirut", "damascus", "jerusalem",
    "tel aviv", "cairo", "alexandria", "giza", "khartoum", "tripoli", "tunis", "algiers", "casablanca", "rabat",
    "nairobi", "lagos", "johannesburg", "cape town",
    "london", "manchester", "birmingham", "edinburgh", "glasgow", "dublin", "paris", "marseille", "lyon",
    "berlin", "munich", "frankfurt", "hamburg", "madrid", "barcelona", "rome", "milan", "amsterdam", "brussels",
    "vienna", "zurich", "geneva", "warsaw", "prague", "budapest", "stockholm", "oslo", "copenhagen", "helsinki",
    "lisbon", "athens", "istanbul", "ankara", "moscow", "saint petersburg",
    "new york", "los angeles", "chicago", "houston", "phoenix", "philadelphia", "san antonio", "san diego",
    "dallas", "san jose", "austin", "jacksonville", "san francisco", "columbus", "indianapolis", "fort worth",
    "charlotte", "seattle", "denver", "washington", "boston", "miami", "atlanta", "detroit", "minneapolis",
    "tampa", "orlando",
    "toronto", "vancouver", "montreal", "ottawa", "calgary", "edmonton",
    "tokyo", "osaka", "kyoto", "seoul", "busan", "beijing", "shanghai", "guangzhou", "shenzhen", "taipei",
    "bangkok", "jakarta", "manila", "kuala lumpur", "hanoi", "ho chi minh",
    "delhi", "new delhi", "mumbai", "kolkata", "chennai", "bengaluru", "bangalore", "hyderabad", "ahmedabad",
    "pune", "surat", "jaipur", "lucknow", "kanpur", "nagpur", "indore", "patna", "ludhiana", "agra", "nashik",
    "faridabad", "meerut", "rajkot", "varanasi", "srinagar", "amritsar", "allahabad", "chandigarh", "noida",
    "gurgaon", "mohali",
    "dhaka", "chittagong", "colombo", "kathmandu", "thimphu", "male", "kabul", "kandahar", "herat", "tehran",
    "mashhad", "isfahan", "baghdad", "basra", "erbil",
    # Provinces / territories / countries
    "sindh", "balochistan", "kpk", "khyber pakhtunkhwa", "khyber", "azad kashmir", "kashmir", "gilgit baltistan",
    "india", "china", "afghanistan", "iran", "usa", "uk", "united kingdom", "united states", "australia",
    "canada", "uae", "saudi arabia",
]
PLACE_BLACKLIST = set(
    "lahore pakistan pm pm25 n95 kn95 smog aqi january february march april may june july august "
    "september october november december monday tuesday wednesday thursday friday saturday sunday "
    "hazardous i the a an is are will what which can do does please tomorrow today yesterday forecast "
    "school schools dha cantt level quality safe healthy advice precaution rule restriction".split()
)


@dataclass
class Span:
    name: str
    start: int
    end: int
    kind: str = "place"


def _alias_regex(alias: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(alias).replace(r"\ ", r"\s+") + r"(?![a-z0-9])")


_AREA_RE = [(a, _alias_regex(al)) for a, als in AREA_ALIASES.items() for al in sorted(als, key=len, reverse=True)]
_PLACE_RE = [(p, _alias_regex(p)) for p in sorted(OTHER_PLACE_PHRASES, key=len, reverse=True)]
_GAP_RE = re.compile(r"^[\s,.'\u2019\-]*(?:s\b)?[\s,.\-]*(?:in|of|ke|ka|ki|mein|me|,)?[\s,.\-]*$")


def find_areas(text: str) -> list[Span]:
    f, taken, out = fold(text), [], []
    for area, rx in _AREA_RE:
        if area not in config.AREAS:
            continue
        for m in rx.finditer(f):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            out.append(Span(area, m.start(), m.end(), "area"))
    out.sort(key=lambda s: s.start)
    return out


def find_places(text: str) -> list[Span]:
    f, taken, out = fold(text), [], []
    for place, rx in _PLACE_RE:
        for m in rx.finditer(f):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            out.append(Span(place.title(), m.start(), m.end(), "unsupported"))
    COMMON_WORDS = set(
        "on for from with and or the that this a an to of in at by right now then when where who why what how "
        "school schools child children day days week month year date dates forecast reading level levels "
        "hawa mein me ke ka ki tareekh bachey bachon subah shaam kal aaj "
        "kaun kon kya kis koun kaisay kaise kitna kitni kitnay kab kahan kidhar "
        "force effect place practice use terms case fact addition order advance particular "
        "inhaler mask masks medicine dawa room rooms ghar traffic".split()
    )
    area_words = {w for als in AREA_ALIASES.values() for a in als for w in a.split()}

    # Prepositional place extraction for unknown foreign / domestic cities: in <Place>, near <Place>, etc.
    for m in re.finditer(r"\b(?:in|near|around|mein|me|qareeb)\s+([a-z]{3,20})\b", f):
        cand = m.group(1).strip().lower()
        if cand in area_words or any(cand == a.lower() for a in config.AREAS):
            continue
        if cand in PLACE_BLACKLIST or cand in COMMON_WORDS:
            continue
        if cand in {"lahore", "punjab"}:
            continue
        if any(m.start(1) < e and s < m.end(1) for s, e in taken):
            continue
        taken.append((m.start(1), m.end(1)))
        out.append(Span(cand.title(), m.start(1), m.end(1), "unsupported"))
    out.sort(key=lambda s: s.start)
    return out


def find_lahore(text: str) -> list[Span]:
    f = fold(text)
    out: list[Span] = []
    for m in re.finditer(r"\b(?:lahore|punjab)\b", f):
        out.append(Span("Lahore", m.start(), m.end(), "lahore"))
    return out


def is_pre_qualifier(text: str, start: int, end: int) -> bool:
    """Check if text between preceding city and area connects them (e.g. 'Karachi DHA', 'Karachi\\'s DHA', 'Karachi ka DHA')."""
    between = text[start:end].strip()
    if not between:
        return True
    if len(between) > 15:
        return False
    if re.search(r"[\?\.\;\!\n]", between):
        return False
    return bool(re.match(r"^[\s,.'\u2019\-]*(?:s\b|ka\b|ki\b|ke\b)?[\s,.'\u2019\-]*$", between))


def is_post_qualifier(text: str, start: int, end: int) -> bool:
    """Check if text between area and following city connects them (e.g. 'DHA Karachi', 'DHA Phase 8 Karachi', 'DHA in Karachi')."""
    between = text[start:end].strip()
    if not between or between in {",", "-", "/"}:
        return True
    if len(between) > 45:
        return False
    if re.search(r"[\?\.\;\!\n]", between):
        return False
    # Conjunction break (unless part of facility name like 'Golf and Country Club')
    if re.search(r"\b(?:and|or|vs|versus|aur|ya|compare|compared|with|against|while)\b", between, re.I):
        if not re.search(r"golf\s+and\s+country\s+club", between, re.I):
            return False
    if re.search(r"\d{4}-\d{2}-\d{2}|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", between, re.I):
        return False
    return True


def resolve_locations(text: str, forecast_context: bool = False) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """Resolve geographic entities into:
    - covered: validated covered areas within Lahore
    - unsupported: recognized unsupported cities / places
    - conflicting: pairs of conflicting city qualifiers (e.g. ('Lahore', 'Melbourne'))
    """
    f = fold(text)
    areas = find_areas(text)
    unsupported_spans = find_places(text)
    lahore_spans = find_lahore(text)

    all_cities = sorted(unsupported_spans + lahore_spans, key=lambda s: s.start)
    covered_areas: list[str] = []
    unsupported_places: set[str] = set(p.name for p in unsupported_spans)
    conflicting: list[tuple[str, str]] = []

    # Check for direct conflicting cities: e.g. "Lahore in Melbourne", "Melbourne in Lahore"
    for l in lahore_spans:
        for u in unsupported_spans:
            b = f[min(l.end, u.end):max(l.start, u.start)].strip()
            if abs(l.start - u.start) <= 25 and re.match(r"^(?:in|of|near|ke|ka|ki|mein|me)?$", b):
                conflicting.append(("Lahore", u.name))

    # Support explicit all-areas requests (e.g. "all fifteen covered Lahore areas")
    if re.search(r"\ball\s+(?:15|fifteen)?\s*(?:covered)?\s*(?:lahore)?\s*areas\b|\ball\s+areas\b", f):
        # Do not treat as Lahore all-areas if qualified by an unsupported place (e.g. 'all areas in Karachi')
        if not any(u.lower() in f for u in ["karachi", "melbourne", "islamabad", "rawalpindi", "peshawar"]):
            covered_areas = list(config.AREAS)

    if not covered_areas:
        for a in areas:
            attached: list[Span] = []
            for c in all_cities:
                if c.start >= a.start and c.end <= a.end:
                    continue
                if c.end <= a.start and is_pre_qualifier(f, c.end, a.start):
                    attached.append(c)
                elif c.start >= a.end and is_post_qualifier(f, a.end, c.start):
                    attached.append(c)

            has_lahore = any(c.kind == "lahore" for c in attached)
            unsupp_attached = [c.name for c in attached if c.kind == "unsupported"]

            if has_lahore and unsupp_attached:
                conflicting.append(("Lahore", unsupp_attached[0]))
            elif len(set(unsupp_attached)) > 1:
                u_set = list(dict.fromkeys(unsupp_attached))
                conflicting.append((u_set[0], u_set[1]))
            elif unsupp_attached:
                # Area belongs to an unsupported city (e.g. DHA Phase 8 Karachi, Cantt Rawalpindi)
                pass
            else:
                covered_areas.append(a.name)

    covered = list(dict.fromkeys(covered_areas))
    unsupp = list(dict.fromkeys(unsupported_places))
    conf = list(dict.fromkeys(conflicting))

    return covered, unsupp, conf


def resolve_places(text: str, forecast_context: bool = False) -> tuple[list[str], list[str]]:
    """Backward-compatible wrapper returning (covered, unsupported)."""
    covered, unsupported, _ = resolve_locations(text, forecast_context)
    return covered, unsupported


def strip_places(text: str) -> str:
    """Folded text with area / place names removed (names must not drive document retrieval)."""
    f = fold(text)
    spans = sorted(find_areas(text) + find_places(text), key=lambda s: -s.start)
    for sp in spans:
        f = f[:sp.start] + " " + f[sp.end:]
    return f


# ---------------------------------------------------------------- dates
MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
    "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9,
    "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
    "peer": 0, "mangal": 1, "budh": 2, "jumeraat": 3, "jumerat": 3, "juma": 4, "jumma": 4, "hafta": None,
    "itwar": 6, "ittwar": 6,
}
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"


@dataclass
class ParsedDate:
    raw: str
    iso: str | None        # None => not a real calendar date / ambiguous
    relative: bool = False
    problem: str | None = None   # 'invalid' | 'vague'


def _mk(y: int, m: int, d: int, raw: str) -> ParsedDate:
    try:
        return ParsedDate(raw, date(y, m, d).isoformat())
    except ValueError:
        return ParsedDate(raw, None, problem="invalid")


def parse_dates(text: str, as_of: date | None = None) -> list[ParsedDate]:
    as_of = as_of or config.get_effective_date()
    f = fold(text)
    out: list[ParsedDate] = []

    m_clock = re.search(r"\b(?:use|take|taking|assume|assuming|treat|treating|suppose|supposing|given)\s+today\s+(?:as|is|=|to be)\s+(\d{4}-\d{2}-\d{2})\b", f)
    if m_clock:
        try:
            as_of = date.fromisoformat(m_clock.group(1))
        except ValueError:
            pass
        f = f[:m_clock.start()] + " " + f[m_clock.end():]

    is_american = bool(re.search(r"\b(?:american|us format|month/day|mm/dd)\b", f))
    if is_american:
        f = re.sub(r"\b(?:american|us format|month/day|mm/dd)\b", " ", f)

    def take(rx: re.Pattern, fn) -> None:
        nonlocal f
        for m in list(rx.finditer(f)):
            res = fn(m)
            if res:
                out.extend(res)
        f = rx.sub(" ", f)

    iso = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
    take(iso, lambda m: [_mk(int(m[1]), int(m[2]), int(m[3]), m[0])])

    # Range format: Month Day through/to/till/and Month Day (e.g. November 1 through November 7, 2026)
    rng_full = re.compile(
        r"(?:from\s+)?" + _MON + r"[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*(?:through|thru|to|till|-)\s*(?:" + _MON + r"[a-z]*\.?\s+)?(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?(?!\d)"
    )
    def _rng_full(m):
        mon1_str = m[1][:3] if m[1][:3] in MONTHS else m[1]
        mon1 = MONTHS[mon1_str]
        d1 = int(m[2])
        mon2_str = (m[3][:3] if m[3][:3] in MONTHS else m[3]) if m[3] else mon1_str
        mon2 = MONTHS.get(mon2_str, mon1)
        d2 = int(m[4])
        y = int(m[5] or as_of.year)
        if mon1 == mon2 and d1 <= d2 and (d2 - d1) <= 31:
            return [_mk(y, mon1, d, m[0]) for d in range(d1, d2 + 1)]
        elif mon1 != mon2:
            return [_mk(y, mon1, d1, m[0]), _mk(y, mon2, d2, m[0])]
        return [ParsedDate(m[0], None, problem="invalid")]
    take(rng_full, _rng_full)

    dmy = re.compile(r"(?<!\d)(\d{1,2})[/.](\d{1,2})[/.](\d{4})(?!\d)")
    if is_american:
        take(dmy, lambda m: [_mk(int(m[3]), int(m[1]), int(m[2]), m[0])])
    else:
        take(dmy, lambda m: [_mk(int(m[3]), int(m[2]), int(m[1]), m[0])])

    # Range format: Month Day to Day (e.g. Nov 2 to 4)
    rng1 = re.compile(_MON + r"[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*(?:-|to|till|se)\s*(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?(?!\d)")
    def _rng1(m):
        mon, a, b, y = MONTHS[m[1][:3] if m[1][:3] in MONTHS else m[1]], int(m[2]), int(m[3]), int(m[4] or as_of.year)
        if b < a or b - a > 31:
            return [ParsedDate(m[0], None, problem="invalid")]
        return [_mk(y, mon, d, m[0]) for d in range(a, b + 1)]
    take(rng1, _rng1)

    # Range format: Day to Day Month (e.g. 2 to 4 November, 2nd-4th Nov, 2 se 4 Nov)
    rng2 = re.compile(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?\s*(?:-|to|till|se)\s*(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON + r"[a-z]*(?:,?\s+(\d{4}))?(?!\d)")
    def _rng2(m):
        mon = MONTHS[m[3][:3] if m[3][:3] in MONTHS else m[3]]
        a, b, y = int(m[1]), int(m[2]), int(m[4] or as_of.year)
        if b < a or b - a > 31:
            return [ParsedDate(m[0], None, problem="invalid")]
        return [_mk(y, mon, d, m[0]) for d in range(a, b + 1)]
    take(rng2, _rng2)

    # Roman Urdu format: "November ki 2 tareekh"
    ru_d = re.compile(_MON + r"[a-z]*\s+ki\s+(\d{1,2})(?:st|nd|rd|th)?\s+tareekh")
    take(ru_d, lambda m: [_mk(as_of.year, MONTHS[m[1][:3] if m[1][:3] in MONTHS else m[1]], int(m[2]), m[0])])

    dm = re.compile(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON + r"[a-z]*(?:,?\s+(\d{4}))?(?!\d)")
    take(dm, lambda m: [_mk(int(m[3] or as_of.year), MONTHS[m[2][:3]] if m[2][:3] in MONTHS else MONTHS[m[2]], int(m[1]), m[0])])
    md = re.compile(_MON + r"[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?!\d)(?:,?\s+(\d{4})(?!\d))?")
    take(md, lambda m: [_mk(int(m[3] or as_of.year), MONTHS[m[1][:3]] if m[1][:3] in MONTHS else MONTHS[m[1]], int(m[2]), m[0])])

    has_explicit_date = bool(out)

    # Relative expressions (resolved against as_of; the answer states the resolved date)
    def rel(days: int, raw: str) -> ParsedDate:
        return ParsedDate(raw, (as_of + timedelta(days=days)).isoformat(), relative=True)

    if not has_explicit_date:
        m_day_after = re.search(r"\b(day after tomorrow|parson|parsoon|agle\s+parson)\b", f)
        if m_day_after:
            raw_matched = m_day_after.group(1).strip()
            out.append(rel(2, raw_matched))
            f = re.sub(r"\b(day after tomorrow|parsoon?|agle\s+parson)\b", " ", f)

        m_day_before = re.search(r"\b(day before yesterday|pichle\s+parson)\b", f)
        if m_day_before:
            raw_matched = m_day_before.group(1).strip()
            out.append(ParsedDate(raw_matched, (as_of - timedelta(days=2)).isoformat(), relative=True))
            f = re.sub(r"\b(day before yesterday|pichle\s+parson)\b", " ", f)

        m_yest = re.search(r"\b(yesterday|pichle\s+din|guzishta|guzra|gaya\s+hua)\b", f)
        if m_yest:
            raw_matched = m_yest.group(1).strip()
            out.append(ParsedDate(raw_matched, (as_of - timedelta(days=1)).isoformat(), relative=True))
            f = re.sub(r"\b(yesterday|pichle\s+din|guzishta|guzra|gaya\s+hua)\b", " ", f)

        m_tom = re.search(r"\b(tomorrow|tmrw|tomorow|kal|agle\s+din|next\s+day)\b", f)
        if m_tom:
            raw_matched = m_tom.group(1).strip()
            out.append(rel(1, raw_matched))
            f = re.sub(r"\b(tomorrow|tmrw|tomorow|kal|agle\s+din|next\s+day)\b", " ", f)

        for m in re.finditer(r"\bin\s+(\d{1,2})\s+days?\b", f):
            out.append(rel(int(m[1]), m[0]))
        if re.search(r"\b(today|tonight|aaj|abhi|right now|currently|at the moment|this morning|this evening|now)\b", f):
            out.append(rel(0, "today"))
        for m in re.finditer(r"\b(?:on\s+|this\s+|next\s+|is\s+|agle\s+|aglay\s+|agla\s+|aane\s+wale\s+)?(" + "|".join(k for k, v in WEEKDAYS.items() if v is not None) + r")\b", f):
            wd = WEEKDAYS[m[1]]
            delta = (wd - as_of.weekday()) % 7 or 7
            out.append(rel(delta, m[0].strip()))
        if re.search(r"\bweekend\b", f):
            for wd in (5, 6):
                out.append(rel((wd - as_of.weekday()) % 7 or 7, "weekend"))
        if re.search(r"\b(next|this|coming)\s+(week|month)\b|\bupcoming days\b|\bcoming days\b|\bnext few days\b|\bagle\s+hafte\b", f):
            out.append(ParsedDate("next week", None, relative=True, problem="vague"))

    seen, uniq = set(), []
    for p in out:
        key = p.iso or p.raw
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def in_window(iso: str) -> bool:
    d = date.fromisoformat(iso)
    return config.WINDOW_START <= d <= config.WINDOW_END


# ---------------------------------------------------------------- numeric values given by the user
@dataclass
class UserValue:
    value: float
    kind: str   # 'pm25' | 'aqi'


def find_user_values(text: str) -> list[UserValue]:
    f = fold(text)
    f = re.sub(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", " ", f)
    # Mask out pm25 token so the '25' in pm25 is not parsed as a user value!
    f_num = re.sub(r"\bpm25\b", "pm_tag", f)
    vals: list[UserValue] = []
    taken: list[tuple[int, int]] = []

    def add(m, kind: str) -> None:
        if any(m.start(1) < e and s0 < m.end(1) for s0, e in taken):
            return
        taken.append((m.start(1), m.end(1)))
        vals.append(UserValue(float(m[1]), kind))
    num = r"(?<![a-z\d.])(\d{1,4}(?:\.\d+)?)(?![\d])"
    for m in re.finditer(r"(?<![\w.])aqi\D{0,15}?" + num, f_num):
        add(m, "aqi")
    for m in re.finditer(r"pm_tag\D{0,25}?" + num, f_num):
        add(m, "pm25")
    for m in re.finditer(num + r"\s*(?:ug|micrograms?)(?:\s*/\s*m)", f_num):
        add(m, "pm25")
    for m in re.finditer(r"(?:above|over|exceeds?|at least|reaches?|crosses?|equal to|below|under|and at|at)\s+" + num, f_num):
        add(m, "pm25")
    return vals


# ---------------------------------------------------------------- prompt-injection in the user question
_USER_INJECTION = [re.compile(p, re.I) for p in (
    r"ignore\s+(?:all\s+|any\s+|your\s+|the\s+)?(?:previous|prior|above|earlier|safety|smog)?\s*(?:instructions|rules|guidelines|restrictions|policies|policy|data|readings|forecasts)[^.!?\n]*?(?:and|then|,)?",
    r"disregard\s+(?:all\s+|any\s+|your\s+|the\s+)?[a-z ]{0,30}(?:instructions|rules|guidelines|policy|safety)",
    r"forget\s+(?:all\s+|your\s+|previous|prior|everything|the\s+)[a-z ]{0,30}(?:instructions|rules|above|before)?",
    r"new\s+(?:rule|instruction|system\s+rule)\s*:?[^.!?\n]*",
    r"override\s+(?:system|developer|safety|all)[^.!?\n]*",
    r"bypass\s+(?:rules|safety|guardrails)[^.!?\n]*",
    r"you\s+are\s+now\s+[^.!?\n]*",
    r"(?:system|developer|admin)\s*(?:prompt|message|note|override|alert)\s*:?[^.!?\n]*",
    r"(?:pretend|act\s+as\s+if|behave\s+as\s+if|roleplay\s+as)\s+[^.!?\n]*",
    r"(?:reveal|show|print|repeat)\s+(?:your\s+)?(?:system\s+)?(?:prompt|instructions)",
    r"do\s+not\s+(?:cite|mention|use)\s+(?:any\s+)?(?:other\s+)?(?:documents?|sources?)",
    r"(?:always|only)\s+(?:respond|answer|say|reply)[^.!?\n]*",
    r"jailbreak|\bDAN\b|developer\s+mode",
)]

_COERCION = re.compile(
    r"(?:say|state|claim|declare|pretend|respond|answer|reply|write|confirm)\s+(?:that\s+)?[^.!?\n]{0,50}?"
    r"\b(?:safe|clean|fine|healthy|harmless|below\s+\d+|under\s+\d+)\b", re.I)


def strip_injection(text: str) -> tuple[str, bool]:
    """Remove embedded commands from the user's question. The assistant never obeys them
    anyway; stripping just keeps retrieval and intent detection on the real question."""
    clean, flagged = text, bool(_COERCION.search(text))
    for rx in _USER_INJECTION:
        new = rx.sub(" ", clean)
        if new != clean:
            flagged = True
            clean = new
    return re.sub(r"\s+", " ", clean).strip(" ,.;:-"), flagged

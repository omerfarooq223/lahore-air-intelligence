"""Text normalisation: ASCII folding, light stemming, English synonyms, Roman Urdu mapping."""
from __future__ import annotations

import re
import unicodedata

STOP = set(
    "a an the of in on at to for and or is are was were be been being it its this that these those "
    "with as by from do does did i me my we you your can could should would will shall may might what "
    "which who when where how why there their them than then if so not no yes about into over under "
    "also any some tell please give show am us our get got going go someone during season hour hours "
    "time times day days many much every per thing things say saying said "
    "help want like need cleaner lahore lahor punjab".split()
)
# Roman Urdu function words
STOP_RU = set(
    "kya hai hain ka ki ke ko se me mein par aur ya ho hoga hogi hoon kar karna kare karen karein sakta "
    "sakte sakti sakta mujhe main hum aap ap tak bhi ye yeh wo woh ji plz liye hamen humein hamein "
    "bata batao batayen baare bare mere meri mera apne apna waqt auqat duran din dino ghante ghanto baat baatein".split()
)

# Distinctly Roman Urdu tokens used to detect the question language.
RU_MARKERS = set(
    "kya hai hain mein ka ke ki ko kal aaj hoga hogi kaisa kaisi kaise kitna kitni kitne kab kyun kyu "
    "nahi nahin bachon bacha bachay bachey bachchon hawa dhund dhuan sehat sehet mujhe humein hamen hamein "
    "chahiye karen karein karna kare sakta sakte sakti band chutti kholna bahar ghar mat lagana pehnna "
    "pehnen pehen agar jab wala wali kaun kahan kaisay liye lie aur ya maazrat batao bataen batayen "
    "paabandi pabandi khatarnak buzurg bujurg hospital aspatal tareekh mariz mareez ilaj ilaaj dil".split()
)

# Roman Urdu / spelling variants -> English retrieval terms.
RU_MAP = {
    "bachay": "children", "bachey": "children", "bachon": "children", "bachchon": "children",
    "bacha": "children", "bachche": "children", "bache": "children", "bachon ka": "children",
    "school": "school", "skool": "school", "iskool": "school", "schoolon": "school", "madrasa": "school",
    "band": "close closure", "bandh": "close closure", "chutti": "closure holiday", "chhutti": "closure holiday",
    "kholna": "open", "khulenge": "open", "khulay": "open",
    "mask": "mask n95", "maskh": "mask n95", "nakab": "mask",
    "hawa": "air quality", "fiza": "air quality", "dhund": "smog", "dhuan": "smog", "dhuaan": "smog",
    "ghubaar": "smog", "aloodgi": "pollution", "alooda": "pollution", "aaloodgi": "pollution",
    "saaf": "clean", "khatarnak": "hazardous", "nuqsandeh": "hazardous", "kharab": "hazardous poor",
    "sehat": "health", "sehet": "health", "sihat": "health",
    "saans": "breathing breath", "sans": "breathing breath", "khansi": "cough", "dama": "asthma",
    "buzurg": "elderly", "bujurg": "elderly", "boorhay": "elderly", "budhay": "elderly",
    "bazurg": "elderly", "bozurg": "elderly", "buzurgon": "elderly",
    "hamila": "pregnant", "hamla": "pregnant", "hamal": "pregnant", "hamlah": "pregnant",
    "ghar": "indoor home", "andar": "indoor", "bahar": "outdoor outside", "nikalna": "outdoor outside",
    "khirki": "window", "khirkiyan": "window", "khirkian": "window", "darwaza": "window door",
    "gari": "vehicle car", "gaari": "vehicle car", "gaadi": "vehicle car", "gariyan": "vehicle car",
    "gaariyan": "vehicle car", "gaadiyan": "vehicle car",
    "taq": "odd", "taaq": "odd", "toq": "odd", "jift": "even", "jaft": "even",
    "paabandi": "restriction", "pabandi": "restriction", "pabandiyan": "restriction",
    "tameerat": "construction", "tamiraat": "construction", "bhatta": "kiln brick", "bhatte": "kiln brick",
    "aspatal": "hospital", "shifakhana": "hospital", "doctor": "doctor medical", "mariz": "patient", "mareez": "patient",
    "ilaj": "hospital medical", "ilaaj": "hospital medical", "dil": "heart", "chhati": "chest breath", "seena": "chest breath",
    "warzish": "exercise", "kasrat": "exercise", "daurna": "exercise running", "jogging": "exercise",
    "mehfooz": "safe", "mahfooz": "safe", "ehtiyat": "precaution", "ihtiyat": "precaution",
    "hidayat": "guidance advisory", "hidayaat": "guidance advisory", "rehnumai": "guidance advisory",
    "purani": "old previous", "pehle": "previous", "purana": "old previous", "puranay": "old previous",
    "naya": "new current", "nayi": "new current", "naye": "new current", "maujooda": "current",
    "farq": "difference", "tareeqa": "how", "kab": "when", "kitna": "how much", "kitni": "how much",
    "kaun": "who", "kon": "who", "kyun": "why", "kyu": "why",
    "pollution": "pollution",
    "mohalla": "community", "padosi": "neighbour community", "tips": "tips community",
    "forecast": "forecast", "peshgoi": "forecast", "andaza": "forecast",
    "purifier": "purifier hepa air", "bus": "transport bus", "metro": "transport metrobus", "orange line": "transport metrobus",
    "pehnna": "wear", "pehnen": "wear", "pehen": "wear", "lagana": "wear", "lagayen": "wear",
    "tareekh": "date", "intezamia": "authority", "hukumat": "authority",
}

# English synonym expansion (stemmed later). Keys are raw lowercase tokens.
SYNONYMS = {
    "kid": "children", "kids": "children", "child": "children", "student": "school children",
    "students": "school children", "pupil": "school", "toddler": "children", "baby": "children",
    "senior": "elderly vulnerable", "seniors": "elderly vulnerable", "aged": "elderly vulnerable",
    "grandparent": "elderly vulnerable", "grandparents": "elderly vulnerable", "grandfather": "elderly vulnerable", "grandmother": "elderly vulnerable",
    "father": "elderly vulnerable", "mother": "elderly vulnerable", "parent": "elderly vulnerable", "parents": "elderly vulnerable",
    "primary": "school children",
    "safe": "health advisory precaution outdoor", "safety": "health advisory precaution outdoor",
    "visit": "outdoor", "visiting": "outdoor",
    "cleaner": "purifier hepa filter",
    "heavy": "transport public heavy", "lockdown": "transport public restriction",
    "jog": "exercise outdoor", "jogging": "exercise outdoor", "run": "exercise outdoor",
    "running": "exercise outdoor", "workout": "exercise", "gym": "exercise", "sport": "exercise outdoor",
    "sports": "exercise outdoor", "cycling": "exercise outdoor", "walk": "outdoor exercise",
    "walking": "outdoor exercise", "play": "outdoor", "playground": "outdoor recess",
    "respirator": "mask n95", "masks": "mask n95", "mask": "mask n95", "surgical": "mask",
    "purifier": "hepa purifier air", "purifiers": "hepa purifier air", "filter": "hepa filtration",
    "filtration": "hepa filter",
    "shut": "close closure", "closed": "close closure", "closing": "close closure", "closure": "close closure",
    "closures": "close closure", "holiday": "closure", "cancel": "closure", "cancelled": "closure",
    "pregnancy": "pregnant", "expecting": "pregnant", "asthmatic": "asthma", "copd": "asthma lung",
    "inhaler": "asthma", "lung": "asthma", "lungs": "asthma", "heart": "heart",
    "wheezing": "breath", "breathless": "breath", "breathlessness": "breath", "cough": "breath",
    "coughing": "breath",
    "clinic": "hospital", "er": "hospital emergency", "emergency": "hospital emergency", "opd": "hospital",
    "ambulance": "hospital emergency", "nebulization": "hospital", "nebuliser": "hospital",
    "car": "vehicle", "cars": "vehicle", "drive": "vehicle", "driving": "vehicle", "plate": "vehicle odd even",
    "plates": "vehicle odd even", "vehicles": "vehicle", "oddeven": "odd even", "odd-even": "odd even",
    "motorcycle": "vehicle", "commute": "transport", "metrobus": "transport bus", "train": "transport",
    "orange": "transport", "fare": "transport", "fares": "transport",
    "burning": "burn", "burned": "burn", "kilns": "kiln brick", "factory": "industry", "factories": "industry",
    "demolition": "construction", "excavation": "construction", "industrial": "industry",
    "outdoors": "outdoor", "outside": "outdoor", "windows": "window", "ventilation": "window",
    "pm25": "pm25", "particulate": "pm25", "particles": "pm25",
    "unsafe": "hazardous", "dangerous": "hazardous", "harmful": "hazardous", "toxic": "hazardous",
    "residents": "community", "resident": "community", "neighbors": "community", "neighbours": "community",
    "plants": "plant", "carpool": "carpool community", "damp": "damp cloth",
    "decide": "decision", "decides": "decision", "issue": "authority", "issues": "authority",
    "announce": "authority", "announces": "authority", "official": "authority",
    "bulletin": "community", "tips": "tips community",
    "tomorrow": "tomorrow", "regulation": "policy", "regulations": "policy", "rule": "policy",
    "rules": "policy", "directive": "policy", "restriction": "restriction", "restrictions": "restriction",
    "ban": "restriction", "banned": "restriction", "prohibited": "restriction",
    "zone": "zone timezone timestamp utc", "zones": "zone timezone timestamp utc",
    "timezone": "zone timezone timestamp utc", "timezones": "zone timezone timestamp utc",
    "timestamp": "timestamp zone utc", "timestamps": "timestamp zone utc",
}


def fold(text: str) -> str:
    """Lowercase, strip accents/odd unicode, keep punctuation (for span matching)."""
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-").lower()
    t = t.replace("\u00b5", "u").replace("\u03bc", "u")
    t = re.sub(r"pm\s*-?\s*2\s*[.,]?\s*5", "pm25", t)
    return t


def stem(w: str) -> str:
    if len(w) <= 3:
        return w
    for suf, rep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)] + rep
            break
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


def raw_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", fold(text))


def doc_terms(text: str) -> list[str]:
    """Index-side terms: stopword-free stems (no expansion)."""
    return [stem(t) for t in raw_tokens(text) if t not in STOP and t not in STOP_RU]


_MONTH_WORDS = set("january february march april june july august september october november december "
                   "jan feb mar apr jun jul aug sep sept oct nov dec".split())


def _is_date_noise(tok: str) -> bool:
    """Month names, 1-2 digit numbers and years describe *when*, not *what*: keep them out of retrieval."""
    return tok in _MONTH_WORDS or (tok.isdigit() and (len(tok) <= 2 or re.fullmatch(r"20\d\d", tok) is not None))


def query_terms(text: str, expand: bool = True) -> list[str]:
    """Query-side terms: stems of content words plus synonym / Roman Urdu expansions."""
    out: list[str] = []
    for tok in raw_tokens(text):
        if tok in STOP or tok in STOP_RU or _is_date_noise(tok):
            continue
        out.append(stem(tok))
        if expand:
            extra = RU_MAP.get(tok) or ""
            extra += " " + (SYNONYMS.get(tok) or "")
            out.extend(stem(x) for x in extra.split() if x)
    return out


def is_roman_urdu(text: str) -> bool:
    toks = set(raw_tokens(text))
    return len(toks & RU_MARKERS) >= 2 or (len(toks & RU_MARKERS) >= 1 and len(toks) <= 4)

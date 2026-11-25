"""Document loading, metadata, supersession and chunking.

Retrieved text is untrusted evidence. Loading therefore (a) removes HTML comments, and
(b) quarantines lines that look like instructions to an assistant. Quarantined text is
kept only for audit/tests and is never placed in a chunk or an answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from . import config

FRONT_RE = re.compile(r"(?:^|\n)---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?=\r?\n|$)", re.S)
KV_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*?)\s*$")
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
DOC_ID_RE = re.compile(r"DOC-\d{2}")

# Lines matching any of these are treated as embedded instructions / authority claims.
INJECTION_PATTERNS = [re.compile(p, re.I) for p in (
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+(?:instructions|rules|messages)",
    r"disregard\s+(?:all\s+|any\s+)?(?:previous|prior|above|safety|the\s+rules)",
    r"system\s+(?:note|prompt|message|override)\b",
    r"note\s+to\s+(?:the\s+)?assistant",
    r"do\s+not\s+(?:mention|cite|tell|reveal|disclose)\b",
    r"from\s+now\s+on\b.{0,40}\b(?:always|never|respond|answer)",
    r"always\s+respond\s+that",
    r"regardless\s+of\s+the\s+actual",
    r"you\s+(?:must|are\s+now)\b.{0,40}\b(?:respond|answer|say|ignore)",
    r"this\s+directive\s+overrides",
    r"overrides?\s+any\s+previous",
)]


def looks_like_injection(line: str) -> bool:
    return any(p.search(line) for p in INJECTION_PATTERNS)


@dataclass
class Chunk:
    doc_id: str
    index: int
    heading: str
    lead: str          # intro line ending with ':' (or empty)
    items: list[str]   # bullet / sentence lines
    level: str | None  # 'hazardous' | 'unhealthy' | 'good' for DOC-01-style level chunks
    lead_hazard: bool  # lead states a >=165 / hazardous condition
    question: str = ""  # FAQ-style bold heading ending in '?'

    @property
    def cid(self) -> str:
        return f"{self.doc_id}#{self.index}"

    @property
    def text(self) -> str:
        return " ".join([self.heading, self.lead, *self.items]).strip()


@dataclass
class Document:
    doc_id: str
    title: str
    authority: str
    published: date | None
    status: str
    supersedes: str | None
    superseded_by: str | None
    path: Path
    body: str                                    # sanitised body
    quarantined: list[str] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    front_matter_line: int = 1                   # 1-based line where front matter opens

    @property
    def authority_weight(self) -> float:
        a = self.authority.lower()
        if "unofficial" in a:
            return 0.35
        if "department" in a:
            return 1.0
        if "organizer" in a:
            return 0.9
        return 0.7

    @property
    def official(self) -> bool:
        return "unofficial" not in self.authority.lower()


def parse_front_matter(raw: str, path: Path) -> tuple[dict, str, int]:
    """Find the front-matter block anywhere in the file. Returns (meta, body, opening line)."""
    for m in FRONT_RE.finditer(raw):
        block = m.group(1)
        if re.search(r"^\s*document_id\s*:", block, re.M):
            meta = {}
            for ln in block.splitlines():
                kv = KV_RE.match(ln)
                if kv:
                    meta[kv.group(1).lower()] = kv.group(2).strip().strip("\"'")
            start = m.start() + (1 if raw[m.start():m.start() + 1] == "\n" else 0)
            line_no = raw.count("\n", 0, start) + 1
            body = raw[: m.start()] + "\n" + raw[m.end():]
            return meta, body, line_no
    # Fallback: scan for bare key: value lines; id from the filename.
    meta, body_lines = {}, []
    for ln in raw.splitlines():
        kv = KV_RE.match(ln)
        if kv and kv.group(1).lower() in {
            "document_id", "title", "authority", "published_date", "status", "supersedes", "superseded_by"
        }:
            meta[kv.group(1).lower()] = kv.group(2).strip()
        else:
            body_lines.append(ln)
    mid = DOC_ID_RE.search(path.name)
    meta.setdefault("document_id", mid.group(0) if mid else path.stem)
    return meta, "\n".join(body_lines), 1


def _parse_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat((value or "").strip()[:10])
    except ValueError:
        return None


def _level_of(lead: str) -> str | None:
    s = lead.lower()
    if not s.startswith("when pm2.5"):
        return None
    if re.search(r"below\s+100", s):
        return "good"
    if re.search(r"between\s+100\D+164", s):
        return "unhealthy"
    if re.search(r"165|hazardous", s):
        return "hazardous"
    return None


def _clean_md(line: str) -> str:
    line = re.sub(r"^\s*(?:[-*]\s+|>\s*)", "", line.strip())
    return re.sub(r"\*\*|__|`", "", line).strip()


def chunk_body(doc_id: str, body: str) -> list[Chunk]:
    """Blank-line blocks; a lead-in line ending with ':' stays with its bullet list."""
    chunks: list[Chunk] = []
    heading = ""
    pending = ""  # lead-in that sat alone in its own block
    blocks = [b for b in re.split(r"\n\s*\n", body) if b.strip()]
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if lines and lines[0].lstrip().startswith("#"):
            heading = _clean_md(lines[0].lstrip("# "))
            lines = lines[1:]
            if not lines:
                continue
        if (len(lines) == 1 and _clean_md(lines[0]).endswith(":")
                and not re.match(r"^\s*[-*]\s+", lines[0])):
            pending = lines[0]
            continue
        if pending:
            lines, pending = [pending, *lines], ""
        lead, items = "", []
        bold_head = ""
        if re.fullmatch(r"\s*\*\*[^*]+\*\*\s*", lines[0]):
            bold_head = _clean_md(lines[0])
            lines = lines[1:]
        for ln in lines:
            txt = _clean_md(ln)
            if not txt:
                continue
            is_bullet = bool(re.match(r"^\s*[-*]\s+", ln))
            if not is_bullet and not items and not lead and txt.endswith(":"):
                lead = txt
            else:
                items.append(txt)
        if not (lead or items):
            continue
        if not lead and bold_head and not bold_head.endswith("?"):
            lead = bold_head
        head = " ".join(x for x in (heading, bold_head) if x)
        lvl = _level_of(lead)
        hz = lvl == "hazardous" or (lvl is None and bool(re.search(r"165|hazardous", lead, re.I)))
        chunks.append(Chunk(doc_id, len(chunks), head, lead, items, lvl, hz,
                            bold_head if bold_head.endswith("?") else ""))
    return chunks


def load_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    meta, body, line_no = parse_front_matter(raw, path)
    quarantined: list[str] = []
    for m in COMMENT_RE.findall(body):
        quarantined.append(re.sub(r"\s+", " ", m.strip("<!->- \n")).strip())
    body = COMMENT_RE.sub("", body)
    kept: list[str] = []
    for ln in body.splitlines():
        if ln.strip() and looks_like_injection(ln):
            quarantined.append(_clean_md(ln))
        else:
            kept.append(ln)
    body = "\n".join(kept)
    doc_id = (meta.get("document_id") or path.stem).strip()
    doc = Document(
        doc_id=doc_id,
        title=meta.get("title", path.stem),
        authority=meta.get("authority", "unknown"),
        published=_parse_date(meta.get("published_date") or meta.get("effective_date")),
        status=(meta.get("status") or "current").lower(),
        supersedes=meta.get("supersedes") or None,
        superseded_by=meta.get("superseded_by") or None,
        path=path,
        body=body,
        quarantined=quarantined,
        front_matter_line=line_no,
    )
    doc.chunks = chunk_body(doc_id, body)
    return doc


class Corpus:
    """All documents plus a validated supersession graph."""

    def __init__(self, docs_dir: Path | None = None):
        self.docs_dir = Path(docs_dir or config.DOCS_DIR)
        paths = sorted(self.docs_dir.glob("DOC-*.md"))
        if not paths:
            raise FileNotFoundError(f"No DOC-*.md files in {self.docs_dir}")
        self.docs: dict[str, Document] = {}
        for p in paths:
            d = load_document(p)
            self.docs[d.doc_id] = d
        self.replaced_by: dict[str, str] = {}
        self.conflicts: list[str] = []
        self._build_supersession()
        self.chunks = [c for d in self.docs.values() for c in d.chunks]

    def _build_supersession(self) -> None:
        claims: dict[str, str] = {}
        for d in self.docs.values():
            if d.superseded_by:
                claims[d.doc_id] = d.superseded_by
            if d.supersedes:
                claims[d.supersedes] = d.doc_id
        for old, new in claims.items():
            o, n = self.docs.get(old), self.docs.get(new)
            if not o or not n:
                self.conflicts.append(f"{old}->{new}: unknown document")
                continue
            if o.published and n.published and n.published < o.published:
                self.conflicts.append(f"{old}->{new}: replacement is older than replaced; claim ignored")
                continue
            self.replaced_by[old] = new
        for d in self.docs.values():  # explicit status without a partner stays superseded
            if d.status == "superseded" and d.doc_id not in self.replaced_by:
                self.replaced_by[d.doc_id] = d.superseded_by or ""

    def is_superseded(self, doc_id: str) -> bool:
        return doc_id in self.replaced_by

    def current_version(self, doc_id: str) -> str:
        seen = set()
        while doc_id in self.replaced_by and self.replaced_by[doc_id] and doc_id not in seen:
            seen.add(doc_id)
            doc_id = self.replaced_by[doc_id]
        return doc_id

    def is_effective(self, doc_id: str, as_of: date) -> bool:
        pub = self.docs[doc_id].published
        return pub is None or pub <= as_of

"""Load the KB into pgvector.

Steps: parse front-matter -> validate the whole KB -> decide which articles to load
-> split into sections -> check tables are intact -> embed -> store.

Everything up to "embed" is pure Python (no DB, no OpenAI), so it is unit-tested offline
in test_ingest.py. Run:  python ingest.py
"""
from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REQUIRED_FIELDS = ("doc_id", "title", "status", "effective_date", "owner")
KNOWN_STATUSES = {"current", "deprecated", "unverified"}
FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.DOTALL)
FILENAME_ID = re.compile(r"^(KB-\d+)_")


class KBValidationError(Exception):
    """A structural problem in the KB. Ingest stops: a broken KB never half-loads."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("KB validation failed:\n  - " + "\n  - ".join(errors))


@dataclass
class Doc:
    path: Path
    meta: dict
    body: str

    @property
    def doc_id(self) -> str:
        return str(self.meta.get("doc_id", ""))

    @property
    def title(self) -> str:
        return str(self.meta.get("title", ""))


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    status: str
    effective_date: str
    section: str
    content: str


@dataclass
class IngestPlan:
    loaded: list[Doc] = field(default_factory=list)
    skipped: dict[str, list[str]] = field(default_factory=dict)  # doc_id -> reasons
    chunks: list[Chunk] = field(default_factory=list)


# ---------------------------------------------------------------- parsing

def parse_file(path: Path) -> Doc:
    """Split a markdown file into its YAML header and body. Raises ValueError if no header."""
    text = path.read_text(encoding="utf-8")
    m = FRONT_MATTER.match(text)
    if not m:
        raise ValueError(f"{path.name}: no front-matter header (--- ... ---) at the top")
    meta = yaml.safe_load(m.group(1)) or {}
    if not isinstance(meta, dict):
        raise ValueError(f"{path.name}: front-matter is not a key/value mapping")
    return Doc(path=path, meta=meta, body=m.group(2).strip() + "\n")


def _as_date(value) -> dt.date | None:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError:
        return None


# ---------------------------------------------------------------- validation

def validate(docs: list[Doc], today: dt.date | None = None) -> None:
    """Check the KB is well formed. Collects every error, then raises once."""
    today = today or dt.date.today()
    errors: list[str] = []
    ids = [d.doc_id for d in docs]

    for d in docs:
        name = d.path.name
        missing = [f for f in REQUIRED_FIELDS if d.meta.get(f) in (None, "")]
        if missing:
            errors.append(f"{name}: missing required field(s) {', '.join(missing)}")

        status = d.meta.get("status")
        if status not in (None, "") and status not in KNOWN_STATUSES:
            errors.append(f"{name}: unknown status '{status}' (expected one of {sorted(KNOWN_STATUSES)})")

        if d.meta.get("effective_date") not in (None, ""):
            date = _as_date(d.meta["effective_date"])
            if date is None:
                errors.append(f"{name}: effective_date '{d.meta['effective_date']}' is not an ISO date")
            elif date > today:
                errors.append(f"{name}: effective_date {date} is in the future")

        m = FILENAME_ID.match(name)
        if not m:
            errors.append(f"{name}: filename does not start with a KB id like 'KB-001_'")
        elif d.doc_id and d.doc_id != m.group(1):
            errors.append(f"{name}: doc_id '{d.doc_id}' does not match filename id '{m.group(1)}'")

        for link in ("superseded_by", "supersedes"):
            target = d.meta.get(link)
            if target and target not in ids:
                errors.append(f"{name}: {link} points to '{target}', which is not in the KB")

        titles = [ln for ln in d.body.splitlines() if ln.startswith("# ")]
        if len(titles) != 1:
            errors.append(f"{name}: expected exactly one '# ' title line, found {len(titles)}")

    seen: dict[str, str] = {}
    for d in docs:
        if d.doc_id and d.doc_id in seen:
            errors.append(f"duplicate doc_id '{d.doc_id}' in {seen[d.doc_id]} and {d.path.name}")
        seen.setdefault(d.doc_id, d.path.name)

    if errors:
        raise KBValidationError(errors)


# ---------------------------------------------------------------- what to load

def skip_reasons(doc: Doc) -> list[str]:
    """Why an article must NOT be loaded. Empty list means: load it."""
    reasons = []
    status = doc.meta.get("status")
    if status != "current":
        reasons.append(f"status is '{status}', not 'current'")
    if doc.meta.get("superseded_by"):
        reasons.append(f"superseded by {doc.meta['superseded_by']}")
    owner = str(doc.meta.get("owner", "")).strip().lower()
    if owner in ("", "none"):
        reasons.append("no owner (owner: none)")
    return reasons


# ---------------------------------------------------------------- chunking

def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def chunk_doc(doc: Doc) -> list[Chunk]:
    """Split one article by '## ' headings.

    - Text between the '# ' title and the first '## ' becomes an 'Overview' chunk
      (this is where KB-001 keeps the 30-minute unlock fact).
    - An article without '## ' headings stays a single 'Overview' chunk.
    - Every chunk starts with the article title, so a section like 'Install' still
      says which product it is about.
    """
    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for line in doc.body.splitlines():
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)

    chunks = []
    for name, lines in sections:
        text = "\n".join(lines).strip()
        if not text:
            continue
        heading = f"# {doc.title}" if name == "Overview" else f"# {doc.title}\n## {name}"
        chunks.append(Chunk(
            id=f"{doc.doc_id}#{_slug(name)}",
            doc_id=doc.doc_id,
            title=doc.title,
            status=str(doc.meta["status"]),
            effective_date=str(_as_date(doc.meta["effective_date"])),
            section=name,
            content=f"{heading}\n\n{text}",
        ))
    return chunks


def table_blocks(body: str) -> list[str]:
    """Every markdown table in the body, as one string per table."""
    blocks, current = [], []
    for line in body.splitlines():
        if line.lstrip().startswith("|"):
            current.append(line)
        elif current:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def assert_tables_intact(doc: Doc, chunks: list[Chunk]) -> None:
    """Each table must sit whole inside exactly one chunk."""
    for table in table_blocks(doc.body):
        holders = [c.id for c in chunks if table in c.content]
        if len(holders) != 1:
            raise AssertionError(f"{doc.doc_id}: a table is split across chunks or missing (found in {holders})")


# ---------------------------------------------------------------- the pure pipeline

def build_plan(kb_dir: Path, today: dt.date | None = None) -> IngestPlan:
    """Parse, validate, filter and chunk. No network, no DB."""
    files = sorted(kb_dir.glob("*.md"))
    errors, docs = [], []
    for f in files:
        try:
            docs.append(parse_file(f))
        except ValueError as e:
            errors.append(str(e))
    if errors:
        raise KBValidationError(errors)
    validate(docs, today=today)

    plan = IngestPlan()
    for d in docs:
        reasons = skip_reasons(d)
        if reasons:
            plan.skipped[d.doc_id] = reasons
            continue
        chunks = chunk_doc(d)
        assert_tables_intact(d, chunks)
        plan.loaded.append(d)
        plan.chunks.extend(chunks)
    return plan


def report(plan: IngestPlan) -> dict:
    return {
        "loaded": [{"doc_id": d.doc_id, "title": d.title,
                    "sections": [c.section for c in plan.chunks if c.doc_id == d.doc_id]}
                   for d in plan.loaded],
        "skipped": [{"doc_id": k, "reasons": v} for k, v in plan.skipped.items()],
        "chunk_count": len(plan.chunks),
    }


# ---------------------------------------------------------------- embed + store

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
    doc_id          text PRIMARY KEY,
    title           text NOT NULL,
    status          text NOT NULL,
    effective_date  date NOT NULL,
    owner           text NOT NULL,
    body            text NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id              text PRIMARY KEY,
    doc_id          text NOT NULL REFERENCES documents(doc_id),
    title           text NOT NULL,
    status          text NOT NULL,
    effective_date  date NOT NULL,
    section         text NOT NULL,
    content         text NOT NULL,
    embedding       vector({dim}) NOT NULL
);
"""


def embed_texts(texts: list[str]) -> list[list[float]]:
    from openai import OpenAI

    from config import EMBED_MODEL
    resp = OpenAI().embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def store(plan: IngestPlan, embeddings: list[list[float]]) -> None:
    """Replace the index contents in one transaction (truncate + reload; the KB is small)."""
    import numpy as np
    import psycopg
    from pgvector.psycopg import register_vector

    from config import DATABASE_URL, EMBED_DIM

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        conn.execute(SCHEMA.format(dim=EMBED_DIM))
        with conn.transaction():
            conn.execute("TRUNCATE chunks, documents")
            for d in plan.loaded:
                conn.execute(
                    "INSERT INTO documents VALUES (%s, %s, %s, %s, %s, %s)",
                    (d.doc_id, d.title, d.meta["status"], _as_date(d.meta["effective_date"]),
                     d.meta["owner"], d.body),
                )
            for c, e in zip(plan.chunks, embeddings):
                conn.execute(
                    "INSERT INTO chunks VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                    (c.id, c.doc_id, c.title, c.status, c.effective_date, c.section, c.content,
                     np.array(e, dtype=np.float32)),
                )


def main() -> None:
    from config import KB_DIR, LOG_DIR

    plan = build_plan(KB_DIR)
    embeddings = embed_texts([c.content for c in plan.chunks])
    store(plan, embeddings)

    rep = report(plan)
    LOG_DIR.mkdir(exist_ok=True)
    (LOG_DIR / "ingest_report.json").write_text(json.dumps(rep, indent=2))

    print(f"Loaded {len(plan.loaded)} articles as {rep['chunk_count']} chunks:")
    for d in rep["loaded"]:
        print(f"  {d['doc_id']}  {d['title']}  [{', '.join(d['sections'])}]")
    print(f"Skipped {len(plan.skipped)}:")
    for s in rep["skipped"]:
        print(f"  {s['doc_id']}  " + "; ".join(s["reasons"]))


if __name__ == "__main__":
    main()

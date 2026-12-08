"""Offline tests for ingest.py: no OpenAI key, no database needed."""
import datetime as dt
from pathlib import Path

import pytest

from ingest import KBValidationError, build_plan

KB = Path(__file__).parent / "kb"
TODAY = dt.date(2026, 12, 8)


# ------------------------------------------------------------------ the real KB

@pytest.fixture(scope="module")
def plan():
    return build_plan(KB, today=TODAY)


def test_real_kb_loads_seven_current_articles(plan):
    assert sorted(d.doc_id for d in plan.loaded) == [
        "KB-001", "KB-003", "KB-004", "KB-005", "KB-006", "KB-007", "KB-008"]


def test_deprecated_and_unverified_are_skipped_with_reasons(plan):
    assert set(plan.skipped) == {"KB-002", "KB-099"}
    kb002 = " ".join(plan.skipped["KB-002"])
    assert "deprecated" in kb002 and "KB-007" in kb002
    kb099 = " ".join(plan.skipped["KB-099"])
    assert "unverified" in kb099 and "owner" in kb099


def test_skipped_articles_have_no_chunks(plan):
    assert not [c for c in plan.chunks if c.doc_id in ("KB-002", "KB-099")]
    assert not [c for c in plan.chunks if "SecureLink client v6" in c.content]
    assert not [c for c in plan.chunks if "antivirus and Windows Defender permanently" in c.content]


def test_kb001_overview_keeps_lockout_fact(plan):
    overview = next(c for c in plan.chunks if c.id == "KB-001#overview")
    assert "30 minutes" in overview.content and "5 failed sign-in attempts" in overview.content


def test_sla_table_is_whole_in_one_chunk(plan):
    holders = [c for c in plan.chunks if "| P1 |" in c.content]
    assert len(holders) == 1
    assert all(p in holders[0].content for p in ("| P1 |", "| P2 |", "| P3 |", "| P4 |"))


def test_zentunnel_error_table_is_whole_in_one_chunk(plan):
    holders = [c for c in plan.chunks if "ZT-401" in c.content]
    assert len(holders) == 1
    for row in ("ZT-401", "ZT-503", "Negotiating", "WMS will not open"):
        assert row in holders[0].content


def test_every_chunk_starts_with_its_article_title(plan):
    for c in plan.chunks:
        assert c.content.startswith(f"# {c.title}")


def test_chunk_ids_are_unique_and_metadata_present(plan):
    ids = [c.id for c in plan.chunks]
    assert len(ids) == len(set(ids))
    for c in plan.chunks:
        assert c.doc_id and c.title and c.status == "current" and c.effective_date


# ------------------------------------------------------------------ fake bad documents

GOOD = """---
doc_id: {id}
title: Test article
status: {status}
effective_date: {date}
owner: {owner}
{extra}---
# Test article

Some content.
"""


def write(dirpath: Path, filename: str, *, id=None, status="current", date="2025-01-01",
          owner="Service Desk", extra="", raw=None):
    doc_id = id or filename.split("_")[0]
    text = raw if raw is not None else GOOD.format(id=doc_id, status=status, date=date,
                                                   owner=owner, extra=extra)
    (dirpath / filename).write_text(text)


def errors_for(kb_dir):
    with pytest.raises(KBValidationError) as exc:
        build_plan(kb_dir, today=TODAY)
    return " | ".join(exc.value.errors)


def test_fake_good_doc_loads(tmp_path):
    write(tmp_path, "KB-100_ok.md")
    p = build_plan(tmp_path, today=TODAY)
    assert [d.doc_id for d in p.loaded] == ["KB-100"]


def test_missing_status_is_an_error(tmp_path):
    write(tmp_path, "KB-100_x.md", raw="---\ndoc_id: KB-100\ntitle: T\neffective_date: 2025-01-01\nowner: X\n---\n# T\n\nbody\n")
    assert "missing required field(s) status" in errors_for(tmp_path)


def test_doc_id_not_matching_filename_is_an_error(tmp_path):
    write(tmp_path, "KB-100_x.md", id="KB-101")
    assert "does not match filename id" in errors_for(tmp_path)


def test_duplicate_doc_id_is_an_error(tmp_path):
    write(tmp_path, "KB-100_a.md")
    write(tmp_path, "KB-100_b.md")
    assert "duplicate doc_id 'KB-100'" in errors_for(tmp_path)


def test_current_but_owner_none_is_skipped(tmp_path):
    write(tmp_path, "KB-100_x.md", owner="none")
    p = build_plan(tmp_path, today=TODAY)
    assert p.loaded == [] and "owner" in " ".join(p.skipped["KB-100"])


def test_unknown_status_is_an_error(tmp_path):
    write(tmp_path, "KB-100_x.md", status="draft")
    assert "unknown status 'draft'" in errors_for(tmp_path)


def test_superseded_by_missing_target_is_an_error(tmp_path):
    write(tmp_path, "KB-100_x.md", status="deprecated", extra="superseded_by: KB-404\n")
    assert "superseded_by points to 'KB-404'" in errors_for(tmp_path)


def test_no_front_matter_is_an_error(tmp_path):
    write(tmp_path, "KB-100_x.md", raw="# Just a title\n\nNo header here.\n")
    assert "no front-matter" in errors_for(tmp_path)


def test_future_effective_date_is_an_error(tmp_path):
    write(tmp_path, "KB-100_x.md", date="2027-01-01")
    assert "is in the future" in errors_for(tmp_path)


def test_one_bad_file_stops_the_whole_ingest(tmp_path):
    write(tmp_path, "KB-100_ok.md")
    write(tmp_path, "KB-101_bad.md", status="draft")
    errors_for(tmp_path)  # raises: the good file is not half-loaded on its own

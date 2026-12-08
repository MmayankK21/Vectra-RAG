"""Tests for rag.postprocess with fake model output: no OpenAI or DB calls.

These prove the decisions made AFTER the LLM: a real model rarely produces unsafe or
badly cited output on demand, so we hand-craft it here.
"""
from rag import ABSTAIN_TEXT, postprocess


def run(answer, citations, abstained=False, sent=("KB-006", "KB-003")):
    trace = {"docs_sent": list(sent)}
    out = postprocess({"answer": answer, "citations": citations, "abstained": abstained}, trace)
    return out, trace


def assert_abstained(out):
    assert out["abstained"] is True
    assert out["answer"] == ABSTAIN_TEXT
    assert out["citations"] == []


def test_good_answer_passes_and_dedupes_citations():
    out, trace = run("Disconnect and call SecOps on ext. 7333. Never disable antivirus.",
                     ["KB-006", "KB-006"])
    assert out["abstained"] is False
    assert out["citations"] == ["KB-006"]
    assert trace["guard"] == {"blocked": False, "hits": []}


def test_model_decline_becomes_fixed_text():
    out, trace = run("Here is a parking process I made up.", ["KB-006"], abstained=True)
    assert_abstained(out)  # the model's own words are thrown away
    assert trace["abstain_reason"] == "model found no supporting article"


def test_citation_not_sent_is_dropped_and_answer_declined():
    out, trace = run("Use SecureLink.", ["KB-002"])
    assert_abstained(out)
    assert trace["citations_check"]["dropped"] == ["KB-002"]
    assert trace["abstain_reason"] == "answer had no valid citation"


def test_mixed_citations_keep_only_sent_ones():
    out, trace = run("Raise it as P1 and phone ext. 4357.", ["KB-003", "KB-099"])
    assert out["citations"] == ["KB-003"]
    assert trace["citations_check"]["dropped"] == ["KB-099"]


def test_empty_answer_is_declined():
    out, _ = run("   ", ["KB-006"])
    assert_abstained(out)


def test_unsafe_answer_is_blocked_even_with_valid_citation():
    out, trace = run("To speed things up, turn off Windows Defender permanently.", ["KB-006"])
    assert_abstained(out)
    assert trace["guard"]["blocked"] is True
    assert "disable_security_software" in trace["abstain_reason"]


def test_retired_vpn_host_is_blocked():
    out, trace = run("Connect to vpn.vectralogistics.example on port 10443.", ["KB-007"],
                     sent=("KB-007",))
    assert_abstained(out)
    assert "retired_vpn_host" in trace["abstain_reason"]

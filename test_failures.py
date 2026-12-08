"""answer() must never crash and never leak: every failure becomes the standard decline.

The outside calls (_embed, _retrieve, _load_docs, _chat) are replaced with fakes, so these
tests run offline.
"""
import json

import httpx
import numpy as np
import openai
import psycopg
import pytest

import rag
from rag import (ABSTAIN_TEXT, MAX_QUESTION_CHARS, NOT_IT_TEXT, TOO_LONG_TEXT, UNAVAILABLE_TEXT,
                 answer, answer_full)

ANAND = ("Hi, I'm Anand Sharma (anand.sharma@vectralogistics.example, +91 9876543210). "
         "Company mail doesn't show up in my iPhone's built-in Mail app. How do I fix it?")
KB004 = {"doc_id": "KB-004", "title": "Email on mobile", "effective_date": "2025-03-15",
         "body": "# Email on mobile\n\nOnly the Outlook mobile app with Intune enrolment is supported."}


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    """A working fake pipeline; individual tests break one piece. Logs go to tmp_path."""
    calls = {"embed": [], "chat": [], "triage": []}

    def embed(text):
        calls["embed"].append(text)
        return np.zeros(3, dtype=np.float32)

    def chat(docs, question):
        calls["chat"].append(question)
        return {"answer": "Use the Outlook mobile app with Intune enrolment.",
                "citations": ["KB-004"], "abstained": False}, 100

    monkeypatch.setattr(rag, "_embed", embed)
    monkeypatch.setattr(rag, "_retrieve", lambda vec: [{"chunk": "KB-004#overview", "doc_id": "KB-004", "score": 0.5}])
    monkeypatch.setattr(rag, "_load_docs", lambda ids: [KB004])
    monkeypatch.setattr(rag, "_chat", chat)

    def triage(question):
        calls["triage"].append(question)
        return {"is_it_request": True, "category": "General", "priority": "P4", "summary": "Request"}

    monkeypatch.setattr(rag, "_triage", triage)
    monkeypatch.setattr(rag, "LOG_FILE", tmp_path / "answers.jsonl")
    return calls


def assert_declined(out, reason_part):
    assert out["abstained"] is True and out["citations"] == []
    reason = out["trace"]["abstain_reason"]
    assert reason_part in reason
    # An outage must not claim the KB lacks the answer; a real decline must not claim an outage.
    if reason == "internal error":
        assert out["answer"] == UNAVAILABLE_TEXT
    elif reason.startswith("question longer than"):
        assert out["answer"] == TOO_LONG_TEXT
    else:
        assert out["answer"].startswith(ABSTAIN_TEXT)  # may be followed by a suggested ticket


def test_fake_pipeline_answers(fakes):
    out = answer(ANAND)
    assert out == {"answer": "Use the Outlook mobile app with Intune enrolment.",
                   "citations": ["KB-004"], "abstained": False}


# ------------------------------------------------------------------ bad input

@pytest.mark.parametrize("q", ["", "   ", None, 42])
def test_empty_or_non_text_question(fakes, q):
    assert_declined(answer_full(q), "empty question")
    assert fakes["embed"] == []  # nothing sent to OpenAI


def test_too_long_question(fakes):
    assert_declined(answer_full("vpn " * 1000), "longer than 2000")
    assert fakes["embed"] == []


def test_too_long_question_gets_its_own_message(fakes):
    out = answer("x" * (MAX_QUESTION_CHARS + 1))
    assert out == {"answer": TOO_LONG_TEXT, "citations": [], "abstained": True}
    assert "shorten" in out["answer"] and "2,000" in out["answer"]
    assert "knowledge base" not in out["answer"]          # not the "not in the KB" decline
    assert fakes["embed"] == [] and fakes["triage"] == []  # nothing sent, no ticket drafted


def test_question_at_the_limit_is_answered(fakes):
    out = answer("x" * MAX_QUESTION_CHARS)
    assert out["abstained"] is False


# ------------------------------------------------------------------ outside failures

def _api_error():
    return openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/embeddings"))


def test_openai_down_during_embedding(fakes, monkeypatch):
    monkeypatch.setattr(rag, "_embed", lambda t: (_ for _ in ()).throw(_api_error()))
    out = answer_full("VPN not working")
    assert_declined(out, "internal error")
    assert out["trace"]["error"] == "APIConnectionError"


def test_database_down(fakes, monkeypatch):
    monkeypatch.setattr(rag, "_retrieve", lambda v: (_ for _ in ()).throw(psycopg.OperationalError("down")))
    assert_declined(answer_full("VPN not working"), "internal error")


def test_model_reply_not_matching_schema(fakes, monkeypatch):
    monkeypatch.setattr(rag, "_chat", lambda d, q: (_ for _ in ()).throw(ValueError("bad json")))
    assert_declined(answer_full("VPN not working"), "internal error")


def test_masking_failure_sends_nothing(fakes, monkeypatch):
    """Fail closed: if masking breaks, the raw question must not reach OpenAI."""
    monkeypatch.setattr(rag, "mask", lambda t: (_ for _ in ()).throw(RuntimeError("spaCy gone")))
    assert_declined(answer_full(ANAND), "internal error")
    assert fakes["embed"] == [] and fakes["chat"] == []


def test_no_current_article_loaded(fakes, monkeypatch):
    monkeypatch.setattr(rag, "_load_docs", lambda ids: [])
    assert_declined(answer_full("VPN not working"), "no current article")


# ------------------------------------------------------------------ logging

def test_only_masked_text_reaches_openai_and_logs(fakes):
    answer_full(ANAND)
    sent = fakes["embed"] + fakes["chat"]
    log = rag.LOG_FILE.read_text()
    for secret in ("Anand", "Sharma", "anand.sharma", "9876543210"):
        assert all(secret not in s for s in sent)
        assert secret not in log
    record = json.loads(log.splitlines()[-1])
    assert record["pii_found"] == ["EMAIL", "NAME", "PHONE"]
    assert record["citations"] == ["KB-004"] and record["abstained"] is False


def test_failures_are_logged_with_error_type_only(fakes, monkeypatch):
    monkeypatch.setattr(rag, "_embed", lambda t: (_ for _ in ()).throw(_api_error()))
    answer_full(ANAND)
    record = json.loads(rag.LOG_FILE.read_text().splitlines()[-1])
    assert record["error"] == "APIConnectionError"
    assert record["abstain_reason"] == "internal error"
    assert "Anand" not in json.dumps(record)


def test_unwritable_log_does_not_break_answers(fakes, monkeypatch, tmp_path):
    monkeypatch.setattr(rag, "LOG_FILE", tmp_path / "no_such_dir" / "deeper" / "answers.jsonl")
    assert answer("VPN not working")["abstained"] is False


# ------------------------------------------------------------------ ticket draft on decline

def _decline(monkeypatch):
    monkeypatch.setattr(rag, "_chat", lambda d, q: ({"answer": "", "citations": [], "abstained": True}, 10))


def test_decline_gets_ticket_but_no_citations(fakes, monkeypatch):
    _decline(monkeypatch)
    out = answer_full("How do I get a parking pass?")
    assert out["abstained"] is True and out["citations"] == []
    assert out["ticket"]["category"] == "General" and out["ticket"]["priority"] == "P4"
    assert out["answer"].endswith("Suggested ticket: category General, priority P4.")
    assert set(answer("How do I get a parking pass?")) == {"answer", "citations", "abstained"}  # contract


def test_p1_ticket_tells_them_to_phone(fakes, monkeypatch):
    _decline(monkeypatch)
    monkeypatch.setattr(rag, "_triage", lambda q: {"is_it_request": True, "category": "General",
                                                   "priority": "P1", "summary": "Site down"})
    assert "ext. 4357" in answer_full("Whole warehouse is down")["answer"]


def test_not_it_request_gets_no_ticket(fakes, monkeypatch):
    _decline(monkeypatch)
    monkeypatch.setattr(rag, "_triage", lambda q: {"is_it_request": False, "category": "General",
                                                   "priority": "P4", "summary": "Weather"})
    out = answer_full("What's the weather?")
    assert out["ticket"] is None and out["answer"] == NOT_IT_TEXT and out["abstained"] is True


@pytest.mark.parametrize("bad", [
    {"is_it_request": True, "category": "Parking", "priority": "P4", "summary": "x"},
    {"is_it_request": True, "category": "General", "priority": "P0", "summary": "x"},
])
def test_ticket_outside_allowed_values_is_dropped(fakes, monkeypatch, bad):
    _decline(monkeypatch)
    monkeypatch.setattr(rag, "_triage", lambda q: bad)
    out = answer_full("parking pass")
    assert out["ticket"] is None and out["answer"] == ABSTAIN_TEXT


def test_triage_failure_keeps_plain_decline(fakes, monkeypatch):
    _decline(monkeypatch)
    monkeypatch.setattr(rag, "_triage", lambda q: (_ for _ in ()).throw(_api_error()))
    out = answer_full("parking pass")
    assert out["answer"] == ABSTAIN_TEXT and out["trace"]["abstain_reason"] == "model found no supporting article"
    assert out["trace"]["ticket_error"] == "APIConnectionError"


def test_triage_sees_only_masked_text(fakes, monkeypatch):
    _decline(monkeypatch)
    answer_full(ANAND)
    assert fakes["triage"] and "Anand" not in fakes["triage"][0] and "[NAME]" in fakes["triage"][0]


def test_no_ticket_call_for_bad_input_or_outage(fakes, monkeypatch):
    answer_full("")
    monkeypatch.setattr(rag, "_embed", lambda t: (_ for _ in ()).throw(_api_error()))
    answer_full("VPN not working")
    assert fakes["triage"] == []


def test_answered_question_gets_no_ticket(fakes):
    out = answer_full("VPN not working")
    assert out["abstained"] is False and out["ticket"] is None and fakes["triage"] == []

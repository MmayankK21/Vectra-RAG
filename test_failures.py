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
from rag import ABSTAIN_TEXT, UNAVAILABLE_TEXT, answer, answer_full

ANAND = ("Hi, I'm Anand Sharma (anand.sharma@vectralogistics.example, +91 9876543210). "
         "Company mail doesn't show up in my iPhone's built-in Mail app. How do I fix it?")
KB004 = {"doc_id": "KB-004", "title": "Email on mobile", "effective_date": "2025-03-15",
         "body": "# Email on mobile\n\nOnly the Outlook mobile app with Intune enrolment is supported."}


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    """A working fake pipeline; individual tests break one piece. Logs go to tmp_path."""
    calls = {"embed": [], "chat": []}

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
    monkeypatch.setattr(rag, "LOG_FILE", tmp_path / "answers.jsonl")
    return calls


def assert_declined(out, reason_part):
    assert out["abstained"] is True and out["citations"] == []
    reason = out["trace"]["abstain_reason"]
    assert reason_part in reason
    # An outage must not claim the KB lacks the answer; a real decline must not claim an outage.
    assert out["answer"] == (UNAVAILABLE_TEXT if reason == "internal error" else ABSTAIN_TEXT)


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

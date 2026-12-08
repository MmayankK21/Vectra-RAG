"""Offline tests for the demo web app (answer_full is faked)."""
from fastapi.testclient import TestClient

import app as app_module

ANAND = ("Hi, I'm Anand Sharma (anand.sharma@vectralogistics.example, +91 9876543210). "
         "Company mail doesn't show up in my iPhone's built-in Mail app. How do I fix it?")


def fake_answer_full(question):
    return {"answer": "Use the Outlook mobile app.", "citations": ["KB-004"], "abstained": False,
            "ticket": None,
            "trace": {"question_sent": "Hi, I'm [NAME] ([EMAIL], [PHONE]). Company mail ...",
                      "pii_found": ["EMAIL", "NAME", "PHONE"]}}


def client(monkeypatch):
    monkeypatch.setattr(app_module, "answer_full", fake_answer_full)
    return TestClient(app_module.app)


def test_page_is_served(monkeypatch):
    r = client(monkeypatch).get("/")
    assert r.status_code == 200 and "Vectra IT KB assistant" in r.text


def test_page_never_uses_innerhtml():
    """Model output is shown with textContent only, so it cannot inject markup."""
    html = (app_module.ROOT / "static" / "index.html").read_text()
    assert "innerHTML" not in html.replace("never innerHTML", "")


def test_info_lists_samples_and_config(monkeypatch):
    body = client(monkeypatch).get("/info").json()
    assert len(body["samples"]) >= 5 and body["config"]["always_attached"] == "KB-003"


def test_ask_returns_contract_ticket_trace_without_raw_pii(monkeypatch):
    r = client(monkeypatch).post("/ask", json={"question": ANAND})
    body = r.json()
    assert set(body) == {"contract", "ticket", "trace"}
    assert set(body["contract"]) == {"answer", "citations", "abstained"}
    for secret in ("Anand", "Sharma", "9876543210"):
        assert secret not in r.text


def test_ask_requires_a_question_field(monkeypatch):
    assert client(monkeypatch).post("/ask", json={}).status_code == 422

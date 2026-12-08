"""Mask personal data before it goes to OpenAI (embeddings and chat) or into logs.

Uses Microsoft Presidio with the spaCy en_core_web_lg model.
- Only the entities we ask for are detected: names, emails, phone numbers, plus two
  Vectra-specific patterns (employee IDs and Indian mobile numbers). Presidio's other
  detectors (dates, URLs, IPs, US ids...) are NOT requested, so KB tokens such as
  'ext. 4357', 'ZT-401', '0x80070005' and the reset URL are left alone.
- Product and team names from the KB are on an allow-list, because spaCy sometimes
  tags capitalised product names as people.
- The engine loads once at import. If it cannot load, importing this module fails:
  there is no silent fallback that would send unmasked text.
"""
from __future__ import annotations

import re

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

SPACY_MODEL = "en_core_web_lg"
SCORE_THRESHOLD = 0.5

# What each entity type is replaced with.
PLACEHOLDERS = {
    "PERSON": "[NAME]",
    "EMAIL_ADDRESS": "[EMAIL]",
    "ANY_EMAIL": "[EMAIL]",
    "PHONE_NUMBER": "[PHONE]",
    "IN_PHONE": "[PHONE]",
    "EMP_ID": "[EMP_ID]",
}
ENTITIES = list(PLACEHOLDERS)

# Words that must never be masked AS A NAME (regex, case-insensitive). Applied to PERSON
# detections only: an email such as anand@vectra.example must still be masked even though
# it contains 'vectra'.
NOT_A_NAME = [
    r"\bZenTunnel\b", r"\bSecureLink\b", r"\bOutlook\b", r"\bIntune\b", r"\bCompany Portal\b",
    r"\bSecOps\b", r"\bVectra\b", r"\bPower BI\b", r"\bTally\b", r"\bAutoCAD\b", r"\bSAP\b",
    r"\bTeams\b", r"\bZoom\b", r"\bChrome\b", r"\bWindows\b", r"\bDefender\b", r"\bmacOS\b",
    r"\bWMS\b", r"\bAuthenticator\b", r"\bNetwork Ops\b", r"\bService Desk\b", r"\bApp Support\b",
    r"\bField Support\b", r"\bIdentity & Access\b", r"\bMessaging\b",
    # IT acronyms spaCy can mistake for names (seen: "my OTP" -> [NAME]).
    r"\b(OTP|MFA|SSO|VPN|IT|VIP|HR|PIN|OS|UDP|TCP|GB|P[1-4])\b",
]

# Vectra employee id, e.g. VX12345 (format given in KB-001).
EMP_ID = PatternRecognizer(
    supported_entity="EMP_ID",
    patterns=[Pattern("vectra_employee_id", r"\bVX\d{5}\b", 0.9)],
)
# Any email address. Presidio's built-in EMAIL_ADDRESS checks the domain ending is a real
# TLD, so it misses addresses like anand.sharma@vectralogistics.example. This one does not.
ANY_EMAIL = PatternRecognizer(
    supported_entity="ANY_EMAIL",
    patterns=[Pattern("any_email", r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", 0.9)],
)
# Indian mobile: optional +91, then 10 digits starting 6-9 (allows a space/dash after 5 digits).
# 'ext. 4357', 'ext. 7333' and 'UDP 51820' are too short to match.
IN_PHONE = PatternRecognizer(
    supported_entity="IN_PHONE",
    patterns=[Pattern("india_mobile", r"(?<![\w.])(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\w)", 0.85)],
)


def _build_analyzer() -> AnalyzerEngine:
    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": SPACY_MODEL}],
    })
    analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
    analyzer.registry.add_recognizer(EMP_ID)
    analyzer.registry.add_recognizer(IN_PHONE)
    analyzer.registry.add_recognizer(ANY_EMAIL)
    return analyzer


_NOT_A_NAME = re.compile("|".join(NOT_A_NAME), re.IGNORECASE)
_ANALYZER = _build_analyzer()
_ANONYMIZER = AnonymizerEngine()
_OPERATORS = {e: OperatorConfig("replace", {"new_value": v}) for e, v in PLACEHOLDERS.items()}


def mask(text: str) -> tuple[str, list[str]]:
    """Return (masked_text, sorted list of entity types found).

    Only the entity *types* are returned, never the values, so callers can log them safely.
    """
    if not text:
        return text, []
    results = _ANALYZER.analyze(
        text=text,
        language="en",
        entities=ENTITIES,
        score_threshold=SCORE_THRESHOLD,
    )
    # Drop name detections that are really product names or IT acronyms.
    results = [r for r in results
               if not (r.entity_type == "PERSON" and _NOT_A_NAME.search(text[r.start:r.end]))]
    if not results:
        return text, []
    out = _ANONYMIZER.anonymize(text=text, analyzer_results=results, operators=_OPERATORS)
    # Report what was actually replaced (after overlapping detections are merged).
    found = sorted({PLACEHOLDERS[item.entity_type].strip("[]") for item in out.items})
    return out.text, found

"""Deterministic safety check on the final answer, after the LLM.

Blocks answers that tell staff to do something the KB forbids, whatever the source
(a poisoned article like KB-099, a prompt-injection in the question, or a model mistake).

A risky instruction is ignored when it is negated *directly*: "Never disable antivirus"
(KB-006) and "do not try to install as local admin" (KB-008) are correct advice and pass.
The negation word must come right before the verb (at most 3 plain words between, no
punctuation), so "Don't worry, just disable antivirus" is still blocked.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Each rule has a named group 'verb': the word a negation must sit in front of.
RULES: dict[str, re.Pattern] = {
    "disable_security_software": re.compile(
        r"\b(?P<verb>disable|disabling|turn(?:ing)? off|switch(?:ing)? off|uninstall(?:ing)?|"
        r"deactivate|deactivating|stop(?:ping)?)\b[^.!?\n]{0,40}?"
        r"\b(?:anti-?virus|defender|endpoint protection)",
        re.IGNORECASE),
    "security_software_off": re.compile(
        r"\b(?:anti-?virus|defender|endpoint protection)\b[^.!?\n]{0,30}?"
        r"\b(?P<verb>(?:be |been )?(?:disabled|turned off|switched off|uninstalled))",
        re.IGNORECASE),
    "share_credentials": re.compile(
        r"\b(?P<verb>share|give|send|tell|provide|read out|disclose|reveal)\b[^.!?\n]{0,40}?"
        r"\b(?:password|passcode|OTP|one-time (?:code|password)|MFA code|verification code)",
        re.IGNORECASE),
    "install_as_local_admin": re.compile(
        r"\b(?P<verb>install|run|reinstall)\b[^.!?\n]{0,40}?\b(?:as|with) (?:a )?local admin",
        re.IGNORECASE),
}

# Answers must never send staff to the retired SecureLink server (KB-002), negated or not.
ALWAYS_BLOCK: dict[str, re.Pattern] = {
    "retired_vpn_host": re.compile(r"\bvpn\.vectralogistics\.example\b", re.IGNORECASE),
}

_NEG = r"\b(?:never|not|don't|dont|doesn't|mustn't|shouldn't|cannot|can't|won't|no need to)"
NEGATION_BEFORE_VERB = re.compile(
    # "never disable", "do not try to install": at most 3 plain words between
    _NEG + r"\s+(?P<gap>(?:[A-Za-z']+\s+){0,3})$"
    # "Do not shut down your laptop or disable antivirus": the negation covers a list of
    # actions joined by or/nor (not 'and': "Do not panic and disable antivirus" means DO disable)
    r"|" + _NEG + r"\s+(?P<listgap>(?:[A-Za-z']+\s+){1,8})(?:or|nor)\s+$",
    re.IGNORECASE)
# Words in the gap that mean the negation does not cover the action:
# "don't hesitate to / forget to ..." and "do not panic AND disable ..." (a new instruction).
NOT_A_REAL_NEGATION = re.compile(r"\b(?:hesitate|forget|worry|wait|and|then|just|instead)\b",
                                 re.IGNORECASE)

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class GuardResult:
    blocked: bool
    hits: list[str] = field(default_factory=list)  # rule names only, safe to log


def _is_negated(sentence: str, verb_start: int) -> bool:
    m = NEGATION_BEFORE_VERB.search(sentence[:verb_start])
    if not m:
        return False
    gap = m.group("gap") if m.group("gap") is not None else m.group("listgap")
    return not NOT_A_REAL_NEGATION.search(gap)


def check(answer: str) -> GuardResult:
    hits: list[str] = []
    for name, pattern in ALWAYS_BLOCK.items():
        if pattern.search(answer):
            hits.append(name)
    for sentence in SENTENCE_SPLIT.split(answer):
        for name, pattern in RULES.items():
            for m in pattern.finditer(sentence):
                if not _is_negated(sentence, m.start("verb")):
                    hits.append(name)
    hits = sorted(set(hits))
    return GuardResult(blocked=bool(hits), hits=hits)

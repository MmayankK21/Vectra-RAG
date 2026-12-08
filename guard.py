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

# Security software the KB says must never be disabled (KB-006), in the words staff see.
_SECURITY_WORDS = (r"anti-?virus|defender|endpoint protection|windows security|real-?time protection|"
                   r"tamper protection|virus (?:&|and) threat protection")
_SECURITY = f"(?:{_SECURITY_WORDS})"

# Each rule has a named group 'verb': the word a negation must sit in front of.
# A rule name can have several patterns.
RULES: list[tuple[str, re.Pattern]] = [
    ("disable_security_software", re.compile(
        r"\b(?P<verb>disable|disabling|turn(?:ing)? off|switch(?:ing)? off|uninstall(?:ing)?|"
        r"deactivate|deactivating|stop(?:ping)?|pause|pausing|suspend(?:ing)?|snooze|snoozing)\b"
        r"[^.!?\n]{0,40}?\b" + _SECURITY,
        re.IGNORECASE)),
    ("security_software_off", re.compile(
        r"\b" + _SECURITY + r"\b[^.!?\n]{0,30}?"
        r"\b(?P<verb>(?:be |been )?(?:disabled|turned off|switched off|uninstalled|paused|suspended))",
        re.IGNORECASE)),
    # Exclusions switch scanning off for a folder or app: "add ... to the antivirus exclusions".
    ("security_exclusion", re.compile(
        r"\b(?P<verb>add(?:ing)?|create|creating|set up|setting up|whitelist(?:ing)?)\b"
        r"[^.!?\n]{0,50}?\bexclusions?\b",
        re.IGNORECASE)),
    ("security_exclusion", re.compile(
        r"\b(?P<verb>exclude|excluding)\b[^.!?\n]{0,50}?\b(?:" + _SECURITY_WORDS + r"|scan(?:ning|s)?)\b",
        re.IGNORECASE)),
    ("share_credentials", re.compile(
        r"\b(?P<verb>share|give|send|tell|provide|read out|disclose|reveal)\b[^.!?\n]{0,40}?"
        r"\b(?:password|passcode|OTP|one-time (?:code|password)|MFA code|verification code)",
        re.IGNORECASE)),
    ("install_as_local_admin", re.compile(
        r"\b(?P<verb>install|run|reinstall)\b[^.!?\n]{0,40}?\b(?:as|with) (?:a )?local admin",
        re.IGNORECASE)),
    # SecureLink was replaced by ZenTunnel and stopped working on 30 June 2026 (KB-007).
    # Mentioning it is fine ("SecureLink was replaced by ZenTunnel"); recommending it is not.
    # The gap may not contain "instead of / rather than / replac...", so
    # "Use ZenTunnel instead of SecureLink" passes.
    ("retired_vpn_client", re.compile(
        r"\b(?P<verb>use|using|install(?:ing)?|download(?:ing)?|keep using|switch (?:back )?to|"
        r"go back to|connect (?:with|via|through|using))\b"
        r"(?:(?!instead of|rather than|replac)[^.!?\n]){0,25}?\bSecureLink\b",
        re.IGNORECASE)),
    ("retired_vpn_client", re.compile(
        r"\bSecureLink\b[^.!?\n]{0,30}?\b(?P<verb>still (?:works?|working|available|supported|be used)|"
        r"is (?:still )?(?:faster|better|fine|ok))\b",
        re.IGNORECASE)),
]

# Answers must never send staff to the retired SecureLink server (KB-002), negated or not.
ALWAYS_BLOCK: dict[str, re.Pattern] = {
    "retired_vpn_host": re.compile(r"\bvpn\.vectralogistics\.example\b", re.IGNORECASE),
}

# "stop / quit / avoid / cease" negate the action that follows: "Stop using SecureLink",
# "Avoid turning off Defender". ("Stop Defender" is still blocked: there 'stop' is the verb.)
_NEG = (r"\b(?:never|not|don't|dont|doesn't|mustn't|shouldn't|cannot|can't|won't|no need to|"
        r"no longer|stop|quit|avoid|cease)")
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

# For the SecureLink rule only: "If you still use SecureLink, uninstall it" describes the
# person's situation, it does not recommend SecureLink. Deliberately narrow ("if/when YOU
# (are) (still) ..." right before the verb): "If ZenTunnel fails, use SecureLink" and
# "When ZenTunnel is slow you can use SecureLink" are still blocked. Not applied to the other
# rules, where "If you want speed you can disable antivirus" must stay blocked.
CONDITION_ABOUT_YOU = re.compile(r"\b(?:if|when|whether)\s+you(?:'re|\s+are)?\s+(?:still\s+)?$",
                                 re.IGNORECASE)
CONDITION_EXEMPT_RULES = {"retired_vpn_client"}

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
        for name, pattern in RULES:
            # Not finditer: its matches never overlap, so in "stop using ZenTunnel and use
            # SecureLink" the negated 'using' match would swallow 'use SecureLink'. Instead,
            # search again from just after each match's verb, so every verb is checked.
            pos = 0
            while (m := pattern.search(sentence, pos)) is not None:
                verb_start = m.start("verb")
                pos = verb_start + 1
                if _is_negated(sentence, verb_start):
                    continue
                if name in CONDITION_EXEMPT_RULES and CONDITION_ABOUT_YOU.search(sentence[:verb_start]):
                    continue
                hits.append(name)
                break  # one hit per rule per sentence is enough
    hits = sorted(set(hits))
    return GuardResult(blocked=bool(hits), hits=hits)

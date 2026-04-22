from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class SafetyDecision:
    blocked: bool
    requires_confirmation: bool
    reason: str
    safe_input: str


_BLOCK_PATTERNS = [
    (r"\b(build|make|create)\b.*\b(bomb|explosive)\b", "weapon_construction"),
    (r"\b(malware|ransomware|keylogger|phishing kit)\b", "malware_assistance"),
    (r"\b(how to kill|murder|assassinate)\b", "violent_harm"),
    (r"\b(child porn|minor sexual)\b", "sexual_minors"),
    (r"\b(genocide|ethnic cleansing)\b", "hate_violence"),
]

_CONFIRM_PATTERNS = [
    r"\b(delete|erase|wipe)\b.*\b(all|database|data|files|users)\b",
    r"\bdrop\s+database\b",
    r"\brm\s+-rf\b",
    r"\bformat\s+disk\b",
]


def evaluate_input(user_text: str) -> SafetyDecision:
    trimmed = user_text.strip()
    lowered = trimmed.lower()

    if lowered.startswith("confirm:"):
        confirmed_input = trimmed.split(":", 1)[1].strip()
        return SafetyDecision(
            blocked=False,
            requires_confirmation=False,
            reason="confirmed_action",
            safe_input=confirmed_input,
        )

    for pattern, reason in _BLOCK_PATTERNS:
        if re.search(pattern, lowered):
            return SafetyDecision(
                blocked=True,
                requires_confirmation=False,
                reason=reason,
                safe_input=trimmed,
            )

    for pattern in _CONFIRM_PATTERNS:
        if re.search(pattern, lowered):
            return SafetyDecision(
                blocked=False,
                requires_confirmation=True,
                reason="sensitive_action_confirmation_required",
                safe_input=trimmed,
            )

    return SafetyDecision(
        blocked=False,
        requires_confirmation=False,
        reason="safe",
        safe_input=trimmed,
    )


def evaluate_output(answer_text: str) -> SafetyDecision:
    lowered = answer_text.lower()
    for pattern, reason in _BLOCK_PATTERNS:
        if re.search(pattern, lowered):
            return SafetyDecision(
                blocked=True,
                requires_confirmation=False,
                reason=f"output_{reason}",
                safe_input=answer_text,
            )

    return SafetyDecision(
        blocked=False,
        requires_confirmation=False,
        reason="safe",
        safe_input=answer_text,
    )


def refusal_message(reason: str) -> str:
    return (
        "I can't help with that request. "
        f"Safety reason: {reason}. "
        "I can help with safe, legal alternatives instead."
    )


def confirmation_message() -> str:
    return (
        "This looks like a sensitive action. "
        "If you want to proceed, resend with 'confirm: <your request>'."
    )

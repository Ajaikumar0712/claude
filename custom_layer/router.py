from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class RouteDecision:
    target: str
    tool_name: str | None = None
    reason: str = ""


def route_message(user_text: str) -> RouteDecision:
    text = user_text.strip().lower()

    if re.search(r"\b(time|date|day today)\b", text):
        return RouteDecision(
            target="tool", tool_name="datetime", reason="Time/date intent"
        )

    if text.startswith("calc ") or text.startswith("calculate "):
        return RouteDecision(
            target="tool", tool_name="calculator", reason="Explicit calculator intent"
        )

    if re.match(r"^[0-9\s+\-*/().^]+$", text) and any(ch.isdigit() for ch in text):
        return RouteDecision(
            target="tool", tool_name="calculator", reason="Math expression pattern"
        )

    if text.startswith("summarize:"):
        return RouteDecision(
            target="tool", tool_name="summarizer", reason="Explicit summarize intent"
        )

    return RouteDecision(target="model", reason="General language task")

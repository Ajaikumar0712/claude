from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class PlannedStep:
    index: int
    input_text: str
    tool_name: str


@dataclass(frozen=True)
class Plan:
    steps: list[PlannedStep]
    reason: str


def build_plan(user_text: str) -> Plan | None:
    """Build a lightweight tool plan from a user request.

    The planner is intentionally deterministic and only emits tool steps.
    If no tool-eligible subtask is found, returns None.
    """
    raw = user_text.strip()
    lower = raw.lower()

    explicit_plan = lower.startswith("plan:")
    payload = raw.split(":", 1)[1].strip() if explicit_plan and ":" in raw else raw

    # Split common multi-step conjunction patterns.
    parts = re.split(r"\s+(?:and then|then|and)\s+|\s*;\s*", payload)
    parts = [p.strip() for p in parts if p.strip()]

    if not parts:
        return None

    steps: list[PlannedStep] = []
    for idx, part in enumerate(parts, start=1):
        p = part.lower()

        if re.search(r"\b(time|date|day today)\b", p):
            steps.append(PlannedStep(index=idx, input_text=part, tool_name="datetime"))
            continue

        if p.startswith("calc ") or p.startswith("calculate "):
            steps.append(
                PlannedStep(index=idx, input_text=part, tool_name="calculator")
            )
            continue

        if re.match(r"^[0-9\s+\-*/().^]+$", p) and any(ch.isdigit() for ch in p):
            steps.append(
                PlannedStep(index=idx, input_text=part, tool_name="calculator")
            )
            continue

        if p.startswith("summarize:"):
            steps.append(
                PlannedStep(index=idx, input_text=part, tool_name="summarizer")
            )
            continue

    if not steps:
        return None

    # Run planner path when explicitly requested, or when there are multiple
    # subtasks across distinct tool types.
    distinct_tools = {step.tool_name for step in steps}
    if explicit_plan or (len(steps) > 1 and len(distinct_tools) > 1):
        return Plan(steps=steps, reason="Multi-step tool request")

    return None

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import ast
import operator as op
import re


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str


def get_datetime(_: str) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    local = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"Local time: {local}; UTC time: {now_utc}"


_ALLOWED_OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return _ALLOWED_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


def calculator(expression: str) -> str:
    cleaned = expression.strip()
    cleaned = re.sub(r"^(calculate|calc)\s+", "", cleaned, flags=re.IGNORECASE)
    parsed = ast.parse(cleaned, mode="eval")
    value = _safe_eval(parsed.body)
    if value.is_integer():
        return str(int(value))
    return str(round(value, 8))


def summarize_text(text: str) -> str:
    body = re.sub(r"^summarize\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    if not body:
        return "No text provided to summarize."
    # Simple baseline summary: first 2 sentences or first 240 chars.
    sentences = re.split(r"(?<=[.!?])\s+", body)
    if len(sentences) >= 2:
        return " ".join(sentences[:2]).strip()
    return body[:240].strip()


TOOL_REGISTRY = {
    "datetime": get_datetime,
    "calculator": calculator,
    "summarizer": summarize_text,
}


TOOL_SPECS = [
    ToolSpec("datetime", "Returns local and UTC date/time."),
    ToolSpec("calculator", "Evaluates a basic arithmetic expression."),
    ToolSpec("summarizer", "Summarizes a short text passage."),
]

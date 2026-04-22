from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import re


@dataclass
class MemoryEntry:
    text: str
    kind: str


class MemoryStore:
    def __init__(self, store_path: Path) -> None:
        self.store_path = store_path
        self._entries: list[MemoryEntry] = []
        self._load()

    def _load(self) -> None:
        if not self.store_path.exists():
            self._entries = []
            return

        raw = self.store_path.read_text(encoding="utf-8").strip()
        if not raw:
            self._entries = []
            return

        parsed = json.loads(raw)
        self._entries = [
            MemoryEntry(text=item["text"], kind=item.get("kind", "fact"))
            for item in parsed
            if isinstance(item, dict) and "text" in item
        ]

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(entry) for entry in self._entries]
        self.store_path.write_text(
            json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8"
        )

    def add(self, text: str, kind: str) -> None:
        normalized = text.strip()
        if not normalized:
            return

        # De-duplicate exact text entries.
        if any(entry.text.lower() == normalized.lower() for entry in self._entries):
            return

        self._entries.append(MemoryEntry(text=normalized, kind=kind))
        self._save()

    def all_entries(self) -> list[MemoryEntry]:
        return list(self._entries)

    def search(self, query: str, limit: int = 3) -> list[tuple[MemoryEntry, float]]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        scored: list[tuple[MemoryEntry, float]] = []
        for entry in self._entries:
            e_tokens = _tokenize(entry.text)
            if not e_tokens:
                continue

            overlap = len(q_tokens.intersection(e_tokens))
            if overlap == 0:
                continue

            # Overlap ratio favors entries with stronger token relevance.
            score = overlap / max(len(q_tokens), 1)
            scored.append((entry, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]


def infer_memory_kind(text: str) -> str:
    lowered = text.lower()
    if any(token in lowered for token in ["prefer", "favorite", "i like", "i dislike"]):
        return "preference"
    return "fact"


def _tokenize(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if token}

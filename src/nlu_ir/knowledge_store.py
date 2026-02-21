"""Local knowledge store for accumulating parsed results and experience."""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class KnowledgeEntry:
    """One stored sample in the JSONL knowledge base."""

    text: str
    language: str
    result: dict[str, Any]
    text_hash: str = ""
    confidence: float = 0.0

    def __post_init__(self) -> None:
        if not self.text_hash:
            self.text_hash = _text_hash(self.text)
        if not self.confidence and isinstance(self.result, dict):
            meta = self.result.get("metadata", {})
            self.confidence = float(meta.get("confidence", 0.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "text_hash": self.text_hash,
            "confidence": self.confidence,
            "result": self.result,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeEntry":
        return cls(
            text=data["text"],
            language=data.get("language", "unknown"),
            result=data.get("result", {}),
            text_hash=data.get("text_hash", ""),
            confidence=data.get("confidence", 0.0),
        )


def _text_hash(text: str) -> str:
    """Create stable short hash key for exact text lookup."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def _simple_ngram_overlap(a: str, b: str, n: int = 2) -> float:
    """Character n-gram Jaccard similarity — lightweight, no deps."""
    def ngrams(s: str) -> set[str]:
        s = s.strip().lower()
        return {s[i : i + n] for i in range(max(len(s) - n + 1, 1))}
    sa, sb = ngrams(a), ngrams(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


class KnowledgeStore:
    """Append-only JSONL knowledge base with hash-exact and fuzzy lookup."""

    def __init__(self, path: str | Path = "data/knowledge.jsonl"):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._index: dict[str, KnowledgeEntry] = {}  # hash -> entry
        self._entries: list[KnowledgeEntry] = []
        if self.path.exists():
            self._load()

    # ── persistence ─────────────────────────────────────────────────

    def _load(self) -> None:
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = KnowledgeEntry.from_dict(json.loads(line))
                self._index[entry.text_hash] = entry
                self._entries.append(entry)
            except Exception:
                continue

    def _append_line(self, entry: KnowledgeEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")

    # ── public API ──────────────────────────────────────────────────

    def add(self, text: str, language: str, result: dict[str, Any]) -> KnowledgeEntry:
        """Add or replace an entry when confidence is improved."""
        entry = KnowledgeEntry(text=text, language=language, result=result)
        with self._lock:
            existing = self._index.get(entry.text_hash)
            if existing and existing.confidence >= entry.confidence:
                return existing
            self._index[entry.text_hash] = entry
            self._entries.append(entry)
            self._append_line(entry)
        return entry

    def lookup_exact(self, text: str) -> KnowledgeEntry | None:
        """Find exact-match knowledge entry by hashed text key."""
        return self._index.get(_text_hash(text))

    def lookup_similar(
        self, text: str, top_k: int = 3, threshold: float = 0.4
    ) -> list[KnowledgeEntry]:
        """Return top-k fuzzy matches using char n-gram Jaccard similarity."""
        scored: list[tuple[float, KnowledgeEntry]] = []
        for entry in self._entries:
            sim = _simple_ngram_overlap(text, entry.text)
            if sim >= threshold:
                scored.append((sim, entry))
        scored.sort(key=lambda x: -x[0])
        return [e for _, e in scored[:top_k]]

    @property
    def size(self) -> int:
        return len(self._entries)

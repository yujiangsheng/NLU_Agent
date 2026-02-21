"""Retrieval layer: local knowledge → web search → RAG API fallback."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .knowledge_store import KnowledgeEntry, KnowledgeStore


@dataclass
class RetrievalConfig:
    """Configuration for multi-tier retrieval fallback."""

    # knowledge store
    knowledge_path: str = "data/knowledge.jsonl"
    similarity_threshold: float = 0.4
    top_k: int = 3

    # web search (SerpAPI / Bing / custom)
    search_enabled: bool = True
    search_api_url: str = ""
    search_api_key: str = ""
    search_engine: str = "serpapi"  # serpapi | bing | custom

    # RAG API
    rag_enabled: bool = True
    rag_api_url: str = ""
    rag_api_key: str = ""
    rag_collection: str = "nlu_knowledge"

    @classmethod
    def from_env(cls) -> "RetrievalConfig":
        """Load retrieval options from environment variables."""
        return cls(
            knowledge_path=os.getenv("NLU_KNOWLEDGE_PATH", "data/knowledge.jsonl"),
            search_enabled=os.getenv("NLU_SEARCH_ENABLED", "true").lower() == "true",
            search_api_url=os.getenv("NLU_SEARCH_API_URL", ""),
            search_api_key=os.getenv("NLU_SEARCH_API_KEY", ""),
            search_engine=os.getenv("NLU_SEARCH_ENGINE", "serpapi"),
            rag_enabled=os.getenv("NLU_RAG_ENABLED", "true").lower() == "true",
            rag_api_url=os.getenv("NLU_RAG_API_URL", ""),
            rag_api_key=os.getenv("NLU_RAG_API_KEY", ""),
            rag_collection=os.getenv("NLU_RAG_COLLECTION", "nlu_knowledge"),
        )


@dataclass
class RetrievalResult:
    """Unified retrieval output."""
    source: str  # "knowledge" | "search" | "rag" | "none"
    snippets: list[str]
    cached_entry: KnowledgeEntry | None = None


def _http_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 30) -> dict[str, Any]:
    """POST JSON and parse JSON response."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get(url: str, headers: dict[str, str], timeout: int = 30) -> dict[str, Any]:
    """GET JSON endpoint and parse response."""
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class RetrievalManager:
    """Three-tier retrieval: local knowledge → web search → RAG."""

    def __init__(self, config: RetrievalConfig | None = None):
        self.config = config or RetrievalConfig.from_env()
        self.knowledge = KnowledgeStore(self.config.knowledge_path)

    # ── tier 1: local knowledge ─────────────────────────────────────

    def _query_knowledge(self, text: str) -> RetrievalResult | None:
        exact = self.knowledge.lookup_exact(text)
        if exact:
            return RetrievalResult(
                source="knowledge",
                snippets=[json.dumps(exact.result, ensure_ascii=False)],
                cached_entry=exact,
            )
        similar = self.knowledge.lookup_similar(
            text, top_k=self.config.top_k, threshold=self.config.similarity_threshold,
        )
        if similar:
            snippets = [
                f"[similar sentence] {e.text}\n{json.dumps(e.result, ensure_ascii=False)}"
                for e in similar
            ]
            return RetrievalResult(source="knowledge", snippets=snippets)
        return None

    # ── tier 2: web search ──────────────────────────────────────────

    def _query_search(self, text: str) -> RetrievalResult | None:
        """Query configured web search provider for support snippets."""
        if not self.config.search_enabled or not self.config.search_api_url:
            return None
        try:
            snippets = self._call_search(text)
            if snippets:
                return RetrievalResult(source="search", snippets=snippets)
        except Exception:
            pass
        return None

    def _call_search(self, query: str) -> list[str]:
        engine = self.config.search_engine.lower()
        if engine == "serpapi":
            return self._search_serpapi(query)
        if engine == "bing":
            return self._search_bing(query)
        return self._search_custom(query)

    def _search_serpapi(self, query: str) -> list[str]:
        url = self.config.search_api_url.rstrip("/")
        params = urllib.request.quote(query, safe="")
        full_url = f"{url}?q={params}&api_key={self.config.search_api_key}&num=5"
        data = _http_get(full_url, {})
        results = data.get("organic_results", [])
        return [f"{r.get('title', '')}: {r.get('snippet', '')}" for r in results[:5]]

    def _search_bing(self, query: str) -> list[str]:
        url = self.config.search_api_url.rstrip("/")
        params = urllib.request.quote(query, safe="")
        full_url = f"{url}?q={params}&count=5"
        headers = {"Ocp-Apim-Subscription-Key": self.config.search_api_key}
        data = _http_get(full_url, headers)
        pages = data.get("webPages", {}).get("value", [])
        return [f"{p.get('name', '')}: {p.get('snippet', '')}" for p in pages[:5]]

    def _search_custom(self, query: str) -> list[str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.config.search_api_key:
            headers["Authorization"] = f"Bearer {self.config.search_api_key}"
        data = _http_json(self.config.search_api_url, {"query": query}, headers)
        return [str(s) for s in data.get("results", data.get("snippets", []))[:5]]

    # ── tier 3: RAG API ─────────────────────────────────────────────

    def _query_rag(self, text: str) -> RetrievalResult | None:
        """Query external RAG endpoint for top-k context snippets."""
        if not self.config.rag_enabled or not self.config.rag_api_url:
            return None
        try:
            headers: dict[str, str] = {"Content-Type": "application/json"}
            if self.config.rag_api_key:
                headers["Authorization"] = f"Bearer {self.config.rag_api_key}"
            payload = {
                "query": text,
                "collection": self.config.rag_collection,
                "top_k": self.config.top_k,
            }
            data = _http_json(self.config.rag_api_url, payload, headers)
            docs = data.get("documents", data.get("results", []))
            snippets = [
                str(d.get("content", d.get("text", d))) for d in docs[:self.config.top_k]
            ]
            if snippets:
                return RetrievalResult(source="rag", snippets=snippets)
        except Exception:
            pass
        return None

    # ── unified entry ───────────────────────────────────────────────

    def retrieve(self, text: str) -> RetrievalResult:
        """Cascade: knowledge → search → RAG → none."""
        for fn in (self._query_knowledge, self._query_search, self._query_rag):
            result = fn(text)
            if result:
                return result
        return RetrievalResult(source="none", snippets=[])

    def store_result(self, text: str, language: str, result: dict[str, Any]) -> None:
        """Store parse result in local knowledge layer."""
        self.knowledge.add(text, language, result)

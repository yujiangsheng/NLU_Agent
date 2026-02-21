"""Semantic parsing agent with cache, retrieval-augmentation and repair fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from .llm_client import LLMConfig, OpenAICompatibleClient
from .normalizer import normalize_document, validate_with_schema
from .prompts import (
    SYSTEM_PROMPT,
    build_augmented_prompt,
    build_repair_prompt,
    build_user_prompt,
    extract_json_object,
)
from .retrieval import RetrievalConfig, RetrievalManager, RetrievalResult

log = logging.getLogger(__name__)


@dataclass
class SemanticAgentConfig:
    """Configuration for `SemanticParsingAgent`."""

    schema_path: str = "schema/utterance.schema.json"
    omit_empty_slots: bool = True
    enable_validation: bool = True
    enable_repair: bool = True
    # knowledge & retrieval
    enable_knowledge: bool = True
    enable_retrieval_fallback: bool = True
    min_confidence_for_store: float = 0.3
    retrieval_config: RetrievalConfig = field(default_factory=RetrievalConfig)


class SemanticParsingAgent:
    """Convert input sentence into normalized semantic IR JSON.

    Pipeline: exact cache -> plain extraction -> retrieval-augmented extraction ->
    repair pass.
    """

    def __init__(
        self,
        llm_client: OpenAICompatibleClient | None = None,
        llm_config: LLMConfig | None = None,
        agent_config: SemanticAgentConfig | None = None,
    ):
        self.llm_client = llm_client or OpenAICompatibleClient(llm_config)
        self.config = agent_config or SemanticAgentConfig()
        self.retrieval = RetrievalManager(self.config.retrieval_config) if self.config.enable_knowledge else None

    # ── internal helpers ────────────────────────────────────────────

    def _validate(self, payload: dict[str, Any]) -> None:
        """Validate output against schema if enabled."""
        if not self.config.enable_validation:
            return
        validate_with_schema(payload, self.config.schema_path)

    def _call_extract(
        self, text: str, language_hint: str = "auto", context_snippets: list[str] | None = None,
    ) -> dict[str, Any]:
        """Call LLM to extract JSON IR, optionally with retrieval context."""
        if context_snippets:
            user_content = build_augmented_prompt(text, context_snippets, language_hint=language_hint)
        else:
            user_content = build_user_prompt(text, language_hint=language_hint)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        response = self.llm_client.chat(messages)
        return extract_json_object(response)

    def _call_repair(self, payload: dict[str, Any], error_message: str) -> dict[str, Any]:
        """Call LLM repair pass using validation error feedback."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_repair_prompt(payload, error_message)},
        ]
        response = self.llm_client.chat(messages)
        return extract_json_object(response)

    def _normalize_and_validate(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Normalize raw extraction and validate schema constraints."""
        normalized = normalize_document(raw, omit_empty_slots=self.config.omit_empty_slots)
        self._validate(normalized)
        return normalized

    def _store_if_ok(self, text: str, language: str, result: dict[str, Any]) -> None:
        """Persist confident parse results into knowledge store."""
        if not self.retrieval:
            return
        conf = float((result.get("metadata") or {}).get("confidence", 0.0))
        if conf >= self.config.min_confidence_for_store:
            self.retrieval.store_result(text, language, result)
            log.debug("Stored result (confidence=%.2f, kb_size=%d)", conf, self.retrieval.knowledge.size)

    # ── main entry ──────────────────────────────────────────────────

    def parse(self, text: str, language_hint: str = "auto") -> dict[str, Any]:
        """Parse one sentence into semantic IR.

        Raises:
            RuntimeError: if all parse attempts fail.
        """
        # Step 1: check knowledge cache
        if self.retrieval and self.config.enable_knowledge:
            cached = self.retrieval.knowledge.lookup_exact(text)
            if cached:
                log.info("Knowledge cache hit (hash=%s)", cached.text_hash)
                return cached.result

        # Step 2: LLM extraction (plain)
        try:
            extracted = self._call_extract(text=text, language_hint=language_hint)
            result = self._normalize_and_validate(extracted)
            self._store_if_ok(text, language_hint, result)
            return result
        except Exception as first_err:
            log.debug("First LLM pass failed: %s", first_err)

        # Step 3: retrieval-augmented retry
        retrieval_result: RetrievalResult | None = None
        if self.retrieval and self.config.enable_retrieval_fallback:
            retrieval_result = self.retrieval.retrieve(text)
            if retrieval_result.source != "none":
                log.info("Retrieval augmented from source=%s (%d snippets)", retrieval_result.source, len(retrieval_result.snippets))
                try:
                    extracted = self._call_extract(text=text, language_hint=language_hint, context_snippets=retrieval_result.snippets)
                    result = self._normalize_and_validate(extracted)
                    self._store_if_ok(text, language_hint, result)
                    return result
                except Exception as aug_err:
                    log.debug("Augmented LLM pass failed: %s", aug_err)

        # Step 4: repair pass on last attempt
        if self.config.enable_repair:
            try:
                snippets = retrieval_result.snippets if retrieval_result and retrieval_result.source != "none" else None
                extracted = self._call_extract(text=text, language_hint=language_hint, context_snippets=snippets)
                normalized = normalize_document(extracted, omit_empty_slots=self.config.omit_empty_slots)
                self._validate(normalized)
                self._store_if_ok(text, language_hint, normalized)
                return normalized
            except Exception as exc:
                repaired = self._call_repair(
                    normalize_document(extracted, omit_empty_slots=self.config.omit_empty_slots),
                    str(exc),
                )
                result = self._normalize_and_validate(repaired)
                self._store_if_ok(text, language_hint, result)
                return result

        raise RuntimeError(f"All parsing attempts failed for: {text[:80]}")

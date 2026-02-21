"""Natural language generation from semantic IR — the reverse of parsing.

Given a structured JSON semantic IR (utterance), generate a fluent natural
language sentence in the target language (zh / en / auto).

Supports:
  - Single IR → sentence
  - Batch IR file → sentences
  - Round-trip verification (parse → generate → compare)
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from .llm_client import LLMConfig, OpenAICompatibleClient

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Prompts
# ═══════════════════════════════════════════════════════════════════

GENERATE_SYSTEM_PROMPT = """
You are an expert natural language generation system.
Given a JSON semantic IR (intermediate representation) that describes
the meaning of an utterance using predicate-argument structure,
generate a fluent, natural sentence in the requested target language.

Rules:
1) Faithfully express ALL semantic content from the IR — predicates,
   arguments, modifiers, modality, polarity, speech act.
2) Respect speech_act: "assert" → declarative, "question" → interrogative,
   "request"/"command" → imperative, "exclaim" → exclamatory.
3) Respect polarity: "neg" → use negation words.
4) Respect modality: "possible" → possibility markers (可能/might),
   "necessary" → necessity markers (必须/must), etc.
5) If multiple propositions have links, combine them with appropriate
   connectives (and/但是/如果…就…/because…).
6) Output ONLY the generated sentence, no quotes, no explanation.
""".strip()


def _build_batch_generate_prompt(
    ir_json: dict[str, Any],
    target_language: str = "zh",
    style: str = "default",
) -> str:
    lang_name = {"zh": "Chinese (中文)", "en": "English"}.get(
        target_language, target_language,
    )
    style_hint = ""
    if style == "formal":
        style_hint = "\nStyle: formal/written register."
    elif style == "colloquial":
        style_hint = "\nStyle: colloquial/spoken register."
    elif style == "literary":
        style_hint = "\nStyle: literary/elegant register."

    return (
        f"Target language: {lang_name}{style_hint}\n\n"
        f"Semantic IR:\n{json.dumps(ir_json, ensure_ascii=False, indent=2)}\n\n"
        "Generate a single fluent sentence. Output the sentence only."
    )


ROUNDTRIP_SYSTEM_PROMPT = """
You are a semantic equivalence judge.
Given an original sentence and a regenerated sentence (both derived from
the same semantic IR), determine whether they express the same meaning.

Output a JSON object:
{
  "equivalent": true/false,
  "similarity": 0.0-1.0,
  "differences": ["list of semantic differences, if any"],
  "verdict": "one-sentence explanation"
}
Return JSON only.
""".strip()


def _build_roundtrip_prompt(
    original: str,
    generated: str,
    language: str = "auto",
) -> str:
    return (
        f"Original sentence:\n{original}\n\n"
        f"Regenerated sentence:\n{generated}\n\n"
        f"Language: {language}\n\n"
        "Judge semantic equivalence. Return JSON."
    )


# ═══════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════

@dataclass
class GeneratorConfig:
    default_language: str = "zh"
    style: str = "default"       # default | formal | colloquial | literary
    enable_roundtrip: bool = False


# ═══════════════════════════════════════════════════════════════════
# Generation result
# ═══════════════════════════════════════════════════════════════════

@dataclass
class GenerationResult:
    ir: dict[str, Any]
    target_language: str
    generated_text: str
    style: str = "default"
    roundtrip: dict[str, Any] | None = None  # roundtrip verification result

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "target_language": self.target_language,
            "generated_text": self.generated_text,
            "style": self.style,
        }
        if self.roundtrip is not None:
            d["roundtrip"] = self.roundtrip
        return d


# ═══════════════════════════════════════════════════════════════════
# Generator Agent
# ═══════════════════════════════════════════════════════════════════

class GeneratorAgent:
    """Generates natural language from semantic IR via LLM.

    Usage::

        gen = GeneratorAgent(llm_config=LLMConfig())
        result = gen.generate(ir_json, target_language="zh")
        print(result.generated_text)

        # with round-trip verification
        gen = GeneratorAgent(config=GeneratorConfig(enable_roundtrip=True))
        result = gen.generate(ir_json, original_text="如果下雨，我就不去。")
    """

    def __init__(
        self,
        llm_client: OpenAICompatibleClient | None = None,
        llm_config: LLMConfig | None = None,
        config: GeneratorConfig | None = None,
    ):
        self.llm_client = llm_client or OpenAICompatibleClient(llm_config)
        self.config = config or GeneratorConfig()

    # ── core generation ─────────────────────────────────────────────

    def generate(
        self,
        ir_json: dict[str, Any],
        target_language: str | None = None,
        style: str | None = None,
        original_text: str | None = None,
    ) -> GenerationResult:
        """Generate natural language from a semantic IR.

        Args:
            ir_json: The structured semantic IR (utterance JSON).
            target_language: Target language ("zh", "en", or auto-detect
                from ir_json metadata).
            style: Generation style override.
            original_text: If provided and roundtrip is enabled, verify
                semantic equivalence between original and generated.

        Returns:
            GenerationResult with the generated sentence.
        """
        lang = target_language or self._detect_language(ir_json)
        gen_style = style or self.config.style

        user_content = _build_batch_generate_prompt(ir_json, lang, gen_style)
        messages = [
            {"role": "system", "content": GENERATE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        response = self.llm_client.chat(messages)
        generated = self._clean_response(response)

        result = GenerationResult(
            ir=ir_json,
            target_language=lang,
            generated_text=generated,
            style=gen_style,
        )

        # Round-trip verification
        if self.config.enable_roundtrip and original_text:
            result.roundtrip = self._verify_roundtrip(
                original_text, generated, lang,
            )

        log.info(
            "Generated [%s/%s]: %s",
            lang, gen_style, generated[:60],
        )
        return result

    def generate_bilingual(
        self,
        ir_json: dict[str, Any],
        style: str | None = None,
    ) -> dict[str, GenerationResult]:
        """Generate both Chinese and English from the same IR."""
        results: dict[str, GenerationResult] = {}
        for lang in ("zh", "en"):
            results[lang] = self.generate(ir_json, target_language=lang, style=style)
        return results

    # ── round-trip verification ─────────────────────────────────────

    def _verify_roundtrip(
        self,
        original: str,
        generated: str,
        language: str,
    ) -> dict[str, Any]:
        """Ask LLM to judge semantic equivalence between original and generated."""
        user_content = _build_roundtrip_prompt(original, generated, language)
        messages = [
            {"role": "system", "content": ROUNDTRIP_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        try:
            response = self.llm_client.chat(messages)
            # Try to parse as JSON
            from .prompts import extract_json_object
            return extract_json_object(response)
        except Exception as exc:
            log.warning("Roundtrip verification failed: %s", exc)
            return {
                "equivalent": None,
                "similarity": 0.0,
                "differences": [f"Verification failed: {exc}"],
                "verdict": "Unable to verify",
            }

    # ── helpers ─────────────────────────────────────────────────────

    def _detect_language(self, ir_json: dict[str, Any]) -> str:
        """Detect target language from IR metadata, fallback to config."""
        meta = ir_json.get("metadata", {})
        lang = meta.get("language", "")
        if lang and lang != "unknown":
            return lang
        return self.config.default_language

    @staticmethod
    def _clean_response(response: str) -> str:
        """Clean LLM response to extract just the sentence."""
        text = response.strip()
        # Remove surrounding quotes if present
        if (text.startswith('"') and text.endswith('"')) or \
           (text.startswith("'") and text.endswith("'")):
            text = text[1:-1].strip()
        # Remove common prefixes the LLM might add
        for prefix in ("生成结果：", "生成句子：", "Generated sentence:", "Output:"):
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        return text

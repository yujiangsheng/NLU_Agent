"""Round-trip evaluation: original → IR → generated → diff analysis.

Full pipeline:
  1. Parse original sentence → semantic IR (via Parser Agent)
  2. Generate sentence from IR → regenerated text (via Generator Agent)
  3. Deep comparison between original and regenerated:
     a) LLM-based semantic equivalence judgement
     b) Surface-level text diff (character / token overlap)
     c) IR structural diagnosis (what was lost or distorted)
  4. Aggregate statistics across a batch of sentences

This module is the core quality assurance mechanism: if parsing and
generation are both correct, the regenerated sentence should be
semantically equivalent to the original.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .agent import SemanticAgentConfig, SemanticParsingAgent
from .generator import GeneratorAgent, GeneratorConfig
from .llm_client import LLMConfig, OpenAICompatibleClient
from .prompts import extract_json_object

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Prompts for deep analysis
# ═══════════════════════════════════════════════════════════════════

DEEP_ANALYSIS_SYSTEM_PROMPT = """
You are an expert linguist and semantic analysis system.
Given an original sentence, its semantic IR (JSON), and a regenerated sentence
produced from that IR, perform a thorough diagnostic analysis.

Your task:
1. Identify EXACTLY what semantic content was preserved, lost, distorted,
   or spuriously added during the parse→generate round trip.
2. For each difference, determine whether the problem lies in:
   - PARSE stage: the IR failed to capture something from the original
   - GENERATE stage: the generator failed to express something in the IR
   - BOTH: cascading errors
3. Classify each difference by type:
   - predicate_loss: a predicate/action was lost
   - predicate_distortion: a predicate was changed in meaning
   - argument_loss: an argument (agent, patient, etc.) was lost
   - argument_distortion: an argument changed role or meaning
   - modifier_loss: a modifier (time, place, manner, etc.) was lost
   - modifier_distortion: a modifier was changed
   - modality_error: modality (possible/necessary) incorrectly handled
   - polarity_error: negation lost or falsely added
   - speech_act_error: sentence type (declarative/question/imperative) changed
   - connective_error: logical relation between clauses changed
   - entity_error: entity reference lost or changed
   - style_shift: meaning preserved but register/style notably different
   - spurious_addition: content added that was not in the original

Output a JSON object:
{
  "equivalent": true/false,
  "similarity": 0.0-1.0,
  "preserved": ["list of semantic elements correctly preserved"],
  "differences": [
    {
      "type": "<difference type from list above>",
      "stage": "parse|generate|both",
      "original_element": "<what was in the original>",
      "ir_element": "<what appeared in the IR (or 'missing')>",
      "generated_element": "<what appeared in the generated (or 'missing')>",
      "severity": "critical|major|minor",
      "explanation": "<brief explanation>"
    }
  ],
  "parse_diagnosis": "<1-2 sentence assessment of IR quality>",
  "generate_diagnosis": "<1-2 sentence assessment of generation quality>",
  "overall_verdict": "<1-2 sentence overall assessment>"
}
Return JSON only.
""".strip()


def _build_deep_analysis_prompt(
    original: str,
    ir_json: dict[str, Any],
    generated: str,
    language: str = "auto",
) -> str:
    return (
        f"Original sentence:\n{original}\n\n"
        f"Language: {language}\n\n"
        f"Semantic IR:\n{json.dumps(ir_json, ensure_ascii=False, indent=2)}\n\n"
        f"Regenerated sentence:\n{generated}\n\n"
        "Perform a thorough diagnostic analysis of the round-trip. "
        "Identify what was preserved, what was lost or distorted, "
        "and whether the problem is in parsing, generation, or both. "
        "Return the analysis JSON."
    )


# ═══════════════════════════════════════════════════════════════════
# Data structures
# ═══════════════════════════════════════════════════════════════════

@dataclass
class SurfaceDiff:
    """Surface-level text comparison metrics."""
    char_overlap: float = 0.0       # character-level Jaccard
    token_overlap: float = 0.0      # token-level Jaccard
    length_ratio: float = 0.0       # len(generated) / len(original)
    edit_distance: int = 0          # Levenshtein distance (character)
    common_chars: int = 0
    original_only_chars: int = 0
    generated_only_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "char_overlap": round(self.char_overlap, 4),
            "token_overlap": round(self.token_overlap, 4),
            "length_ratio": round(self.length_ratio, 4),
            "edit_distance": self.edit_distance,
            "common_chars": self.common_chars,
            "original_only_chars": self.original_only_chars,
            "generated_only_chars": self.generated_only_chars,
        }


@dataclass
class RoundTripResult:
    """Complete result of a round-trip evaluation for one sentence."""
    index: int = 0
    original: str = ""
    language: str = "auto"
    ir: dict[str, Any] = field(default_factory=dict)
    generated: str = ""
    parse_ok: bool = True
    generate_ok: bool = True
    parse_error: str | None = None
    generate_error: str | None = None
    surface_diff: SurfaceDiff = field(default_factory=SurfaceDiff)
    llm_analysis: dict[str, Any] = field(default_factory=dict)
    elapsed_parse: float = 0.0
    elapsed_generate: float = 0.0
    elapsed_analysis: float = 0.0

    @property
    def success(self) -> bool:
        return self.parse_ok and self.generate_ok

    @property
    def equivalent(self) -> bool | None:
        return self.llm_analysis.get("equivalent")

    @property
    def similarity(self) -> float:
        return float(self.llm_analysis.get("similarity", 0.0))

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "index": self.index,
            "original": self.original,
            "language": self.language,
            "parse_ok": self.parse_ok,
            "generate_ok": self.generate_ok,
            "success": self.success,
        }
        if self.ir:
            d["ir"] = self.ir
        d["generated"] = self.generated
        d["surface_diff"] = self.surface_diff.to_dict()
        if self.llm_analysis:
            d["llm_analysis"] = self.llm_analysis
        if self.parse_error:
            d["parse_error"] = self.parse_error
        if self.generate_error:
            d["generate_error"] = self.generate_error
        d["timing"] = {
            "parse_s": round(self.elapsed_parse, 3),
            "generate_s": round(self.elapsed_generate, 3),
            "analysis_s": round(self.elapsed_analysis, 3),
            "total_s": round(self.elapsed_parse + self.elapsed_generate + self.elapsed_analysis, 3),
        }
        return d


@dataclass
class BatchRoundTripReport:
    """Aggregated statistics for a batch of round-trip evaluations."""
    total: int = 0
    parse_ok: int = 0
    generate_ok: int = 0
    full_success: int = 0
    equivalent_count: int = 0
    avg_similarity: float = 0.0
    avg_char_overlap: float = 0.0
    avg_token_overlap: float = 0.0
    avg_parse_time: float = 0.0
    avg_generate_time: float = 0.0
    avg_analysis_time: float = 0.0
    # Error type distribution
    error_types: dict[str, int] = field(default_factory=dict)
    stage_attribution: dict[str, int] = field(default_factory=lambda: {
        "parse": 0, "generate": 0, "both": 0,
    })
    severity_distribution: dict[str, int] = field(default_factory=lambda: {
        "critical": 0, "major": 0, "minor": 0,
    })
    # Items with issues
    failed_items: list[dict[str, Any]] = field(default_factory=list)
    low_similarity_items: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": {
                "total": self.total,
                "parse_ok": self.parse_ok,
                "generate_ok": self.generate_ok,
                "full_success": self.full_success,
                "equivalent_count": self.equivalent_count,
                "parse_success_rate": round(self.parse_ok / max(self.total, 1), 4),
                "generate_success_rate": round(self.generate_ok / max(self.total, 1), 4),
                "equivalence_rate": round(self.equivalent_count / max(self.full_success, 1), 4),
                "avg_similarity": round(self.avg_similarity, 4),
                "avg_char_overlap": round(self.avg_char_overlap, 4),
                "avg_token_overlap": round(self.avg_token_overlap, 4),
            },
            "timing": {
                "avg_parse_s": round(self.avg_parse_time, 3),
                "avg_generate_s": round(self.avg_generate_time, 3),
                "avg_analysis_s": round(self.avg_analysis_time, 3),
            },
            "error_analysis": {
                "error_types": self.error_types,
                "stage_attribution": self.stage_attribution,
                "severity_distribution": self.severity_distribution,
            },
            "failed_items": self.failed_items,
            "low_similarity_items": self.low_similarity_items[:20],  # top 20
        }


# ═══════════════════════════════════════════════════════════════════
# Surface diff computation
# ═══════════════════════════════════════════════════════════════════

def _tokenize_zh(text: str) -> list[str]:
    """Simple Chinese tokenizer: each CJK char is a token, consecutive
    non-CJK chars form a token."""
    tokens: list[str] = []
    buf: list[str] = []
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        elif ch.strip():
            buf.append(ch)
        else:
            if buf:
                tokens.append("".join(buf))
                buf = []
    if buf:
        tokens.append("".join(buf))
    return tokens


def _levenshtein(s1: str, s2: str) -> int:
    """Compute Levenshtein edit distance."""
    if len(s1) < len(s2):
        return _levenshtein(s2, s1)
    if not s2:
        return len(s1)
    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            cost = 0 if c1 == c2 else 1
            curr_row.append(min(
                curr_row[j] + 1,
                prev_row[j + 1] + 1,
                prev_row[j] + cost,
            ))
        prev_row = curr_row
    return prev_row[-1]


def compute_surface_diff(original: str, generated: str) -> SurfaceDiff:
    """Compute surface-level text comparison metrics."""
    # Normalize whitespace
    orig = re.sub(r"\s+", "", original)
    gen = re.sub(r"\s+", "", generated)

    # Character-level Jaccard
    orig_chars = set(orig)
    gen_chars = set(gen)
    common = orig_chars & gen_chars
    union = orig_chars | gen_chars
    char_overlap = len(common) / max(len(union), 1)

    # Token-level Jaccard
    orig_tokens = set(_tokenize_zh(original))
    gen_tokens = set(_tokenize_zh(generated))
    token_common = orig_tokens & gen_tokens
    token_union = orig_tokens | gen_tokens
    token_overlap = len(token_common) / max(len(token_union), 1)

    # Length ratio
    length_ratio = len(gen) / max(len(orig), 1)

    # Edit distance
    edit_dist = _levenshtein(orig, gen)

    return SurfaceDiff(
        char_overlap=char_overlap,
        token_overlap=token_overlap,
        length_ratio=length_ratio,
        edit_distance=edit_dist,
        common_chars=len(common),
        original_only_chars=len(orig_chars - gen_chars),
        generated_only_chars=len(gen_chars - orig_chars),
    )


# ═══════════════════════════════════════════════════════════════════
# Round-trip evaluator
# ═══════════════════════════════════════════════════════════════════

@dataclass
class RoundTripConfig:
    """Configuration for round-trip evaluation."""
    default_language: str = "zh"
    style: str = "default"
    enable_deep_analysis: bool = True   # LLM-based deep diff
    low_similarity_threshold: float = 0.8  # below this → flagged
    continue_on_error: bool = True       # skip failed items in batch


class RoundTripEvaluator:
    """Orchestrates the full round-trip: parse → generate → analyze.

    Usage::

        evaluator = RoundTripEvaluator(llm_config=LLMConfig())
        result = evaluator.evaluate_sentence("猫在桌子上睡觉。", language="zh")
        print(result.equivalent, result.similarity)

        # Batch mode
        report = evaluator.evaluate_batch(sentences, output_path="results.jsonl")
        print(report.to_dict())
    """

    def __init__(
        self,
        parser: SemanticParsingAgent | None = None,
        generator: GeneratorAgent | None = None,
        llm_client: OpenAICompatibleClient | None = None,
        llm_config: LLMConfig | None = None,
        parser_config: SemanticAgentConfig | None = None,
        generator_config: GeneratorConfig | None = None,
        config: RoundTripConfig | None = None,
    ):
        self.config = config or RoundTripConfig()
        self._llm_config = llm_config or LLMConfig()
        self._llm_client = llm_client or OpenAICompatibleClient(self._llm_config)

        self.parser = parser or SemanticParsingAgent(
            llm_client=self._llm_client,
            agent_config=parser_config or SemanticAgentConfig(),
        )
        self.generator = generator or GeneratorAgent(
            llm_client=self._llm_client,
            config=generator_config or GeneratorConfig(
                default_language=self.config.default_language,
                style=self.config.style,
            ),
        )

    # ── single sentence evaluation ──────────────────────────────────

    def evaluate_sentence(
        self,
        text: str,
        language: str | None = None,
        index: int = 0,
    ) -> RoundTripResult:
        """Run the full round-trip for a single sentence."""
        lang = language or self.config.default_language
        result = RoundTripResult(index=index, original=text, language=lang)

        # Step 1: Parse
        t0 = time.time()
        try:
            ir = self.parser.parse(text=text, language_hint=lang)
            result.ir = ir
        except Exception as exc:
            result.parse_ok = False
            result.parse_error = str(exc)
            result.elapsed_parse = time.time() - t0
            log.warning("[%d] Parse failed: %s | text=%s", index, exc, text[:40])
            return result
        result.elapsed_parse = time.time() - t0

        # Step 2: Generate
        t1 = time.time()
        try:
            gen_result = self.generator.generate(
                ir, target_language=lang, style=self.config.style,
            )
            result.generated = gen_result.generated_text
        except Exception as exc:
            result.generate_ok = False
            result.generate_error = str(exc)
            result.elapsed_generate = time.time() - t1
            log.warning("[%d] Generate failed: %s | text=%s", index, exc, text[:40])
            return result
        result.elapsed_generate = time.time() - t1

        # Step 3: Surface diff
        result.surface_diff = compute_surface_diff(text, result.generated)

        # Step 4: Deep LLM analysis
        if self.config.enable_deep_analysis:
            t2 = time.time()
            result.llm_analysis = self._deep_analysis(text, ir, result.generated, lang)
            result.elapsed_analysis = time.time() - t2

        log.info(
            "[%d] RoundTrip: sim=%.2f equiv=%s | '%s' → '%s'",
            index, result.similarity, result.equivalent,
            text[:30], result.generated[:30],
        )
        return result

    # ── batch evaluation ────────────────────────────────────────────

    def evaluate_batch(
        self,
        sentences: list[dict[str, str]],
        output_path: str | None = None,
    ) -> BatchRoundTripReport:
        """Evaluate a batch of sentences and produce an aggregate report.

        Args:
            sentences: List of dicts with "text" and optional "language".
            output_path: If provided, write per-item JSONL results here.

        Returns:
            BatchRoundTripReport with aggregate statistics.
        """
        results: list[RoundTripResult] = []
        out_file = None
        if output_path:
            from pathlib import Path
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            out_file = open(output_path, "w", encoding="utf-8")

        try:
            for i, item in enumerate(sentences):
                text = item.get("text", "")
                lang = item.get("language", self.config.default_language)

                if not text.strip():
                    continue

                try:
                    r = self.evaluate_sentence(text, language=lang, index=i)
                    results.append(r)
                    if out_file:
                        out_file.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
                        out_file.flush()
                except Exception as exc:
                    if not self.config.continue_on_error:
                        raise
                    log.error("[%d] Unexpected error: %s", i, exc)
                    err_result = RoundTripResult(
                        index=i, original=text, language=lang,
                        parse_ok=False, parse_error=str(exc),
                    )
                    results.append(err_result)
                    if out_file:
                        out_file.write(json.dumps(err_result.to_dict(), ensure_ascii=False) + "\n")

                # Progress logging
                if (i + 1) % 10 == 0:
                    log.info("Progress: %d / %d", i + 1, len(sentences))
        finally:
            if out_file:
                out_file.close()

        return self._aggregate(results)

    # ── deep LLM analysis ──────────────────────────────────────────

    def _deep_analysis(
        self,
        original: str,
        ir: dict[str, Any],
        generated: str,
        language: str,
    ) -> dict[str, Any]:
        """Ask LLM to perform deep diagnostic analysis of the round-trip."""
        user_content = _build_deep_analysis_prompt(original, ir, generated, language)
        messages = [
            {"role": "system", "content": DEEP_ANALYSIS_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        try:
            response = self._llm_client.chat(messages)
            return extract_json_object(response)
        except Exception as exc:
            log.warning("Deep analysis failed: %s", exc)
            return {
                "equivalent": None,
                "similarity": 0.0,
                "preserved": [],
                "differences": [{"type": "analysis_error", "explanation": str(exc)}],
                "parse_diagnosis": "Analysis failed",
                "generate_diagnosis": "Analysis failed",
                "overall_verdict": f"Unable to analyze: {exc}",
            }

    # ── aggregation ─────────────────────────────────────────────────

    def _aggregate(self, results: list[RoundTripResult]) -> BatchRoundTripReport:
        """Aggregate per-item results into a batch report."""
        report = BatchRoundTripReport(total=len(results))

        sim_sum = char_sum = token_sum = 0.0
        parse_time_sum = gen_time_sum = analysis_time_sum = 0.0
        sim_count = 0

        for r in results:
            if r.parse_ok:
                report.parse_ok += 1
            if r.generate_ok:
                report.generate_ok += 1
            if r.success:
                report.full_success += 1

            parse_time_sum += r.elapsed_parse
            gen_time_sum += r.elapsed_generate
            analysis_time_sum += r.elapsed_analysis

            if r.success:
                char_sum += r.surface_diff.char_overlap
                token_sum += r.surface_diff.token_overlap

                if r.llm_analysis:
                    s = float(r.llm_analysis.get("similarity", 0))
                    sim_sum += s
                    sim_count += 1

                    if r.llm_analysis.get("equivalent") is True:
                        report.equivalent_count += 1

                    # Tally differences
                    for diff in r.llm_analysis.get("differences", []):
                        dtype = diff.get("type", "unknown")
                        report.error_types[dtype] = report.error_types.get(dtype, 0) + 1

                        stage = diff.get("stage", "both")
                        if stage in report.stage_attribution:
                            report.stage_attribution[stage] += 1

                        sev = diff.get("severity", "minor")
                        if sev in report.severity_distribution:
                            report.severity_distribution[sev] += 1

                    # Flag low similarity items
                    if s < self.config.low_similarity_threshold:
                        report.low_similarity_items.append({
                            "index": r.index,
                            "original": r.original,
                            "generated": r.generated,
                            "similarity": s,
                            "differences": r.llm_analysis.get("differences", []),
                        })
            else:
                report.failed_items.append({
                    "index": r.index,
                    "original": r.original,
                    "parse_ok": r.parse_ok,
                    "generate_ok": r.generate_ok,
                    "error": r.parse_error or r.generate_error,
                })

        n = max(report.total, 1)
        s = max(report.full_success, 1)
        report.avg_similarity = sim_sum / max(sim_count, 1)
        report.avg_char_overlap = char_sum / s
        report.avg_token_overlap = token_sum / s
        report.avg_parse_time = parse_time_sum / n
        report.avg_generate_time = gen_time_sum / n
        report.avg_analysis_time = analysis_time_sum / n

        return report

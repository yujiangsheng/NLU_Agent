"""Evaluation Agent — assesses semantic IR quality and produces structured feedback."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from .knowledge_store import KnowledgeStore
from .llm_client import LLMConfig, OpenAICompatibleClient
from .prompts import extract_json_object

log = logging.getLogger(__name__)

# ── evaluation prompts ──────────────────────────────────────────────

EVAL_SYSTEM_PROMPT = """
You are a strict quality evaluator for semantic IR (intermediate representation).
Your task: given an original natural language sentence and its JSON semantic IR,
evaluate the quality on multiple dimensions, find issues, and suggest concrete fixes.

Evaluation dimensions (score each 0.0–1.0):
1. structural_completeness — required fields present, propositions well-formed
2. semantic_accuracy — predicate-argument structure faithfully represents input meaning
3. role_correctness — argument roles (agent, patient, theme, …) properly assigned
4. modality_epistemics — speech_act, polarity, modality, epistemics correct
5. link_coherence — proposition links logically valid
6. entity_consistency — entities referenced, typed, no dangling refs
7. coverage — all semantic content of the input is captured
8. conciseness — no redundant or conflicting elements

Output a single JSON object with exactly this structure:
{
  "dimensions": {
    "structural_completeness": <float 0–1>,
    "semantic_accuracy": <float 0–1>,
    "role_correctness": <float 0–1>,
    "modality_epistemics": <float 0–1>,
    "link_coherence": <float 0–1>,
    "entity_consistency": <float 0–1>,
    "coverage": <float 0–1>,
    "conciseness": <float 0–1>
  },
  "overall_score": <float 0–1>,
  "issues": [
    {
      "dimension": "<which dimension>",
      "severity": "critical|major|minor",
      "description": "<what is wrong>",
      "path": "<JSON path to offending element, e.g. propositions[0].predicate.lemma>",
      "suggestion": "<how to fix it>"
    }
  ],
  "accept": <true if overall_score >= 0.7 and no critical issues, else false>,
  "summary": "<one-sentence verdict>"
}
Return JSON only. No markdown fences.
""".strip()


EVAL_DIMENSIONS = [
    "structural_completeness",
    "semantic_accuracy",
    "role_correctness",
    "modality_epistemics",
    "link_coherence",
    "entity_consistency",
    "coverage",
    "conciseness",
]


def _build_eval_prompt(
    text: str,
    ir_json: dict[str, Any],
    language_hint: str = "auto",
) -> str:
    return (
        f"Original sentence:\n{text}\n\n"
        f"Language: {language_hint}\n\n"
        f"Semantic IR to evaluate:\n{json.dumps(ir_json, ensure_ascii=False, indent=2)}\n\n"
        "Evaluate the quality of this semantic IR representation. "
        "Be strict and thorough. Return the evaluation JSON."
    )


def _build_comparative_eval_prompt(
    text: str,
    ir_old: dict[str, Any],
    ir_new: dict[str, Any],
    previous_issues: list[dict[str, Any]],
) -> str:
    return (
        f"Original sentence:\n{text}\n\n"
        f"Previous IR (had issues):\n{json.dumps(ir_old, ensure_ascii=False, indent=2)}\n\n"
        f"Previous issues found:\n{json.dumps(previous_issues, ensure_ascii=False, indent=2)}\n\n"
        f"Revised IR:\n{json.dumps(ir_new, ensure_ascii=False, indent=2)}\n\n"
        "Evaluate whether the revised IR has fixed the previous issues "
        "and whether any new issues have been introduced. "
        "Be even stricter than before — the parser should genuinely improve. "
        "Return the evaluation JSON."
    )


# ── data structures ─────────────────────────────────────────────────

@dataclass
class EvalIssue:
    dimension: str
    severity: str  # critical | major | minor
    description: str
    path: str = ""
    suggestion: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "severity": self.severity,
            "description": self.description,
            "path": self.path,
            "suggestion": self.suggestion,
        }


@dataclass
class EvalReport:
    dimensions: dict[str, float] = field(default_factory=dict)
    overall_score: float = 0.0
    issues: list[EvalIssue] = field(default_factory=list)
    accept: bool = False
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimensions": self.dimensions,
            "overall_score": self.overall_score,
            "issues": [i.to_dict() for i in self.issues],
            "accept": self.accept,
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalReport:
        issues = [
            EvalIssue(**iss) for iss in data.get("issues", [])
        ]
        dims = data.get("dimensions", {})
        return cls(
            dimensions={d: float(dims.get(d, 0.0)) for d in EVAL_DIMENSIONS},
            overall_score=float(data.get("overall_score", 0.0)),
            issues=issues,
            accept=bool(data.get("accept", False)),
            summary=str(data.get("summary", "")),
        )

    @property
    def critical_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "critical")

    @property
    def major_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "major")

    def feedback_text(self) -> str:
        """Format issues as text feedback for the parsing agent."""
        lines: list[str] = []
        for iss in self.issues:
            lines.append(
                f"[{iss.severity.upper()}] {iss.dimension}: {iss.description}"
                + (f" (at {iss.path})" if iss.path else "")
                + (f" → suggestion: {iss.suggestion}" if iss.suggestion else "")
            )
        return "\n".join(lines) if lines else "No issues found."


# ── evaluation agent config ────────────────────────────────────────

@dataclass
class EvalAgentConfig:
    enable_knowledge: bool = True
    knowledge_path: str = "data/eval_knowledge.jsonl"
    accept_threshold: float = 0.7
    # stricter mode: evaluator becomes harder over time
    strictness_growth: float = 0.01  # per episode


# ── evaluation agent ────────────────────────────────────────────────

class EvalAgent:
    """Evaluates semantic IR quality, accumulates evaluation experience."""

    def __init__(
        self,
        llm_client: OpenAICompatibleClient | None = None,
        llm_config: LLMConfig | None = None,
        config: EvalAgentConfig | None = None,
    ):
        self.llm_client = llm_client or OpenAICompatibleClient(llm_config)
        self.config = config or EvalAgentConfig()
        self.knowledge = (
            KnowledgeStore(self.config.knowledge_path) if self.config.enable_knowledge else None
        )
        self._episode_count: int = 0
        self._strictness: float = 0.0  # accumulated strictness bonus

    @property
    def effective_threshold(self) -> float:
        """Threshold rises over time — evaluator gets harder."""
        return min(self.config.accept_threshold + self._strictness, 0.95)

    def tick_episode(self) -> None:
        """Called after each RL episode so the evaluator can grow stricter."""
        self._episode_count += 1
        self._strictness = self._episode_count * self.config.strictness_growth

    # ── core evaluation ─────────────────────────────────────────────

    def evaluate(
        self,
        text: str,
        ir_json: dict[str, Any],
        language_hint: str = "auto",
    ) -> EvalReport:
        """Evaluate a single IR against the original text."""
        user_content = _build_eval_prompt(text, ir_json, language_hint)
        messages = [
            {"role": "system", "content": EVAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        try:
            response = self.llm_client.chat(messages)
            raw = extract_json_object(response)
            report = EvalReport.from_dict(raw)
        except Exception as exc:
            log.warning("Eval LLM call failed: %s — returning default fail report", exc)
            report = EvalReport(
                overall_score=0.0,
                accept=False,
                summary=f"Evaluation failed: {exc}",
            )

        # override accept using effective threshold
        report.accept = (
            report.overall_score >= self.effective_threshold
            and report.critical_count == 0
        )

        # store eval experience
        self._store_eval(text, ir_json, report)
        return report

    def evaluate_revision(
        self,
        text: str,
        ir_old: dict[str, Any],
        ir_new: dict[str, Any],
        previous_issues: list[dict[str, Any]],
    ) -> EvalReport:
        """Comparative evaluation — is the revision truly better?"""
        user_content = _build_comparative_eval_prompt(text, ir_old, ir_new, previous_issues)
        messages = [
            {"role": "system", "content": EVAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        try:
            response = self.llm_client.chat(messages)
            raw = extract_json_object(response)
            report = EvalReport.from_dict(raw)
        except Exception as exc:
            log.warning("Comparative eval failed: %s", exc)
            report = EvalReport(overall_score=0.0, accept=False, summary=f"Eval failed: {exc}")

        report.accept = (
            report.overall_score >= self.effective_threshold
            and report.critical_count == 0
        )
        self._store_eval(text, ir_new, report)
        return report

    # ── knowledge accumulation ──────────────────────────────────────

    def _store_eval(
        self, text: str, ir_json: dict[str, Any], report: EvalReport,
    ) -> None:
        if not self.knowledge:
            return
        entry_result = {
            "ir": ir_json,
            "eval": report.to_dict(),
        }
        self.knowledge.add(text, "eval", entry_result)
        log.debug(
            "Eval stored (score=%.2f, issues=%d, kb=%d)",
            report.overall_score,
            len(report.issues),
            self.knowledge.size,
        )

    def lookup_past_evals(self, text: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve past evaluations for similar texts — helps evaluator be consistent."""
        if not self.knowledge:
            return []
        similar = self.knowledge.lookup_similar(text, top_k=top_k, threshold=0.35)
        return [e.result for e in similar]

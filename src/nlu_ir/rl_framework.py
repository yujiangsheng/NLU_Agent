"""Reinforcement-learning adversarial loop between Parser and Evaluator agents.

Design:
  - Parser (policy π_P) generates semantic IR  →  tries to maximize quality score.
  - Evaluator (policy π_E) critiques the IR     →  tries to find real issues, penalized
    for accepting bad IR or rejecting good IR.
  - Both agents accumulate experience in their own knowledge stores.
  - Each *episode* is a multi-round game on one sentence:
      1. Parser produces IR.
      2. Evaluator scores it and lists issues.
      3. If not accepted, Parser revises (up to max_rounds).
      4. At episode end, rewards are computed and experience is stored.
  - Over many episodes both agents improve:
      • Parser learns which patterns get rejected and adapts.
      • Evaluator grows stricter (threshold rises) and learns common failure modes.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agent import SemanticParsingAgent
from .eval_agent import EvalAgent, EvalReport
from .llm_client import LLMConfig, OpenAICompatibleClient
from .normalizer import normalize_document
from .prompts import (
    build_revise_prompt,
    extract_json_object,
)

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Data structures
# ═══════════════════════════════════════════════════════════════════

@dataclass
class RoundRecord:
    """One round inside an episode."""
    round_no: int
    ir: dict[str, Any]
    eval_report: dict[str, Any]  # EvalReport.to_dict()
    accepted: bool
    parser_reward: float = 0.0
    evaluator_reward: float = 0.0


@dataclass
class Episode:
    """A complete multi-round game on a single input."""
    episode_id: int
    text: str
    language: str
    rounds: list[RoundRecord] = field(default_factory=list)
    final_ir: dict[str, Any] | None = None
    final_score: float = 0.0
    final_accepted: bool = False
    total_parser_reward: float = 0.0
    total_evaluator_reward: float = 0.0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "text": self.text,
            "language": self.language,
            "rounds": [
                {
                    "round_no": r.round_no,
                    "ir": r.ir,
                    "eval_report": r.eval_report,
                    "accepted": r.accepted,
                    "parser_reward": r.parser_reward,
                    "evaluator_reward": r.evaluator_reward,
                }
                for r in self.rounds
            ],
            "final_ir": self.final_ir,
            "final_score": self.final_score,
            "final_accepted": self.final_accepted,
            "total_parser_reward": self.total_parser_reward,
            "total_evaluator_reward": self.total_evaluator_reward,
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass
class ExperienceEntry:
    """One learning sample for either agent."""
    text: str
    ir: dict[str, Any]
    score: float
    feedback: str
    reward: float
    role: str  # "parser" | "evaluator"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "ir": self.ir,
            "score": self.score,
            "feedback": self.feedback,
            "reward": self.reward,
            "role": self.role,
        }


# ═══════════════════════════════════════════════════════════════════
# Experience buffer — append-only JSONL
# ═══════════════════════════════════════════════════════════════════

class ExperienceBuffer:
    """Stores experience tuples for one agent role. JSONL-backed."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._entries: list[ExperienceEntry] = []
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                self._entries.append(ExperienceEntry(**d))
            except Exception:
                continue

    def add(self, entry: ExperienceEntry) -> None:
        self._entries.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")

    @property
    def size(self) -> int:
        return len(self._entries)

    def recent(self, n: int = 10) -> list[ExperienceEntry]:
        return self._entries[-n:]

    def average_reward(self, last_n: int = 50) -> float:
        window = self._entries[-last_n:] if self._entries else []
        if not window:
            return 0.0
        return sum(e.reward for e in window) / len(window)


# ═══════════════════════════════════════════════════════════════════
# RL configuration
# ═══════════════════════════════════════════════════════════════════

@dataclass
class RLConfig:
    """Hyperparameters for the adversarial training loop."""
    max_rounds_per_episode: int = 3
    accept_threshold: float = 0.7
    # reward design
    parser_accept_bonus: float = 1.0       # parser gets this when evaluator accepts
    parser_improvement_bonus: float = 0.5  # parser gets this per-round score increase
    parser_reject_penalty: float = -0.3    # parser gets this when evaluator rejects final
    evaluator_find_issue_bonus: float = 0.2   # evaluator rewarded per real issue found
    evaluator_false_accept_penalty: float = -1.0  # if evaluator accepts bad IR (score regress)
    evaluator_false_reject_penalty: float = -0.5  # if evaluator rejects genuinely good IR
    # knowledge / experience paths
    parser_experience_path: str = "data/rl_parser_experience.jsonl"
    evaluator_experience_path: str = "data/rl_evaluator_experience.jsonl"
    episode_log_path: str = "data/rl_episodes.jsonl"
    # thresholds
    score_good_enough: float = 0.85  # IR considered "actually good" for reward calc


# ═══════════════════════════════════════════════════════════════════
# Revision prompt — parser rewrites IR using evaluator feedback
# ═══════════════════════════════════════════════════════════════════

_REVISE_SYSTEM = """
You are an expert semantic parser that learns from feedback.
You previously generated a JSON semantic IR that was critiqued.
Fix the issues listed below while preserving correct parts.
Return only the corrected JSON. No markdown.
""".strip()


# ═══════════════════════════════════════════════════════════════════
# Adversarial loop
# ═══════════════════════════════════════════════════════════════════

class AdversarialLoop:
    """Orchestrates the RL game between SemanticParsingAgent and EvalAgent.

    Usage::

        loop = AdversarialLoop(rl_config, parser_agent, eval_agent)
        episode = loop.run_episode("如果下雨，我就不去。", "zh")
        # or
        stats = loop.run_batch(sentences, num_epochs=3)
    """

    def __init__(
        self,
        config: RLConfig | None = None,
        parser: SemanticParsingAgent | None = None,
        evaluator: EvalAgent | None = None,
        llm_config: LLMConfig | None = None,
    ):
        self.config = config or RLConfig()
        self._llm_config = llm_config or LLMConfig()
        self._llm = OpenAICompatibleClient(self._llm_config)

        # agents
        self.parser = parser or SemanticParsingAgent(llm_config=self._llm_config)
        self.evaluator = evaluator or EvalAgent(llm_config=self._llm_config)

        # experience buffers
        self.parser_exp = ExperienceBuffer(self.config.parser_experience_path)
        self.evaluator_exp = ExperienceBuffer(self.config.evaluator_experience_path)

        # episode log
        self._episode_counter = 0
        self._episode_log_path = Path(self.config.episode_log_path)

    # ── single episode ──────────────────────────────────────────────

    def run_episode(self, text: str, language: str = "auto") -> Episode:
        """Play one full game: parse → evaluate → revise → re-evaluate …"""
        t0 = time.time()
        self._episode_counter += 1
        ep = Episode(
            episode_id=self._episode_counter,
            text=text,
            language=language,
        )

        # --- round 1: initial parse ---
        try:
            current_ir = self.parser.parse(text, language_hint=language)
        except Exception as exc:
            log.warning("Parser failed in episode %d: %s", ep.episode_id, exc)
            ep.elapsed_seconds = time.time() - t0
            self._log_episode(ep)
            return ep

        prev_score = 0.0

        for round_no in range(1, self.config.max_rounds_per_episode + 1):
            # --- evaluate ---
            report = self.evaluator.evaluate(text, current_ir, language)

            p_reward, e_reward = self._compute_rewards(
                report, prev_score, round_no, self.config.max_rounds_per_episode,
            )

            rr = RoundRecord(
                round_no=round_no,
                ir=current_ir,
                eval_report=report.to_dict(),
                accepted=report.accept,
                parser_reward=p_reward,
                evaluator_reward=e_reward,
            )
            ep.rounds.append(rr)

            # store experience
            feedback_text = report.feedback_text()
            self.parser_exp.add(ExperienceEntry(
                text=text, ir=current_ir, score=report.overall_score,
                feedback=feedback_text, reward=p_reward, role="parser",
            ))
            self.evaluator_exp.add(ExperienceEntry(
                text=text, ir=current_ir, score=report.overall_score,
                feedback=feedback_text, reward=e_reward, role="evaluator",
            ))

            if report.accept:
                log.info(
                    "Episode %d round %d: ACCEPTED (score=%.2f)",
                    ep.episode_id, round_no, report.overall_score,
                )
                ep.final_ir = current_ir
                ep.final_score = report.overall_score
                ep.final_accepted = True
                break

            # --- revise if more rounds left ---
            if round_no < self.config.max_rounds_per_episode:
                log.info(
                    "Episode %d round %d: REJECTED (score=%.2f, issues=%d) → revising",
                    ep.episode_id, round_no, report.overall_score, len(report.issues),
                )
                prev_ir = current_ir
                current_ir = self._revise(text, current_ir, feedback_text, language)
            else:
                log.info(
                    "Episode %d round %d: REJECTED final (score=%.2f)",
                    ep.episode_id, round_no, report.overall_score,
                )
                ep.final_ir = current_ir
                ep.final_score = report.overall_score
                ep.final_accepted = False

            prev_score = report.overall_score

        # tally rewards
        ep.total_parser_reward = sum(r.parser_reward for r in ep.rounds)
        ep.total_evaluator_reward = sum(r.evaluator_reward for r in ep.rounds)
        ep.elapsed_seconds = time.time() - t0

        # tick evaluator (grows stricter)
        self.evaluator.tick_episode()

        # store final IR in parser knowledge
        if ep.final_accepted and ep.final_ir:
            self.parser.retrieval and self.parser.retrieval.store_result(
                text, language, ep.final_ir,
            )

        self._log_episode(ep)
        return ep

    # ── batch training ──────────────────────────────────────────────

    def run_batch(
        self,
        sentences: list[dict[str, str]],
        num_epochs: int = 1,
    ) -> dict[str, Any]:
        """Run multiple epochs over a list of sentences.

        Each sentence dict: {"text": "...", "language": "..."}
        """
        all_episodes: list[Episode] = []
        for epoch in range(1, num_epochs + 1):
            epoch_episodes: list[Episode] = []
            for item in sentences:
                ep = self.run_episode(item["text"], item.get("language", "auto"))
                epoch_episodes.append(ep)
            all_episodes.extend(epoch_episodes)

            # epoch stats
            scores = [ep.final_score for ep in epoch_episodes]
            accepted = sum(1 for ep in epoch_episodes if ep.final_accepted)
            avg_score = sum(scores) / len(scores) if scores else 0.0
            log.info(
                "Epoch %d/%d: %d sentences, %d accepted, avg_score=%.3f, "
                "parser_avg_reward=%.3f, evaluator_avg_reward=%.3f",
                epoch, num_epochs, len(sentences), accepted, avg_score,
                self.parser_exp.average_reward(len(sentences)),
                self.evaluator_exp.average_reward(len(sentences)),
            )

        return self._compute_stats(all_episodes, num_epochs)

    # ── reward computation ──────────────────────────────────────────

    def _compute_rewards(
        self,
        report: EvalReport,
        prev_score: float,
        round_no: int,
        max_rounds: int,
    ) -> tuple[float, float]:
        """Returns (parser_reward, evaluator_reward)."""
        cfg = self.config
        p_reward = 0.0
        e_reward = 0.0

        # --- parser reward ---
        if report.accept:
            p_reward += cfg.parser_accept_bonus
            # bonus for early acceptance
            p_reward += 0.1 * (max_rounds - round_no)
        else:
            # penalty grows with round
            p_reward += cfg.parser_reject_penalty * round_no

        # improvement bonus
        score_delta = report.overall_score - prev_score
        if score_delta > 0 and round_no > 1:
            p_reward += cfg.parser_improvement_bonus * score_delta

        # --- evaluator reward ---
        num_issues = len(report.issues)
        if num_issues > 0:
            e_reward += cfg.evaluator_find_issue_bonus * min(num_issues, 5)

        # penalize evaluator for accepting low-quality or rejecting high-quality
        if report.accept and report.overall_score < cfg.score_good_enough:
            e_reward += cfg.evaluator_false_accept_penalty
        if not report.accept and report.overall_score >= cfg.score_good_enough:
            e_reward += cfg.evaluator_false_reject_penalty

        return round(p_reward, 4), round(e_reward, 4)

    # ── revision via LLM ───────────────────────────────────────────

    def _revise(
        self,
        text: str,
        current_ir: dict[str, Any],
        feedback: str,
        language: str,
    ) -> dict[str, Any]:
        """Ask the LLM to revise the IR based on evaluator feedback."""
        # pull recent parser experience as extra context
        recent = self.parser_exp.recent(5)
        context_lines: list[str] = []
        for exp in recent:
            if exp.reward > 0:
                context_lines.append(
                    f"[past good] score={exp.score:.2f}: "
                    + json.dumps(exp.ir, ensure_ascii=False)[:300]
                )
        context_block = "\n".join(context_lines)

        prompt = _build_revise_prompt(text, current_ir, feedback, language)
        if context_block:
            prompt = (
                "Learning from past experience:\n"
                + context_block
                + "\n\n"
                + prompt
            )

        messages = [
            {"role": "system", "content": _REVISE_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        try:
            response = self._llm.chat(messages)
            raw = extract_json_object(response)
            return normalize_document(raw, omit_empty_slots=True)
        except Exception as exc:
            log.warning("Revision failed: %s — returning original IR", exc)
            return current_ir

    # ── logging / stats ─────────────────────────────────────────────

    def _log_episode(self, ep: Episode) -> None:
        self._episode_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._episode_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ep.to_dict(), ensure_ascii=False) + "\n")

    def _compute_stats(
        self, episodes: list[Episode], num_epochs: int,
    ) -> dict[str, Any]:
        if not episodes:
            return {"episodes": 0}
        scores = [ep.final_score for ep in episodes]
        accepted = sum(1 for ep in episodes if ep.final_accepted)
        p_rewards = [ep.total_parser_reward for ep in episodes]
        e_rewards = [ep.total_evaluator_reward for ep in episodes]
        return {
            "episodes": len(episodes),
            "num_epochs": num_epochs,
            "accepted": accepted,
            "accept_rate": round(accepted / len(episodes), 4),
            "avg_score": round(sum(scores) / len(scores), 4),
            "avg_parser_reward": round(sum(p_rewards) / len(p_rewards), 4),
            "avg_evaluator_reward": round(sum(e_rewards) / len(e_rewards), 4),
            "parser_experience_size": self.parser_exp.size,
            "evaluator_experience_size": self.evaluator_exp.size,
            "evaluator_threshold": round(self.evaluator.effective_threshold, 4),
        }

    # ── getters for external inspection ─────────────────────────────

    def get_parser_stats(self) -> dict[str, Any]:
        return {
            "experience_size": self.parser_exp.size,
            "recent_avg_reward": round(self.parser_exp.average_reward(50), 4),
            "knowledge_size": (
                self.parser.retrieval.knowledge.size if self.parser.retrieval else 0
            ),
        }

    def get_evaluator_stats(self) -> dict[str, Any]:
        return {
            "experience_size": self.evaluator_exp.size,
            "recent_avg_reward": round(self.evaluator_exp.average_reward(50), 4),
            "knowledge_size": (
                self.evaluator.knowledge.size if self.evaluator.knowledge else 0
            ),
            "effective_threshold": round(self.evaluator.effective_threshold, 4),
            "episode_count": self.evaluator._episode_count,
        }

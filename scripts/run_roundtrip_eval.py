#!/usr/bin/env python3
"""Batch round-trip evaluation script.

Reads a corpus of sentences, runs each through the full round-trip pipeline
(parse → generate → deep analysis), and produces:
  1. Per-item JSONL results (detailed)
  2. Aggregate report (JSON summary)
  3. Console summary with problem diagnosis

Usage:
    # Full run with LLM analysis
    python scripts/run_roundtrip_eval.py examples/zh_test_corpus.txt \
        --output-dir data/roundtrip_results \
        --language zh --verbose

    # Quick run without deep LLM analysis (surface diff only)
    python scripts/run_roundtrip_eval.py examples/zh_test_corpus.txt \
        --output-dir data/roundtrip_results \
        --no-deep-analysis

    # Dry run (validate setup, no LLM calls)
    python scripts/run_roundtrip_eval.py examples/zh_test_corpus.txt --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nlu_ir.agent import SemanticAgentConfig, SemanticParsingAgent
from nlu_ir.generator import GeneratorAgent, GeneratorConfig
from nlu_ir.llm_client import LLMConfig
from nlu_ir.retrieval import RetrievalConfig
from nlu_ir.roundtrip import (
    BatchRoundTripReport,
    RoundTripConfig,
    RoundTripEvaluator,
    compute_surface_diff,
)

log = logging.getLogger("roundtrip_eval")


# ── input loading ──────────────────────────────────────────────────

def load_sentences(path: Path, default_lang: str = "zh") -> list[dict[str, str]]:
    """Load sentences from .txt or .jsonl file."""
    sentences: list[dict[str, str]] = []
    suffix = path.suffix.lower()

    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if suffix == ".jsonl":
            obj = json.loads(line)
            sentences.append({
                "text": obj.get("text", ""),
                "language": obj.get("language", default_lang),
            })
        else:
            sentences.append({"text": line, "language": default_lang})

    return sentences


# ── console reporting ──────────────────────────────────────────────

def print_report(report: BatchRoundTripReport) -> None:
    """Pretty-print the batch report to console."""
    d = report.to_dict()
    s = d["summary"]

    print("\n" + "=" * 70)
    print("  Round-Trip Evaluation Report")
    print("=" * 70)

    print(f"\n  Total sentences:        {s['total']}")
    print(f"  Parse success:          {s['parse_ok']} ({s['parse_success_rate']:.1%})")
    print(f"  Generate success:       {s['generate_ok']} ({s['generate_success_rate']:.1%})")
    print(f"  Full round-trip OK:     {s['full_success']}")
    print(f"  Semantically equivalent:{s['equivalent_count']} ({s['equivalence_rate']:.1%})")
    print(f"  Average similarity:     {s['avg_similarity']:.3f}")
    print(f"  Average char overlap:   {s['avg_char_overlap']:.3f}")
    print(f"  Average token overlap:  {s['avg_token_overlap']:.3f}")

    t = d["timing"]
    print(f"\n  Avg parse time:         {t['avg_parse_s']:.2f}s")
    print(f"  Avg generate time:      {t['avg_generate_s']:.2f}s")
    print(f"  Avg analysis time:      {t['avg_analysis_s']:.2f}s")

    ea = d["error_analysis"]
    if ea["error_types"]:
        print("\n  Error types:")
        for etype, count in sorted(ea["error_types"].items(), key=lambda x: -x[1]):
            print(f"    {etype:30s} {count:4d}")

    if ea["stage_attribution"]:
        print("\n  Stage attribution (where problems originate):")
        for stage, count in ea["stage_attribution"].items():
            if count > 0:
                print(f"    {stage:30s} {count:4d}")

    if ea["severity_distribution"]:
        print("\n  Severity distribution:")
        for sev, count in ea["severity_distribution"].items():
            if count > 0:
                print(f"    {sev:30s} {count:4d}")

    if d["failed_items"]:
        print(f"\n  Failed items ({len(d['failed_items'])}):")
        for item in d["failed_items"][:10]:
            print(f"    [{item['index']:3d}] {item['original'][:50]}")
            print(f"         Error: {item['error'][:80]}")

    if d["low_similarity_items"]:
        print(f"\n  Low similarity items ({len(d['low_similarity_items'])}):")
        for item in d["low_similarity_items"][:10]:
            print(f"    [{item['index']:3d}] sim={item['similarity']:.2f}")
            print(f"         Original:  {item['original'][:50]}")
            print(f"         Generated: {item['generated'][:50]}")
            diffs = item.get("differences", [])
            for diff in diffs[:3]:
                t = diff.get("type", "?")
                stage = diff.get("stage", "?")
                expl = diff.get("explanation", "")[:60]
                print(f"         [{stage}/{t}] {expl}")

    print("\n" + "=" * 70)


# ── dry run ────────────────────────────────────────────────────────

def dry_run(sentences: list[dict[str, str]], args: argparse.Namespace) -> None:
    """Validate setup without making LLM calls."""
    print("=" * 60)
    print("  DRY RUN — Round-Trip Evaluation")
    print("=" * 60)
    print(f"\n  Corpus:     {args.input}")
    print(f"  Sentences:  {len(sentences)}")
    print(f"  Language:   {args.language}")
    print(f"  Style:      {args.style}")
    print(f"  Deep analysis: {not args.no_deep_analysis}")
    print(f"  Model:      {args.model}")
    print(f"  Base URL:   {args.base_url}")
    print(f"  Output dir: {args.output_dir}")

    print(f"\n  Sample sentences:")
    for i, s in enumerate(sentences[:5]):
        print(f"    [{i}] {s['text'][:60]}")
    if len(sentences) > 5:
        print(f"    ... and {len(sentences) - 5} more")

    # Validate imports
    print("\n  Module check:")
    for name in ["nlu_ir.agent", "nlu_ir.generator", "nlu_ir.roundtrip",
                  "nlu_ir.llm_client", "nlu_ir.normalizer"]:
        try:
            __import__(name)
            print(f"    ✓ {name}")
        except Exception as exc:
            print(f"    ✗ {name}: {exc}")

    # Check output directory
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  Output directory: {out_dir.resolve()} (created)")

    print("\n  Dry run complete. Use without --dry-run to execute.")
    print("=" * 60)


# ── main entry ─────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Batch round-trip evaluation: parse → generate → diff analysis",
    )
    p.add_argument("input", type=Path, help="Input corpus (.txt or .jsonl)")
    p.add_argument("--output-dir", default="data/roundtrip_results", help="Output directory")
    p.add_argument("--language", default="zh", choices=["zh", "en", "auto"], help="Default language")
    p.add_argument("--style", default="default",
                   choices=["default", "formal", "colloquial", "literary"],
                   help="Generation style")
    p.add_argument("--no-deep-analysis", action="store_true",
                   help="Skip LLM-based deep analysis (surface diff only)")
    p.add_argument("--low-sim-threshold", type=float, default=0.8,
                   help="Similarity threshold below which to flag items")
    p.add_argument("--continue-on-error", action="store_true", default=True,
                   help="Continue batch on errors (default: true)")
    p.add_argument("--dry-run", action="store_true", help="Validate setup without LLM calls")
    p.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    # LLM args
    p.add_argument("--model", default="qwen2.5-7b-instruct", help="LLM model name")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1",
                   help="OpenAI-compatible endpoint")

    # Parser/knowledge args
    p.add_argument("--schema", type=Path,
                   default=ROOT / "schema" / "utterance.schema.json",
                   help="Schema path")
    p.add_argument("--no-validate", action="store_true", help="Skip schema validation")
    p.add_argument("--no-repair", action="store_true", help="Skip repair pass")
    p.add_argument("--knowledge-path", default="data/knowledge.jsonl",
                   help="Knowledge store path")
    p.add_argument("--no-knowledge", action="store_true", help="Disable knowledge cache")
    p.add_argument("--no-retrieval", action="store_true", help="Disable retrieval fallback")

    # Limit
    p.add_argument("--limit", type=int, default=0,
                   help="Limit number of sentences (0 = all)")

    return p


def main() -> None:
    args = build_parser().parse_args()

    # Logging
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    # Load sentences
    sentences = load_sentences(args.input, default_lang=args.language)
    if not sentences:
        print("No sentences loaded.")
        return

    if args.limit > 0:
        sentences = sentences[:args.limit]

    # Dry run
    if args.dry_run:
        dry_run(sentences, args)
        return

    # Prepare output directory
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = str(out_dir / "roundtrip_details.jsonl")
    report_path = str(out_dir / "roundtrip_report.json")

    # Build components
    llm_config = LLMConfig(model=args.model, base_url=args.base_url)

    retrieval_cfg = RetrievalConfig(knowledge_path=args.knowledge_path)
    parser_config = SemanticAgentConfig(
        schema_path=str(args.schema),
        omit_empty_slots=True,
        enable_validation=not args.no_validate,
        enable_repair=not args.no_repair,
        enable_knowledge=not args.no_knowledge,
        enable_retrieval_fallback=not args.no_retrieval,
        retrieval_config=retrieval_cfg,
    )

    generator_config = GeneratorConfig(
        default_language=args.language,
        style=args.style,
    )

    rt_config = RoundTripConfig(
        default_language=args.language,
        style=args.style,
        enable_deep_analysis=not args.no_deep_analysis,
        low_similarity_threshold=args.low_sim_threshold,
        continue_on_error=args.continue_on_error,
    )

    evaluator = RoundTripEvaluator(
        llm_config=llm_config,
        parser_config=parser_config,
        generator_config=generator_config,
        config=rt_config,
    )

    # Run
    print(f"Starting round-trip evaluation on {len(sentences)} sentences...")
    print(f"  Model: {args.model}")
    print(f"  Language: {args.language} | Style: {args.style}")
    print(f"  Deep analysis: {not args.no_deep_analysis}")
    print(f"  Output: {out_dir}\n")

    t0 = time.time()
    report = evaluator.evaluate_batch(sentences, output_path=detail_path)
    total_time = time.time() - t0

    # Write report
    report_dict = report.to_dict()
    report_dict["meta"] = {
        "corpus": str(args.input),
        "model": args.model,
        "language": args.language,
        "style": args.style,
        "deep_analysis": not args.no_deep_analysis,
        "total_time_s": round(total_time, 2),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    # Console output
    print_report(report)
    print(f"\n  Total wall time: {total_time:.1f}s")
    print(f"  Detail results:  {detail_path}")
    print(f"  Summary report:  {report_path}")


if __name__ == "__main__":
    main()

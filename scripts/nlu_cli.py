"""Unified CLI for NLU semantic IR toolkit.

Subcommands:
- parse
- batch
- normalize
- evaluate
- train
- generate
- roundtrip
- roundtrip-eval
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nlu_ir.agent import SemanticAgentConfig, SemanticParsingAgent
from nlu_ir.eval_agent import EvalAgent, EvalAgentConfig
from nlu_ir.generator import GeneratorAgent, GeneratorConfig
from nlu_ir.llm_client import LLMConfig
from nlu_ir.normalizer import dump_json, load_json, normalize_document, validate_with_schema
from nlu_ir.retrieval import RetrievalConfig
from nlu_ir.rl_framework import AdversarialLoop, RLConfig
from nlu_ir.roundtrip import RoundTripConfig, RoundTripEvaluator

SCHEMA_DEFAULT = ROOT / "schema" / "utterance.schema.json"


# ── shared helpers ──────────────────────────────────────────────────

def _add_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="qwen2.5-7b-instruct", help="LLM model name")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible endpoint")


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--schema", type=Path, default=SCHEMA_DEFAULT, help="Schema path")
    parser.add_argument("--no-validate", action="store_true", help="Skip schema validation")
    parser.add_argument("--no-repair", action="store_true", help="Skip repair pass on validation failure")
    parser.add_argument("--keep-empty", action="store_true", help="Keep empty slots in output")


def _add_knowledge_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--knowledge-path", default="data/knowledge.jsonl", help="Knowledge store JSONL path")
    parser.add_argument("--no-knowledge", action="store_true", help="Disable knowledge cache & accumulation")
    parser.add_argument("--no-retrieval", action="store_true", help="Disable retrieval fallback (search/RAG)")
    parser.add_argument("--search-api-url", default="", help="Web search API URL")
    parser.add_argument("--search-api-key", default="", help="Web search API key")
    parser.add_argument("--search-engine", default="serpapi", choices=["serpapi", "bing", "custom"], help="Search engine type")
    parser.add_argument("--rag-api-url", default="", help="RAG API URL")
    parser.add_argument("--rag-api-key", default="", help="RAG API key")


def _add_rl_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-rounds", type=int, default=3, help="Max rounds per episode")
    parser.add_argument("--accept-threshold", type=float, default=0.7, help="Score threshold to accept IR")
    parser.add_argument("--strictness-growth", type=float, default=0.01, help="Evaluator strictness growth per episode")
    parser.add_argument("--eval-knowledge-path", default="data/eval_knowledge.jsonl", help="Evaluator knowledge path")
    parser.add_argument("--parser-exp-path", default="data/rl_parser_experience.jsonl", help="Parser experience path")
    parser.add_argument("--evaluator-exp-path", default="data/rl_evaluator_experience.jsonl", help="Evaluator experience path")
    parser.add_argument("--episode-log-path", default="data/rl_episodes.jsonl", help="Episode log path")


def _make_agent(args: argparse.Namespace) -> SemanticParsingAgent:
    retrieval_cfg = RetrievalConfig(
        knowledge_path=args.knowledge_path,
        search_enabled=not args.no_retrieval and bool(args.search_api_url),
        search_api_url=args.search_api_url,
        search_api_key=args.search_api_key,
        search_engine=args.search_engine,
        rag_enabled=not args.no_retrieval and bool(args.rag_api_url),
        rag_api_url=args.rag_api_url,
        rag_api_key=args.rag_api_key,
    )
    return SemanticParsingAgent(
        llm_config=LLMConfig(model=args.model, base_url=args.base_url),
        agent_config=SemanticAgentConfig(
            schema_path=str(args.schema),
            omit_empty_slots=not args.keep_empty,
            enable_validation=not args.no_validate,
            enable_repair=not args.no_repair,
            enable_knowledge=not args.no_knowledge,
            enable_retrieval_fallback=not args.no_retrieval,
            retrieval_config=retrieval_cfg,
        ),
    )


def _validate_items(items: Any, schema: Path) -> None:
    if isinstance(items, list):
        for i, item in enumerate(items):
            try:
                validate_with_schema(item, schema)
            except Exception as exc:
                raise ValueError(f"Validation failed at item {i}: {exc}") from exc
    else:
        validate_with_schema(items, schema)


# ── subcommand: parse ───────────────────────────────────────────────

def cmd_parse(args: argparse.Namespace) -> None:
    agent = _make_agent(args)
    result = agent.parse(text=args.text, language_hint=args.language)
    print(json.dumps(result, ensure_ascii=False, indent=2))


# ── subcommand: batch ───────────────────────────────────────────────

def _load_txt(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if text:
            rows.append({"_line": i, "text": text, "language": "auto"})
    return rows


def _load_jsonl(path: Path, text_key: str, lang_key: str, fallback_lang: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        text = obj.get(text_key)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Line {i}: missing text in key '{text_key}'")
        rows.append({
            "_line": i,
            "text": text.strip(),
            "language": obj.get(lang_key, fallback_lang),
        })
    return rows


def cmd_batch(args: argparse.Namespace) -> None:
    fmt = args.input_format
    if fmt == "auto":
        fmt = "jsonl" if args.input.suffix.lower() == ".jsonl" else "txt"

    inputs = (
        _load_txt(args.input) if fmt == "txt"
        else _load_jsonl(args.input, args.text_key, args.language_key, args.language)
    )

    agent = _make_agent(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ok = fail = 0

    with args.output.open("w", encoding="utf-8") as f:
        for item in inputs:
            line_no, text = item["_line"], item["text"]
            lang = item.get("language") or args.language
            try:
                parsed = agent.parse(text=text, language_hint=lang)
                parsed["source"] = {"line": line_no, "text": text, "language": lang}
                f.write(json.dumps(parsed, ensure_ascii=False) + "\n")
                ok += 1
            except Exception as exc:
                fail += 1
                if not args.continue_on_error:
                    raise RuntimeError(f"Failed at line {line_no}: {exc}") from exc
                f.write(json.dumps({"type": "error", "line": line_no, "text": text, "error": str(exc)}, ensure_ascii=False) + "\n")

    print(json.dumps({"total": len(inputs), "success": ok, "failed": fail}, ensure_ascii=False))


# ── subcommand: normalize ──────────────────────────────────────────

def cmd_normalize(args: argparse.Namespace) -> None:
    payload = load_json(args.input)
    normalized = normalize_document(payload, omit_empty_slots=not args.keep_empty)
    if not args.no_validate:
        _validate_items(normalized, args.schema)
    dump_json(args.output, normalized)


# ── subcommand: evaluate ───────────────────────────────────────────

def cmd_evaluate(args: argparse.Namespace) -> None:
    """Evaluate a single IR using the EvalAgent."""
    llm = LLMConfig(model=args.model, base_url=args.base_url)
    eval_cfg = EvalAgentConfig(
        enable_knowledge=not args.no_eval_knowledge,
        knowledge_path=args.eval_knowledge_path,
        accept_threshold=args.accept_threshold,
    )
    evaluator = EvalAgent(llm_config=llm, config=eval_cfg)

    ir_json = load_json(args.ir_file)
    report = evaluator.evaluate(args.text, ir_json, args.language)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))


# ── subcommand: train ──────────────────────────────────────────────

def _load_train_sentences(path: Path) -> list[dict[str, str]]:
    """Load sentences for training from txt or jsonl."""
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
                "language": obj.get("language", "auto"),
            })
        else:
            sentences.append({"text": line, "language": "auto"})
    return sentences


def cmd_train(args: argparse.Namespace) -> None:
    """Run adversarial training loop."""
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO if args.verbose else _logging.WARNING,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    llm = LLMConfig(model=args.model, base_url=args.base_url)

    # build parser agent
    retrieval_cfg = RetrievalConfig(
        knowledge_path=args.knowledge_path,
        search_enabled=not args.no_retrieval and bool(args.search_api_url),
        search_api_url=args.search_api_url,
        search_api_key=args.search_api_key,
        search_engine=args.search_engine,
        rag_enabled=not args.no_retrieval and bool(args.rag_api_url),
        rag_api_url=args.rag_api_url,
        rag_api_key=args.rag_api_key,
    )
    parser = SemanticParsingAgent(
        llm_config=llm,
        agent_config=SemanticAgentConfig(
            schema_path=str(args.schema),
            omit_empty_slots=True,
            enable_knowledge=not args.no_knowledge,
            enable_retrieval_fallback=not args.no_retrieval,
            retrieval_config=retrieval_cfg,
        ),
    )

    # build eval agent
    evaluator = EvalAgent(
        llm_config=llm,
        config=EvalAgentConfig(
            enable_knowledge=True,
            knowledge_path=args.eval_knowledge_path,
            accept_threshold=args.accept_threshold,
            strictness_growth=args.strictness_growth,
        ),
    )

    # build RL config
    rl_cfg = RLConfig(
        max_rounds_per_episode=args.max_rounds,
        accept_threshold=args.accept_threshold,
        parser_experience_path=args.parser_exp_path,
        evaluator_experience_path=args.evaluator_exp_path,
        episode_log_path=args.episode_log_path,
    )

    loop = AdversarialLoop(config=rl_cfg, parser=parser, evaluator=evaluator, llm_config=llm)

    sentences = _load_train_sentences(args.input)
    if not sentences:
        print("No sentences loaded.")
        return

    stats = loop.run_batch(sentences, num_epochs=args.epochs)
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    # final summary
    print("\n--- Parser stats ---")
    print(json.dumps(loop.get_parser_stats(), ensure_ascii=False, indent=2))
    print("\n--- Evaluator stats ---")
    print(json.dumps(loop.get_evaluator_stats(), ensure_ascii=False, indent=2))


# ── subcommand: generate ───────────────────────────────────────────

def cmd_generate(args: argparse.Namespace) -> None:
    """Generate natural language from semantic IR."""
    llm = LLMConfig(model=args.model, base_url=args.base_url)
    gen_cfg = GeneratorConfig(
        default_language=args.language,
        style=args.style,
        enable_roundtrip=args.roundtrip,
    )
    generator = GeneratorAgent(llm_config=llm, config=gen_cfg)

    ir_json = load_json(args.ir_file)

    # handle array of IRs
    items = ir_json if isinstance(ir_json, list) else [ir_json]

    for i, item in enumerate(items):
        if args.bilingual:
            results = generator.generate_bilingual(item, style=args.style)
            for lang, res in results.items():
                out = res.to_dict()
                out["index"] = i
                print(json.dumps(out, ensure_ascii=False))
        else:
            original = args.original_text if hasattr(args, 'original_text') else None
            result = generator.generate(
                item,
                target_language=args.language,
                style=args.style,
                original_text=original,
            )
            out = result.to_dict()
            out["index"] = i
            print(json.dumps(out, ensure_ascii=False))


def cmd_roundtrip(args: argparse.Namespace) -> None:
    """Parse → Generate → deep diff analysis for a single sentence."""
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO if getattr(args, "verbose", False) else _logging.WARNING,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    llm = LLMConfig(model=args.model, base_url=args.base_url)
    retrieval_cfg = RetrievalConfig(knowledge_path=args.knowledge_path)
    parser_cfg = SemanticAgentConfig(
        schema_path=str(args.schema),
        omit_empty_slots=not args.keep_empty,
        enable_validation=not args.no_validate,
        enable_repair=not args.no_repair,
        enable_knowledge=not args.no_knowledge,
        enable_retrieval_fallback=not args.no_retrieval,
        retrieval_config=retrieval_cfg,
    )
    gen_cfg = GeneratorConfig(
        default_language=args.language,
        style=args.style,
    )
    rt_cfg = RoundTripConfig(
        default_language=args.language,
        style=args.style,
        enable_deep_analysis=True,
    )

    evaluator = RoundTripEvaluator(
        llm_config=llm,
        parser_config=parser_cfg,
        generator_config=gen_cfg,
        config=rt_cfg,
    )

    result = evaluator.evaluate_sentence(args.text, language=args.language)
    output = result.to_dict()

    # Optionally generate in the other language too
    if args.bilingual:
        other_lang = "en" if args.language == "zh" else "zh"
        gen = GeneratorAgent(llm_client=evaluator._llm_client, config=gen_cfg)
        other = gen.generate(result.ir, target_language=other_lang)
        output[f"generated_{other_lang}"] = other.generated_text

    print(json.dumps(output, ensure_ascii=False, indent=2))


def cmd_roundtrip_eval(args: argparse.Namespace) -> None:
    """Batch round-trip evaluation: parse → generate → diff for all sentences."""
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO if args.verbose else _logging.WARNING,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    llm = LLMConfig(model=args.model, base_url=args.base_url)
    retrieval_cfg = RetrievalConfig(knowledge_path=args.knowledge_path)
    parser_cfg = SemanticAgentConfig(
        schema_path=str(args.schema),
        omit_empty_slots=True,
        enable_validation=not args.no_validate,
        enable_repair=not args.no_repair,
        enable_knowledge=not args.no_knowledge,
        enable_retrieval_fallback=not args.no_retrieval,
        retrieval_config=retrieval_cfg,
    )
    gen_cfg = GeneratorConfig(
        default_language=args.language,
        style=args.style,
    )
    rt_cfg = RoundTripConfig(
        default_language=args.language,
        style=args.style,
        enable_deep_analysis=not args.no_deep_analysis,
        low_similarity_threshold=args.low_sim_threshold,
        continue_on_error=True,
    )

    evaluator = RoundTripEvaluator(
        llm_config=llm,
        parser_config=parser_cfg,
        generator_config=gen_cfg,
        config=rt_cfg,
    )

    # Load sentences
    sentences: list[dict[str, str]] = []
    suffix = args.input.suffix.lower()
    for line in args.input.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if suffix == ".jsonl":
            obj = json.loads(line)
            sentences.append({"text": obj.get("text", ""), "language": obj.get("language", args.language)})
        else:
            sentences.append({"text": line, "language": args.language})

    if args.limit > 0:
        sentences = sentences[:args.limit]

    if not sentences:
        print("No sentences loaded.")
        return

    # Prepare output
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = str(out_dir / "roundtrip_details.jsonl")
    report_path = str(out_dir / "roundtrip_report.json")

    print(f"Round-trip evaluation: {len(sentences)} sentences")
    print(f"  Model: {args.model} | Language: {args.language} | Style: {args.style}")
    print(f"  Deep analysis: {not args.no_deep_analysis}")
    print(f"  Output: {out_dir}\n")

    import time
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

    # Console summary
    s = report_dict["summary"]
    print("\n" + "=" * 60)
    print("  Round-Trip Evaluation Results")
    print("=" * 60)
    print(f"  Total:             {s['total']}")
    print(f"  Parse OK:          {s['parse_ok']} ({s['parse_success_rate']:.1%})")
    print(f"  Generate OK:       {s['generate_ok']} ({s['generate_success_rate']:.1%})")
    print(f"  Equivalent:        {s['equivalent_count']} ({s['equivalence_rate']:.1%})")
    print(f"  Avg similarity:    {s['avg_similarity']:.3f}")
    print(f"  Avg char overlap:  {s['avg_char_overlap']:.3f}")
    print(f"  Avg token overlap: {s['avg_token_overlap']:.3f}")

    ea = report_dict["error_analysis"]
    if ea["error_types"]:
        print("\n  Error types:")
        for etype, count in sorted(ea["error_types"].items(), key=lambda x: -x[1]):
            print(f"    {etype:30s} {count:4d}")
    if ea["stage_attribution"]:
        print("\n  Problem origin:")
        for stage, count in ea["stage_attribution"].items():
            if count > 0:
                print(f"    {stage:30s} {count:4d}")

    if report_dict["low_similarity_items"]:
        print(f"\n  Low similarity items ({len(report_dict['low_similarity_items'])}):'")
        for item in report_dict["low_similarity_items"][:5]:
            print(f"    [{item['index']:3d}] sim={item['similarity']:.2f}  {item['original'][:45]}")
            print(f"         → {item['generated'][:45]}")

    print(f"\n  Wall time: {total_time:.1f}s")
    print(f"  Details:   {detail_path}")
    print(f"  Report:    {report_path}")
    print("=" * 60)


# ── CLI entry ───────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="NLU Semantic IR toolkit")
    sub = root.add_subparsers(dest="command", required=True)

    # parse
    p = sub.add_parser("parse", help="Parse a single sentence via LLM agent")
    p.add_argument("text", help="Input sentence")
    p.add_argument("--language", default="auto", help="Language hint")
    _add_llm_args(p)
    _add_output_args(p)
    _add_knowledge_args(p)

    # batch
    b = sub.add_parser("batch", help="Batch parse txt/jsonl via LLM agent")
    b.add_argument("input", type=Path, help="Input file (.txt or .jsonl)")
    b.add_argument("output", type=Path, help="Output JSONL path")
    b.add_argument("--input-format", choices=["auto", "txt", "jsonl"], default="auto")
    b.add_argument("--text-key", default="text", help="Text field name in JSONL")
    b.add_argument("--language-key", default="language", help="Language field name in JSONL")
    b.add_argument("--language", default="auto", help="Fallback language hint")
    b.add_argument("--continue-on-error", action="store_true", help="Emit error records and continue")
    _add_llm_args(b)
    _add_output_args(b)
    _add_knowledge_args(b)

    # normalize
    n = sub.add_parser("normalize", help="Normalize existing JSON without LLM")
    n.add_argument("input", type=Path, help="Input JSON file")
    n.add_argument("output", type=Path, help="Output JSON file")
    n.add_argument("--schema", type=Path, default=SCHEMA_DEFAULT, help="Schema path")
    n.add_argument("--no-validate", action="store_true", help="Skip schema validation")
    n.add_argument("--keep-empty", action="store_true", help="Keep empty slots")

    # evaluate
    e = sub.add_parser("evaluate", help="Evaluate a single IR via EvalAgent")
    e.add_argument("text", help="Original sentence")
    e.add_argument("ir_file", type=Path, help="Path to IR JSON file")
    e.add_argument("--language", default="auto", help="Language hint")
    e.add_argument("--accept-threshold", type=float, default=0.7, help="Accept threshold")
    e.add_argument("--eval-knowledge-path", default="data/eval_knowledge.jsonl", help="Eval knowledge path")
    e.add_argument("--no-eval-knowledge", action="store_true", help="Disable eval knowledge")
    _add_llm_args(e)

    # train — adversarial RL loop
    t = sub.add_parser("train", help="Adversarial RL training: parser vs evaluator")
    t.add_argument("input", type=Path, help="Training sentences file (.txt or .jsonl)")
    t.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    t.add_argument("--verbose", action="store_true", help="Enable detailed logging")
    _add_llm_args(t)
    _add_output_args(t)
    _add_knowledge_args(t)
    _add_rl_args(t)

    # generate — IR → natural language
    g = sub.add_parser("generate", help="Generate natural language from semantic IR")
    g.add_argument("ir_file", type=Path, help="Path to IR JSON file")
    g.add_argument("--language", default="zh", choices=["zh", "en", "auto"], help="Target language")
    g.add_argument("--style", default="default", choices=["default", "formal", "colloquial", "literary"], help="Generation style")
    g.add_argument("--bilingual", action="store_true", help="Generate both Chinese and English")
    g.add_argument("--roundtrip", action="store_true", help="Enable round-trip verification")
    g.add_argument("--original-text", default=None, help="Original text for round-trip comparison")
    _add_llm_args(g)

    # roundtrip — parse → generate → deep diff (single sentence)
    r = sub.add_parser("roundtrip", help="Round-trip test: parse → generate → deep diff analysis")
    r.add_argument("text", help="Input sentence")
    r.add_argument("--language", default="zh", choices=["zh", "en", "auto"], help="Language")
    r.add_argument("--style", default="default", choices=["default", "formal", "colloquial", "literary"], help="Generation style")
    r.add_argument("--bilingual", action="store_true", help="Also generate in the other language")
    _add_llm_args(r)
    _add_output_args(r)
    _add_knowledge_args(r)

    # roundtrip-eval — batch round-trip evaluation
    re_ = sub.add_parser("roundtrip-eval", help="Batch round-trip: parse → generate → diff for all sentences")
    re_.add_argument("input", type=Path, help="Input corpus (.txt or .jsonl)")
    re_.add_argument("--output-dir", default="data/roundtrip_results", help="Output directory")
    re_.add_argument("--language", default="zh", choices=["zh", "en", "auto"], help="Default language")
    re_.add_argument("--style", default="default", choices=["default", "formal", "colloquial", "literary"], help="Generation style")
    re_.add_argument("--no-deep-analysis", action="store_true", help="Skip LLM deep analysis (surface diff only)")
    re_.add_argument("--low-sim-threshold", type=float, default=0.8, help="Similarity threshold to flag items")
    re_.add_argument("--limit", type=int, default=0, help="Limit number of sentences (0=all)")
    re_.add_argument("--verbose", action="store_true", help="Enable detailed logging")
    _add_llm_args(re_)
    _add_output_args(re_)
    _add_knowledge_args(re_)

    return root


def main() -> None:
    args = build_parser().parse_args()
    dispatch = {
        "parse": cmd_parse,
        "batch": cmd_batch,
        "normalize": cmd_normalize,
        "evaluate": cmd_evaluate,
        "train": cmd_train,
        "generate": cmd_generate,
        "roundtrip": cmd_roundtrip,
        "roundtrip-eval": cmd_roundtrip_eval,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()

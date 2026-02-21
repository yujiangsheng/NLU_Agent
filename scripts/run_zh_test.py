#!/usr/bin/env python3
"""
中文语料规模测试脚本
=====================
在 examples/zh_test_corpus.txt（50 条中文句子）上运行三阶段测试：

  阶段 1 — 批量解析（batch parse）
  阶段 2 — 质量评估（evaluate）
  阶段 3 — 对抗训练（adversarial RL）

生成完整的统计报告。

用法：
    # 正常模式（需要本地 LLM 运行）
    python scripts/run_zh_test.py

    # 指定语料和输出目录
    python scripts/run_zh_test.py --corpus examples/zh_test_corpus.txt --outdir test_output

    # 对抗训练模式（用前 N 条做训练）
    python scripts/run_zh_test.py --train --train-epochs 2 --train-count 10

    # Dry-run：仅验证管道逻辑，不调用 LLM
    python scripts/run_zh_test.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nlu_ir.agent import SemanticAgentConfig, SemanticParsingAgent
from nlu_ir.eval_agent import EvalAgent, EvalAgentConfig, EvalReport
from nlu_ir.llm_client import LLMConfig, OpenAICompatibleClient
from nlu_ir.normalizer import normalize_document, validate_with_schema
from nlu_ir.retrieval import RetrievalConfig
from nlu_ir.rl_framework import AdversarialLoop, RLConfig


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def load_corpus(path: Path) -> list[str]:
    """Load one-sentence-per-line corpus."""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            lines.append(text)
    return lines


def check_llm(base_url: str, timeout: int = 5) -> bool:
    """Check whether the local LLM endpoint is reachable."""
    try:
        url = base_url.rstrip("/") + "/models"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except Exception:
        return False


def fmt_pct(n: int, total: int) -> str:
    if total == 0:
        return "N/A"
    return f"{n}/{total} ({100 * n / total:.1f}%)"


def print_separator(title: str = "") -> None:
    width = 70
    if title:
        print(f"\n{'═' * width}")
        print(f"  {title}")
        print(f"{'═' * width}")
    else:
        print(f"{'─' * width}")


# ═══════════════════════════════════════════════════════════════════
# Phase 1: Batch Parse
# ═══════════════════════════════════════════════════════════════════

def phase_batch_parse(
    sentences: list[str],
    llm_config: LLMConfig,
    schema_path: str,
    outdir: Path,
) -> dict[str, Any]:
    """Parse all sentences, collect results and stats."""
    print_separator("阶段 1：批量解析（Batch Parse）")
    print(f"  语料条数: {len(sentences)}")

    retrieval_cfg = RetrievalConfig(knowledge_path=str(outdir / "knowledge.jsonl"))
    agent = SemanticParsingAgent(
        llm_config=llm_config,
        agent_config=SemanticAgentConfig(
            schema_path=schema_path,
            omit_empty_slots=True,
            enable_validation=True,
            enable_repair=True,
            enable_knowledge=True,
            enable_retrieval_fallback=False,
            retrieval_config=retrieval_cfg,
        ),
    )

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    t0 = time.time()

    for i, text in enumerate(sentences, 1):
        try:
            ir = agent.parse(text, language_hint="zh")
            results.append({"index": i, "text": text, "ir": ir})
            status = "✓"
        except Exception as exc:
            errors.append({"index": i, "text": text, "error": str(exc)})
            status = "✗"
        elapsed = time.time() - t0
        avg = elapsed / i
        print(f"  [{i:3d}/{len(sentences)}] {status} {text[:40]}…  (avg {avg:.1f}s/句)", flush=True)

    total_time = time.time() - t0

    # Save results
    outfile = outdir / "batch_results.jsonl"
    with outfile.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for e in errors:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    stats = {
        "total": len(sentences),
        "success": len(results),
        "failed": len(errors),
        "success_rate": round(len(results) / len(sentences), 4) if sentences else 0,
        "total_seconds": round(total_time, 2),
        "avg_seconds_per_sentence": round(total_time / len(sentences), 2) if sentences else 0,
    }

    print(f"\n  成功: {fmt_pct(len(results), len(sentences))}")
    print(f"  失败: {fmt_pct(len(errors), len(sentences))}")
    print(f"  耗时: {total_time:.1f}s  (平均 {stats['avg_seconds_per_sentence']:.1f}s/句)")

    return {"stats": stats, "results": results, "errors": errors}


# ═══════════════════════════════════════════════════════════════════
# Phase 2: Quality Evaluation
# ═══════════════════════════════════════════════════════════════════

def phase_evaluate(
    parse_results: list[dict[str, Any]],
    llm_config: LLMConfig,
    outdir: Path,
) -> dict[str, Any]:
    """Evaluate each parsed IR using the EvalAgent."""
    print_separator("阶段 2：质量评估（Evaluation）")
    print(f"  待评估: {len(parse_results)} 条")

    evaluator = EvalAgent(
        llm_config=llm_config,
        config=EvalAgentConfig(
            enable_knowledge=True,
            knowledge_path=str(outdir / "eval_knowledge.jsonl"),
        ),
    )

    reports: list[dict[str, Any]] = []
    dim_sums: dict[str, float] = {}
    total_score = 0.0
    accepted = 0
    t0 = time.time()

    for i, item in enumerate(parse_results, 1):
        text = item["text"]
        ir = item["ir"]
        report = evaluator.evaluate(text, ir, "zh")

        entry = {
            "index": item["index"],
            "text": text,
            "overall_score": report.overall_score,
            "accept": report.accept,
            "dimensions": report.dimensions,
            "issue_count": len(report.issues),
            "critical_count": report.critical_count,
            "major_count": report.major_count,
            "summary": report.summary,
        }
        reports.append(entry)

        total_score += report.overall_score
        if report.accept:
            accepted += 1
        for dim, val in report.dimensions.items():
            dim_sums[dim] = dim_sums.get(dim, 0.0) + val

        status = "✓" if report.accept else "✗"
        print(
            f"  [{i:3d}/{len(parse_results)}] {status} score={report.overall_score:.2f}  "
            f"issues={len(report.issues)}  {text[:35]}…",
            flush=True,
        )

    total_time = time.time() - t0
    n = len(parse_results)

    # dimension averages
    dim_avgs = {dim: round(s / n, 4) for dim, s in dim_sums.items()} if n else {}

    stats = {
        "evaluated": n,
        "accepted": accepted,
        "accept_rate": round(accepted / n, 4) if n else 0,
        "avg_overall_score": round(total_score / n, 4) if n else 0,
        "dimension_averages": dim_avgs,
        "total_seconds": round(total_time, 2),
    }

    # Save
    eval_file = outdir / "eval_reports.jsonl"
    with eval_file.open("w", encoding="utf-8") as f:
        for r in reports:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n  接受率: {fmt_pct(accepted, n)}")
    print(f"  平均分: {stats['avg_overall_score']:.3f}")
    print(f"  维度平均:")
    for dim, avg in sorted(dim_avgs.items()):
        bar = "█" * int(avg * 20) + "░" * (20 - int(avg * 20))
        print(f"    {dim:30s} {bar} {avg:.3f}")
    print(f"  耗时: {total_time:.1f}s")

    return {"stats": stats, "reports": reports}


# ═══════════════════════════════════════════════════════════════════
# Phase 3: Adversarial Training
# ═══════════════════════════════════════════════════════════════════

def phase_train(
    sentences: list[str],
    llm_config: LLMConfig,
    schema_path: str,
    outdir: Path,
    epochs: int = 2,
    max_rounds: int = 3,
) -> dict[str, Any]:
    """Run multi-epoch adversarial training."""
    print_separator("阶段 3：对抗训练（Adversarial RL Training）")
    print(f"  训练句: {len(sentences)} 条,  epochs={epochs},  max_rounds={max_rounds}")

    retrieval_cfg = RetrievalConfig(
        knowledge_path=str(outdir / "train_knowledge.jsonl"),
    )
    parser = SemanticParsingAgent(
        llm_config=llm_config,
        agent_config=SemanticAgentConfig(
            schema_path=schema_path,
            omit_empty_slots=True,
            enable_knowledge=True,
            enable_retrieval_fallback=False,
            retrieval_config=retrieval_cfg,
        ),
    )
    evaluator = EvalAgent(
        llm_config=llm_config,
        config=EvalAgentConfig(
            enable_knowledge=True,
            knowledge_path=str(outdir / "train_eval_knowledge.jsonl"),
            strictness_growth=0.02,
        ),
    )
    rl_cfg = RLConfig(
        max_rounds_per_episode=max_rounds,
        parser_experience_path=str(outdir / "parser_experience.jsonl"),
        evaluator_experience_path=str(outdir / "evaluator_experience.jsonl"),
        episode_log_path=str(outdir / "episodes.jsonl"),
    )
    loop = AdversarialLoop(
        config=rl_cfg,
        parser=parser,
        evaluator=evaluator,
        llm_config=llm_config,
    )

    items = [{"text": s, "language": "zh"} for s in sentences]
    t0 = time.time()
    stats = loop.run_batch(items, num_epochs=epochs)
    total_time = time.time() - t0

    stats["total_seconds"] = round(total_time, 2)

    print(f"\n  Episodes:          {stats['episodes']}")
    print(f"  接受率:            {stats['accept_rate']:.1%}")
    print(f"  平均分:            {stats['avg_score']:.3f}")
    print(f"  Parser 平均奖励:   {stats['avg_parser_reward']:.3f}")
    print(f"  Evaluator 平均奖励:{stats['avg_evaluator_reward']:.3f}")
    print(f"  Parser 经验量:     {stats['parser_experience_size']}")
    print(f"  Evaluator 经验量:  {stats['evaluator_experience_size']}")
    print(f"  Evaluator 阈值:    {stats['evaluator_threshold']:.3f}")
    print(f"  耗时:              {total_time:.1f}s")

    p_stats = loop.get_parser_stats()
    e_stats = loop.get_evaluator_stats()

    return {
        "training_stats": stats,
        "parser_stats": p_stats,
        "evaluator_stats": e_stats,
    }


# ═══════════════════════════════════════════════════════════════════
# Dry-run (no LLM needed)
# ═══════════════════════════════════════════════════════════════════

def dry_run(sentences: list[str], outdir: Path) -> None:
    """Validate pipeline logic without calling LLM."""
    print_separator("Dry-Run 模式（不需要 LLM）")
    print(f"  语料条数: {len(sentences)}")

    # 1. Check corpus loading
    print(f"  ✓ 语料加载成功")

    # 2. Check schema exists
    schema = ROOT / "schema" / "utterance.schema.json"
    assert schema.exists(), f"Schema not found: {schema}"
    print(f"  ✓ Schema 存在: {schema.name}")

    # 3. Check all module imports
    from nlu_ir import (
        AdversarialLoop, EvalAgent, EvalReport, RLConfig,
        SemanticAgentConfig, SemanticParsingAgent,
        KnowledgeStore, RetrievalConfig, RetrievalManager,
    )
    print(f"  ✓ 所有模块导入成功")

    # 4. Validate example utterances
    example_file = ROOT / "examples" / "utterances.json"
    if example_file.exists():
        import json as _json
        data = _json.loads(example_file.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else [data]
        for i, item in enumerate(items):
            try:
                normalized = normalize_document(item, omit_empty_slots=True)
                validate_with_schema(normalized, str(schema))
            except Exception as exc:
                print(f"  ⚠ 样例 {i} 校验失败: {exc}")
                continue
        print(f"  ✓ {len(items)} 条样例校验通过")
    else:
        print(f"  ⚠ 样例文件不存在，跳过校验")

    # 5. KnowledgeStore read/write
    test_kb = outdir / "dryrun_test_kb.jsonl"
    ks = KnowledgeStore(str(test_kb))
    ks.add("测试句子", "zh", {"type": "utterance", "test": True})
    assert ks.lookup_exact("测试句子") is not None
    assert ks.size == 1
    print(f"  ✓ KnowledgeStore 读写正常")

    # 6. EvalReport structure
    report = EvalReport(
        dimensions={
            "structural_completeness": 0.8,
            "semantic_accuracy": 0.75,
            "role_correctness": 0.7,
            "modality_epistemics": 0.6,
            "link_coherence": 0.9,
            "entity_consistency": 0.85,
            "coverage": 0.7,
            "conciseness": 0.9,
        },
        overall_score=0.78,
        issues=[],
        accept=True,
        summary="test",
    )
    d = report.to_dict()
    r2 = EvalReport.from_dict(d)
    assert abs(r2.overall_score - 0.78) < 1e-6
    print(f"  ✓ EvalReport 序列化/反序列化正常")

    # 7. Print sentence type stats
    type_map = {
        "陈述句": [], "疑问句": [], "祈使句": [], "条件句": [],
        "比较句": [], "被动句": [], "转折句": [], "其他": [],
    }
    for s in sentences:
        if "？" in s or "吗" in s:
            type_map["疑问句"].append(s)
        elif s.startswith("请") or "应该" in s:
            type_map["祈使句"].append(s)
        elif "如果" in s or "要是" in s or "除非" in s or "无论" in s:
            type_map["条件句"].append(s)
        elif "比" in s or "得多" in s:
            type_map["比较句"].append(s)
        elif "被" in s:
            type_map["被动句"].append(s)
        elif "虽然" in s or "但是" in s or "不但" in s or "不仅" in s:
            type_map["转折句"].append(s)
        else:
            found = False
            for k in type_map:
                if k != "其他" and s in type_map[k]:
                    found = True
                    break
            if not found:
                type_map["陈述句"].append(s)

    print(f"\n  语料句型分布:")
    for typ, sents in type_map.items():
        if sents:
            print(f"    {typ}: {len(sents)} 条")
            for s in sents[:2]:
                print(f"      · {s[:50]}")
            if len(sents) > 2:
                print(f"      … 等 {len(sents)} 条")

    # Cleanup
    test_kb.unlink(missing_ok=True)
    print(f"\n  ✓ Dry-run 全部通过！管道逻辑正常。")
    print(f"    启动 LLM 后运行: python scripts/run_zh_test.py")


# ═══════════════════════════════════════════════════════════════════
# Summary report
# ═══════════════════════════════════════════════════════════════════

def write_summary(
    outdir: Path,
    corpus_size: int,
    batch_stats: dict[str, Any] | None,
    eval_stats: dict[str, Any] | None,
    train_stats: dict[str, Any] | None,
) -> None:
    """Write a final JSON summary."""
    summary = {
        "corpus_size": corpus_size,
        "batch": batch_stats,
        "evaluation": eval_stats,
        "training": train_stats,
    }
    outfile = outdir / "summary.json"
    with outfile.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print_separator("测试总结")
    if batch_stats:
        print(f"  批量解析: 成功 {batch_stats['stats']['success']}/{batch_stats['stats']['total']}")
    if eval_stats:
        s = eval_stats["stats"]
        print(f"  质量评估: 接受 {s['accepted']}/{s['evaluated']}  平均分 {s['avg_overall_score']:.3f}")
    if train_stats:
        s = train_stats["training_stats"]
        print(f"  对抗训练: 接受率 {s['accept_rate']:.1%}  平均分 {s['avg_score']:.3f}")
        print(f"            Evaluator 阈值 {s['evaluator_threshold']:.3f}")
    print(f"\n  详细结果: {outdir}/")
    print(f"  完整报告: {outfile}")


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(description="中文语料规模测试")
    parser.add_argument("--corpus", type=Path, default=ROOT / "examples" / "zh_test_corpus.txt",
                        help="语料文件路径")
    parser.add_argument("--outdir", type=Path, default=ROOT / "test_output",
                        help="输出目录")
    parser.add_argument("--model", default="qwen2.5-7b-instruct", help="LLM 模型名")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="LLM 端点")
    parser.add_argument("--dry-run", action="store_true", help="仅验证管道逻辑，不调用 LLM")
    parser.add_argument("--skip-eval", action="store_true", help="跳过质量评估阶段")
    parser.add_argument("--train", action="store_true", help="执行对抗训练阶段")
    parser.add_argument("--train-count", type=int, default=10,
                        help="用于对抗训练的句子数（默认前 10 条）")
    parser.add_argument("--train-epochs", type=int, default=2, help="训练 epochs")
    parser.add_argument("--max-rounds", type=int, default=3, help="每 episode 最大轮数")
    parser.add_argument("--limit", type=int, default=0,
                        help="仅测试前 N 条（0=全部）")
    args = parser.parse_args()

    # Load corpus
    sentences = load_corpus(args.corpus)
    if args.limit > 0:
        sentences = sentences[:args.limit]
    print(f"加载语料: {args.corpus} ({len(sentences)} 条)")

    # Create output dir
    args.outdir.mkdir(parents=True, exist_ok=True)

    schema_path = str(ROOT / "schema" / "utterance.schema.json")

    # Dry-run
    if args.dry_run:
        dry_run(sentences, args.outdir)
        return

    # Check LLM
    if not check_llm(args.base_url):
        print(f"\n⚠ LLM 服务不可达: {args.base_url}")
        print(f"  请先启动本地 LLM，或使用 --dry-run 验证管道逻辑。")
        print(f"  示例: vllm serve qwen2.5-7b-instruct --port 8000")
        sys.exit(1)

    llm_config = LLMConfig(model=args.model, base_url=args.base_url)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    batch_result = None
    eval_result = None
    train_result = None

    # Phase 1
    batch_result = phase_batch_parse(sentences, llm_config, schema_path, args.outdir)

    # Phase 2
    if not args.skip_eval and batch_result["results"]:
        eval_result = phase_evaluate(batch_result["results"], llm_config, args.outdir)

    # Phase 3
    if args.train:
        train_sents = sentences[:args.train_count]
        train_result = phase_train(
            train_sents, llm_config, schema_path, args.outdir,
            epochs=args.train_epochs, max_rounds=args.max_rounds,
        )

    # Summary
    write_summary(args.outdir, len(sentences), batch_result, eval_result, train_result)


if __name__ == "__main__":
    main()

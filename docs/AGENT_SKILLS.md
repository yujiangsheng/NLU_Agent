# AGENT_SKILLS

本文档只描述**当前代码中真实存在**的能力与边界。

## 1. 组件与职责

- `SemanticParsingAgent`（`src/nlu_ir/agent.py`）
  - 输入自然语言
  - 输出标准化后的语义 IR JSON
  - 4 步管线：缓存命中 → LLM 抽取 → 检索增强重试 → 修复回合

- `EvalAgent`（`src/nlu_ir/eval_agent.py`）
  - 对 IR 做 8 维评分
  - 输出问题列表（含严重程度、路径、建议）与 accept 决策

- `GeneratorAgent`（`src/nlu_ir/generator.py`）
  - 输入 IR
  - 输出自然语言句子（zh/en）
  - 可选 round-trip 等价性检查

- `RoundTripEvaluator`（`src/nlu_ir/roundtrip.py`）
  - 执行原句 → IR → 生成句 → 差异分析
  - 支持批量统计与低相似度项聚合

- `AdversarialLoop`（`src/nlu_ir/rl_framework.py`）
  - Parser 与 Evaluator 的多轮对抗训练
  - 维护经验缓冲与 episode 日志

## 2. Parser Agent 真实工作流

1. 精确缓存：`knowledge.lookup_exact(text)`
2. 直接抽取：`build_user_prompt` + LLM
3. 检索增强：`RetrievalManager.retrieve(text)` 后 `build_augmented_prompt`
4. 修复回合：失败时 `build_repair_prompt` 重试
5. 成功样本写入知识库（按 `metadata.confidence` 与阈值控制）

## 3. Retrieval 级联

`src/nlu_ir/retrieval.py` 中顺序固定为：

1. 本地知识库（exact + n-gram 相似）
2. Web Search（`serpapi` / `bing` / `custom`）
3. RAG API

任一层返回结果后即停止后续层。

## 4. EvalAgent 评分维度

当前固定 8 维：

- `structural_completeness`
- `semantic_accuracy`
- `role_correctness`
- `modality_epistemics`
- `link_coherence`
- `entity_consistency`
- `coverage`
- `conciseness`

`accept` 会被 `effective_threshold`（随 episode 增长）二次约束。

## 5. RL 对抗循环

每个 episode：

- Parser 生成 IR
- Evaluator 评估
- 若 reject 且轮次未到上限：调用 LLM 按反馈修订 IR
- 记录 parser/evaluator 双方经验
- 写入 `episode_log_path`

默认经验路径（与代码一致）：

- `data/rl_parser_experience.jsonl`
- `data/rl_evaluator_experience.jsonl`
- `data/rl_episodes.jsonl`

## 6. Generator 能力边界

- 支持目标语言：`zh` / `en` / `auto`
- 支持风格：`default` / `formal` / `colloquial` / `literary`
- 输出是单句文本；不会自动生成多段解释
- round-trip 校验依赖 LLM 返回 JSON，可失败并回退到错误说明

## 7. Round-trip 分析内容

- 表层指标：字符/词元 overlap、长度比、编辑距离
- 深层分析（可关闭）：等价性、相似度、差异类型、阶段归因（parse/generate/both）
- 批量输出：详情 JSONL + 聚合报告 JSON

## 8. CLI 映射

统一入口：`scripts/nlu_cli.py`

子命令：

- `parse`
- `batch`
- `normalize`
- `evaluate`
- `train`
- `generate`
- `roundtrip`
- `roundtrip-eval`

## 9. 已知边界

- 解析/评估/生成质量受底层 LLM 能力影响
- 搜索/RAG 回退依赖外部 API 可用性
- 知识库相似检索是字符 n-gram，不是向量语义检索

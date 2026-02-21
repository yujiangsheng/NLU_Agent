# NLU Agent Semantic IR

通用自然语言语义中间表示（IR）系统，核心骨架为：**谓词-论元-修饰-语气**。

作者：**Jiangsheng Yu**

## 功能概览

- 语义解析：自然语言 → 统一 JSON IR
- 标准化与校验：规范字段、可选 JSON Schema 验证
- 知识积累：解析成功结果写入本地 JSONL 知识库
- 检索增强：知识库 → 搜索引擎 → RAG API 三级回退
- 质量评估：8 维度 EvalAgent 打分与问题诊断
- 对抗训练：Parser vs Evaluator 多轮博弈
- 文本生成：IR → 中文/英文自然语言
- Round-trip 评测：原句 → IR → 生成句 → 语义差异分析

## 项目结构

- `schema/utterance.schema.json`：IR Schema（Draft 2020-12）
- `src/nlu_ir/`：核心库代码
  - `agent.py`：解析智能体
  - `eval_agent.py`：评估智能体
  - `generator.py`：生成智能体
  - `roundtrip.py`：round-trip 评测器
  - `rl_framework.py`：对抗训练循环
  - `knowledge_store.py`：知识库
  - `retrieval.py`：检索级联
  - `normalizer.py`：标准化与校验
  - `llm_client.py`：OpenAI 兼容客户端
  - `prompts.py`：提示词与 JSON 提取
- `scripts/nlu_cli.py`：统一 CLI
- `scripts/run_zh_test.py`：中文语料测试脚本
- `scripts/run_roundtrip_eval.py`：批量 round-trip 脚本
- `examples/`：输入样例

## 环境要求

- Python 3.10+
- 可选：`jsonschema`（当你启用 schema 校验时需要）
- 本地或远程 OpenAI 兼容接口（默认 `http://127.0.0.1:8000/v1`）

## 安装

```bash
pip install -e .
# 如果需要 schema 校验能力
pip install -e .[validation]
```

## 统一 CLI

```bash
python scripts/nlu_cli.py -h
```

当前子命令（与代码一致）：

- `parse`
- `batch`
- `normalize`
- `evaluate`
- `train`
- `generate`
- `roundtrip`
- `roundtrip-eval`

---

### 1) parse（单句解析）

```bash
python scripts/nlu_cli.py parse "如果明天下雨，我就不去学校。" \
  --language zh \
  --model qwen2.5-7b-instruct \
  --base-url http://127.0.0.1:8000/v1
```

### 2) batch（批量解析）

```bash
python scripts/nlu_cli.py batch examples/zh_test_corpus.txt data/parsed.jsonl \
  --language zh \
  --continue-on-error
```

`batch` 支持：
- `.txt`：每行一条文本
- `.jsonl`：默认读取 `text` / `language` 字段（可通过 `--text-key`、`--language-key` 覆盖）

### 3) normalize（已有 JSON 归一化）

```bash
python scripts/nlu_cli.py normalize examples/utterances.json test_output/normalized.json
```

### 4) evaluate（评估单条 IR）

```bash
python scripts/nlu_cli.py evaluate "如果明天下雨，我就不去学校。" test_output/normalized.json \
  --language zh
```

### 5) train（对抗训练）

```bash
python scripts/nlu_cli.py train examples/zh_test_corpus.txt \
  --epochs 1 \
  --max-rounds 3 \
  --accept-threshold 0.7
```

### 6) generate（IR 转文本）

```bash
python scripts/nlu_cli.py generate examples/utterances.json \
  --language zh \
  --style default
```

双语生成：

```bash
python scripts/nlu_cli.py generate examples/utterances.json --bilingual
```

### 7) roundtrip（单句闭环）

```bash
python scripts/nlu_cli.py roundtrip "如果明天下雨，我就不去学校。" \
  --language zh \
  --style default
```

### 8) roundtrip-eval（批量闭环评测）

```bash
python scripts/nlu_cli.py roundtrip-eval examples/zh_test_corpus.txt \
  --language zh \
  --output-dir data/roundtrip_results
```

## 环境变量（可选）

LLM 配置（`LLMConfig.from_env`）：

- `NLU_LLM_MODEL`
- `NLU_LLM_BASE_URL`
- `NLU_LLM_API_KEY`
- `NLU_LLM_TEMPERATURE`
- `NLU_LLM_MAX_TOKENS`

检索配置（`RetrievalConfig.from_env`）：

- `NLU_KNOWLEDGE_PATH`
- `NLU_SEARCH_ENABLED`
- `NLU_SEARCH_API_URL`
- `NLU_SEARCH_API_KEY`
- `NLU_SEARCH_ENGINE`
- `NLU_RAG_ENABLED`
- `NLU_RAG_API_URL`
- `NLU_RAG_API_KEY`
- `NLU_RAG_COLLECTION`

## 许可证

本项目采用 [MIT License](LICENSE)。

"""nlu_ir — 通用自然语言语义中间表示（IR）工具包。

提供从自然语言到谓词-论元结构化 JSON IR 的解析、评估、生成与
round-trip 质量保障的完整管线。
"""

__version__ = "0.1.0"

from .agent import SemanticAgentConfig, SemanticParsingAgent
from .eval_agent import EvalAgent, EvalAgentConfig, EvalReport
from .generator import GenerationResult, GeneratorAgent, GeneratorConfig
from .knowledge_store import KnowledgeStore
from .llm_client import LLMConfig, OpenAICompatibleClient
from .normalizer import compact_payload, normalize_document, normalize_utterance
from .retrieval import RetrievalConfig, RetrievalManager
from .rl_framework import AdversarialLoop, Episode, RLConfig
from .roundtrip import (
    BatchRoundTripReport,
    RoundTripConfig,
    RoundTripEvaluator,
    RoundTripResult,
    compute_surface_diff,
)

__all__ = [
    "normalize_utterance",
    "normalize_document",
    "compact_payload",
    "LLMConfig",
    "OpenAICompatibleClient",
    "SemanticAgentConfig",
    "SemanticParsingAgent",
    "EvalAgent",
    "EvalAgentConfig",
    "EvalReport",
    "GeneratorAgent",
    "GeneratorConfig",
    "GenerationResult",
    "KnowledgeStore",
    "RetrievalConfig",
    "RetrievalManager",
    "AdversarialLoop",
    "Episode",
    "RLConfig",
    "RoundTripConfig",
    "RoundTripEvaluator",
    "RoundTripResult",
    "BatchRoundTripReport",
    "compute_surface_diff",
]
"""nlu_ir — 通用自然语言语义中间表示（IR）工具包。

提供从自然语言到谓词–论元结构化 JSON IR 的解析、评估、生成与
round-trip 质量保障的完整管线。

核心模块
--------
- **agent**          : 4 步语义解析智能体（缓存→LLM→检索增强→修复）
- **eval_agent**     : 8 维质量评估智能体
- **generator**      : IR → 自然语言生成
- **roundtrip**      : 解析→生成→差异分析的 round-trip 评估
- **rl_framework**   : Parser vs Evaluator 对抗训练
- **llm_client**     : OpenAI 兼容 LLM HTTP 客户端（纯 stdlib）
- **normalizer**     : IR 标准化、压缩、JSON Schema 校验
- **prompts**        : 提示词模板与 JSON 提取
- **knowledge_store**: 追加式 JSONL 知识库
- **retrieval**      : 三级检索级联（知识库→搜索引擎→RAG）
"""

__version__ = "0.1.0"

# ── 公共导出 ────────────────────────────────────────────────────────

from .agent import SemanticAgentConfig, SemanticParsingAgent
from .eval_agent import EvalAgent, EvalAgentConfig, EvalReport
from .generator import GenerationResult, GeneratorAgent, GeneratorConfig
from .knowledge_store import KnowledgeStore
from .llm_client import LLMConfig, OpenAICompatibleClient
from .normalizer import compact_payload, normalize_document, normalize_utterance
from .retrieval import RetrievalConfig, RetrievalManager
from .rl_framework import AdversarialLoop, Episode, RLConfig
from .roundtrip import (
    BatchRoundTripReport,
    RoundTripConfig,
    RoundTripEvaluator,
    RoundTripResult,
    compute_surface_diff,
)

__all__ = [
    # normalizer
    "normalize_utterance",
    "normalize_document",
    "compact_payload",
    # llm_client
    "LLMConfig",
    "OpenAICompatibleClient",
    # agent
    "SemanticAgentConfig",
    "SemanticParsingAgent",
    # eval_agent
    "EvalAgent",
    "EvalAgentConfig",
    "EvalReport",
    # generator
    "GeneratorAgent",
    "GeneratorConfig",
    "GenerationResult",
    # knowledge_store
    "KnowledgeStore",
    # retrieval
    "RetrievalConfig",
    "RetrievalManager",
    # rl_framework
    "AdversarialLoop",
    "Episode",
    "RLConfig",
    # roundtrip
    "RoundTripConfig",
    "RoundTripEvaluator",
    "RoundTripResult",
    "BatchRoundTripReport",
    "compute_surface_diff",
]

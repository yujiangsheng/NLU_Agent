"""OpenAI-compatible LLM HTTP 客户端（纯 stdlib，零外部依赖）。

通过 ``urllib`` 调用任何 OpenAI Chat Completions 兼容端点，
默认指向本地 ``qwen2.5-7b-instruct`` (vLLM / llama.cpp 等)。

配置优先级: 构造参数 > 环境变量 > 硬编码默认值。

环境变量
==========================  ==================================  ================
变量名                       说明                                默认值
==========================  ==================================  ================
``NLU_LLM_MODEL``           模型名                              qwen2.5-7b-instruct
``NLU_LLM_BASE_URL``        端点 base URL                       http://127.0.0.1:8000/v1
``NLU_LLM_API_KEY``         Bearer token（可选）                 None
``NLU_LLM_TEMPERATURE``     采样温度                             0.1
``NLU_LLM_MAX_TOKENS``      最大生成 token 数                    1400
==========================  ==================================  ================
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class LLMConfig:
    """LLM 连接与推理参数。

    Attributes:
        model:       模型标识（对应 ``/v1/chat/completions`` 的 ``model`` 字段）。
        base_url:    端点根 URL，需包含 ``/v1``。
        api_key:     可选的 Bearer token。
        temperature: 采样温度，越低越确定。
        max_tokens:  单次请求最大生成 token 数。
    """

    model: str = "qwen2.5-7b-instruct"
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str | None = None
    temperature: float = 0.1
    max_tokens: int = 1400

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """从环境变量创建配置，缺失变量使用默认值。"""
        return cls(
            model=os.getenv("NLU_LLM_MODEL", "qwen2.5-7b-instruct"),
            base_url=os.getenv("NLU_LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
            api_key=os.getenv("NLU_LLM_API_KEY"),
            temperature=float(os.getenv("NLU_LLM_TEMPERATURE", "0.1")),
            max_tokens=int(os.getenv("NLU_LLM_MAX_TOKENS", "1400")),
        )


class OpenAICompatibleClient:
    """轻量级 OpenAI Chat Completions 客户端（仅依赖 stdlib）。

    Example::

        client = OpenAICompatibleClient(LLMConfig(model="qwen2.5-7b-instruct"))
        reply = client.chat([{"role": "user", "content": "你好"}])
    """

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig.from_env()

    def chat(self, messages: list[dict[str, str]], response_format: dict[str, str] | None = None) -> str:
        """发送聊天消息并返回助手回复文本。

        Args:
            messages:        消息列表，每条含 ``role`` 和 ``content``。
            response_format: 可选的 ``{"type": "json_object"}`` 以强制 JSON 输出。

        Returns:
            助手回复的文本内容。

        Raises:
            RuntimeError: HTTP 错误、连接失败或返回内容为空。
        """
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if response_format:
            payload["response_format"] = response_format

        url = self.config.base_url.rstrip("/") + "/chat/completions"
        data = json.dumps(payload).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        request = urllib.request.Request(url=url, data=data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"LLM HTTP error {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Unable to reach local LLM endpoint: {self.config.base_url}"
            ) from exc

        parsed = json.loads(raw)
        choices = parsed.get("choices") or []
        if not choices:
            raise RuntimeError("LLM response has no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("LLM response content is empty")
        return content

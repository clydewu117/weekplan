"""Thin client for DeepSeek's OpenAI-compatible chat API (any OpenAI-compatible endpoint works)."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class ChatTurn:
    content: str
    tool_calls: list[ToolCall]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    reasoning: str | None = None
    extra: dict = field(default_factory=dict)

    def as_message(self) -> dict:
        msg: dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        if self.reasoning:
            msg["reasoning_content"] = self.reasoning
        return msg


class LLMClient:
    def __init__(self, model: str | None = None, api_key: str | None = None, base_url: str | None = None,
                 temperature: float | None = None, timeout: float = 120.0, max_tokens: int = 2048):
        from openai import OpenAI

        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("Set DEEPSEEK_API_KEY (or pass api_key) to use the LLM systems.")
        self.model = model or os.environ.get("WEEKPLAN_MODEL", DEFAULT_MODEL)
        self.temperature = float(temperature if temperature is not None else os.environ.get("WEEKPLAN_TEMPERATURE", 0.7))
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=key, base_url=base_url or os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL),
                             timeout=timeout, max_retries=4)

    def chat(self, messages: list[dict], tools: list[dict]) -> ChatTurn:
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, tool_choice="auto",
            temperature=self.temperature, max_tokens=self.max_tokens,
        )
        dt = time.perf_counter() - t0
        m = r.choices[0].message
        calls = [ToolCall(c.id, c.function.name, c.function.arguments or "{}") for c in (m.tool_calls or [])]
        u = r.usage
        return ChatTurn(
            content=m.content or "",
            tool_calls=calls,
            prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(u, "completion_tokens", 0) or 0,
            latency_s=dt,
            reasoning=getattr(m, "reasoning_content", None),
        )

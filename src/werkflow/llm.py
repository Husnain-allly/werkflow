"""Minimal LLM client. Local Ollama for now; same interface for API providers later."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


@dataclass
class LLMResult:
    data: dict
    prompt_tokens: int
    output_tokens: int
    seconds: float


class OllamaLLM:
    def __init__(
        self,
        model: str = "qwen3:4b-instruct",
        num_ctx: int = 8192,
        temperature: float = 0.0,
        max_output_tokens: int = 512,
        timeout_s: int = 180,
    ):
        self.model = model
        self.timeout_s = timeout_s
        # num_predict caps the reply length: without it a small model can loop forever.
        self.options = {
            "num_ctx": num_ctx,
            "temperature": temperature,
            "seed": 42,
            "num_predict": max_output_tokens,
        }

    def _chat(self, system: str, user: str, schema: dict | None) -> tuple[dict, float]:
        t0 = time.perf_counter()
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "think": False,  # qwen3: skip the long hidden reasoning, answer directly
            "stream": False,
            "options": self.options,
        }
        if schema is not None:
            payload["format"] = schema
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=self.timeout_s)
        r.raise_for_status()
        return r.json(), time.perf_counter() - t0

    def chat_text(self, system: str, user: str) -> LLMResult:
        """Plain-text chat; data = {"text": reply}."""
        body, seconds = self._chat(system, user, None)
        return LLMResult(
            data={"text": body["message"]["content"]},
            prompt_tokens=body.get("prompt_eval_count", 0),
            output_tokens=body.get("eval_count", 0),
            seconds=seconds,
        )

    def chat_json(self, system: str, user: str, schema: dict) -> LLMResult:
        """Chat with structured output: the reply is forced to match `schema`."""
        body, seconds = self._chat(system, user, schema)
        try:
            data = json.loads(body["message"]["content"])
        except json.JSONDecodeError:
            data = {}
        return LLMResult(
            data=data,
            prompt_tokens=body.get("prompt_eval_count", 0),
            output_tokens=body.get("eval_count", 0),
            seconds=seconds,
        )

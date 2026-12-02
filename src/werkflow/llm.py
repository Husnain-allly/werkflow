"""Minimal LLM clients with one interface: local Ollama, or any OpenAI-compatible API (Groq)."""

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


class OpenAICompatLLM:
    """OpenAI-compatible chat API (Groq by default). Same interface as OllamaLLM.

    Retries on 429/5xx, honouring Retry-After, so free-tier rate limits slow a batch run
    down instead of failing it.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.groq.com/openai/v1",
        temperature: float = 0.0,
        max_output_tokens: int = 512,
        timeout_s: int = 60,
        max_retries: int = 4,
        max_wait_s: float = 30.0,
    ):
        if not api_key:
            raise ValueError("an API key is required")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.max_wait_s = max_wait_s

    def _chat(self, system: str, user: str, json_mode: bool) -> tuple[dict, float]:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "seed": 42,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            r = requests.post(f"{self.base_url}/chat/completions", json=payload, headers=self.headers, timeout=self.timeout_s)
            if r.status_code in (429, 500, 502, 503) and attempt < self.max_retries:
                try:
                    wait = float(r.headers.get("retry-after", 2 ** attempt))
                except ValueError:
                    wait = 2.0**attempt
                time.sleep(min(wait, self.max_wait_s))
                continue
            r.raise_for_status()
            return r.json(), time.perf_counter() - t0
        r.raise_for_status()  # unreachable in practice
        return {}, time.perf_counter() - t0

    @staticmethod
    def _usage(body: dict) -> tuple[int, int]:
        u = body.get("usage") or {}
        return u.get("prompt_tokens", 0), u.get("completion_tokens", 0)

    def chat_text(self, system: str, user: str) -> LLMResult:
        body, seconds = self._chat(system, user, json_mode=False)
        p, o = self._usage(body)
        return LLMResult({"text": body["choices"][0]["message"]["content"] or ""}, p, o, seconds)

    def chat_json(self, system: str, user: str, schema: dict) -> LLMResult:
        body, seconds = self._chat(system + "\nReply with JSON only.", user, json_mode=True)
        p, o = self._usage(body)
        try:
            data = json.loads(body["choices"][0]["message"]["content"])
        except (json.JSONDecodeError, TypeError):
            data = {}
        return LLMResult(data, p, o, seconds)


def make_llm():
    """LLM from the environment. WERKFLOW_LLM=ollama (default) or groq; WERKFLOW_LLM_MODEL overrides the model."""
    provider = os.environ.get("WERKFLOW_LLM", "ollama").lower()
    model = os.environ.get("WERKFLOW_LLM_MODEL")
    if provider == "groq":
        return OpenAICompatLLM(model or "llama-3.3-70b-versatile", os.environ.get("GROQ_API_KEY", ""))
    if provider == "ollama":
        return OllamaLLM(model or "qwen3:4b-instruct")
    raise ValueError(f"unknown WERKFLOW_LLM: {provider}")

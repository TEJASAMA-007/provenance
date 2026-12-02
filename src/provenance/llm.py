"""Step 5: talk to an LLM.

Almost every provider now speaks the same "OpenAI-compatible" chat API, so one
small client covers all of them. Pick a provider with env vars:

    PROVENANCE_LLM=groq     GROQ_API_KEY=...      (free tier, very fast)
    PROVENANCE_LLM=gemini   GEMINI_API_KEY=...    (free tier)
    PROVENANCE_LLM=ollama                         (runs on your laptop, no key)
    PROVENANCE_LLM=vercel   AI_GATEWAY_API_KEY=...  (Vercel AI Gateway; on a Vercel
                            deployment it signs in with the deployment's OIDC token)

Override the model with PROVENANCE_LLM_MODEL, or point at any other compatible
server with PROVENANCE_LLM_BASE_URL + PROVENANCE_LLM_API_KEY.

We call the HTTP API with `requests` instead of a vendor SDK: one dependency,
and you can see exactly what goes over the wire.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol


class LLMError(Exception):
    """The provider rejected the request or kept failing."""


class LLM(Protocol):
    model: str

    def chat(self, system: str, user: str) -> str: ...


# Defaults are small, cheap models that are good at following instructions.
# Check each provider's model list if one gets retired.
PRESETS = {
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", "GROQ_API_KEY"),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-2.5-flash",
        "GEMINI_API_KEY",
    ),
    "ollama": ("http://localhost:11434/v1", "qwen3:4b", None),
    "vercel": (
        "https://ai-gateway.vercel.sh/v1",
        "google/gemini-2.5-flash-lite",
        ("AI_GATEWAY_API_KEY", "VERCEL_OIDC_TOKEN"),
    ),
}


@dataclass
class OpenAICompatibleLLM:
    base_url: str
    model: str
    api_key: str | None = None
    temperature: float = 0.0  # deterministic-ish answers make evals repeatable
    timeout: float = 60.0
    max_retries: int = 3

    def chat(self, system: str, user: str) -> str:
        import requests

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        url = self.base_url.rstrip("/") + "/chat/completions"
        for attempt in range(self.max_retries):
            resp = requests.post(url, json=body, headers=headers, timeout=self.timeout)
            # Free tiers rate-limit hard. Back off and retry on 429 / 5xx.
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = float(resp.headers.get("retry-after", 2 ** (attempt + 1)))
                time.sleep(min(wait, 30))
                continue
            if resp.status_code >= 400:
                # Include the provider's explanation; it's usually the useful part.
                raise LLMError(f"{resp.status_code} from {url}: {resp.text[:300]}")
            return resp.json()["choices"][0]["message"]["content"] or ""
        raise LLMError(f"gave up after {self.max_retries} attempts: {resp.status_code} {resp.text[:300]}")


def get_llm(provider: str | None = None, model: str | None = None, api_key: str | None = None) -> LLM:
    """`api_key` overrides the env var, e.g. a per-request OIDC token on Vercel."""
    provider = provider or os.environ.get("PROVENANCE_LLM", "ollama")
    model = model or os.environ.get("PROVENANCE_LLM_MODEL")
    if provider == "custom" or os.environ.get("PROVENANCE_LLM_BASE_URL"):
        base_url = os.environ["PROVENANCE_LLM_BASE_URL"]
        return OpenAICompatibleLLM(base_url, model or "default", os.environ.get("PROVENANCE_LLM_API_KEY"))
    if provider not in PRESETS:
        raise ValueError(f"unknown LLM provider {provider!r}; use one of {sorted(PRESETS)} or custom")
    base_url, default_model, key_vars = PRESETS[provider]
    if isinstance(key_vars, str):
        key_vars = (key_vars,)
    key_vars = key_vars or ()
    api_key = api_key or next((os.environ[v] for v in key_vars if os.environ.get(v)), None)
    if key_vars and not api_key:
        raise RuntimeError(f"set {' or '.join(key_vars)} to use {provider}")
    return OpenAICompatibleLLM(base_url, model or default_model, api_key)

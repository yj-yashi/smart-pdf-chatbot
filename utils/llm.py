"""Answer-generation backends. Retrieval is unchanged; only the last step, turning
the prompt into text, goes through one of these.

- GeminiBackend: calls Google directly with the visitor's own key.
- GatewayBackend: calls an OpenAI-compatible gateway (see yj-yashi/llm-gateway),
  which adds fallback, caching and logging.
"""
from __future__ import annotations

import requests

from utils.errors import AppError


class LLMError(AppError):
    """A readable error that is safe to show to the user."""


class GeminiBackend:
    name = "Gemini (your key)"

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite"):
        from google import genai  # imported here so tests need no Google SDK
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, prompt: str) -> str:
        try:
            r = self.client.models.generate_content(model=self.model, contents=prompt)
            text = (r.text or "").strip()
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"Gemini request failed: {type(e).__name__}") from e
        if not text:
            raise LLMError("The model returned no answer (it may have blocked the request). "
                           "Try rephrasing the question.")
        return text


class GatewayBackend:
    name = "LLM Gateway"

    def __init__(self, url: str, api_key: str | None = None, timeout: float = 90.0):
        self.url = url.rstrip("/")
        self.api_key = api_key
        # Generous timeout: a free-tier gateway can take ~1 minute to wake up.
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {"temperature": 0, "messages": [{"role": "user", "content": prompt}]}
        try:
            r = requests.post(f"{self.url}/v1/chat/completions", json=body,
                              headers=headers, timeout=self.timeout)
        except requests.Timeout as e:
            raise LLMError("The gateway took too long to respond. It may be waking up; "
                           "try again in a minute.") from e
        except requests.RequestException as e:
            raise LLMError("Could not reach the gateway.") from e
        if r.status_code == 401:
            raise LLMError("The gateway rejected the app's key.")
        if r.status_code == 429:
            raise LLMError("The gateway is rate limiting requests. Wait a moment and retry.")
        if r.status_code != 200:
            raise LLMError(f"The gateway returned an error (HTTP {r.status_code}).")
        try:
            text = (r.json()["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as e:
            raise LLMError("The gateway sent a response in an unexpected format.") from e
        if not text:
            raise LLMError("The model returned no answer. Try rephrasing the question.")
        return text

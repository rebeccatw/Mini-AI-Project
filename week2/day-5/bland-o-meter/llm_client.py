"""Thin OpenAI wrapper: one key for chat AND embeddings, with clear errors and retries."""
from __future__ import annotations

import json
import os
import time

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")


PERMANENT_ERRORS = {"AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError"}


class LLMError(Exception):
    """Raised when the LLM call fails after retries."""


class FormatError(Exception):
    """Raised when the LLM output does not match the requested format."""


class LLMClient:
    def __init__(self, model: str = DEFAULT_MODEL, retries: int = 2):
        if not os.getenv("OPENAI_API_KEY"):
            raise LLMError("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
        from openai import OpenAI

        self.client = OpenAI(timeout=120)
        self.model = model
        self.retries = retries

    def _with_retries(self, fn, what: str):
        last = None
        for attempt in range(self.retries + 1):
            try:
                return fn()
            except Exception as exc:  # network, rate limit, auth, bad model ...
                last = exc
                if type(exc).__name__ in PERMANENT_ERRORS:
                    break  # retrying won't help
                time.sleep(1.5 * (attempt + 1))
        raise LLMError(f"{what} failed: {last}")

    def chat(self, messages: list[dict], json_mode: bool = False) -> str:
        kwargs = {"model": self.model, "messages": messages}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._with_retries(lambda: self.client.chat.completions.create(**kwargs), "Chat call")
        content = resp.choices[0].message.content
        if not content:
            raise LLMError("The model returned an empty answer.")
        return content.strip()

    def chat_json(self, messages: list[dict], required_keys: list[str]) -> dict:
        """JSON call that checks the output format and retries once with a correction."""
        for attempt in range(2):
            raw = self.chat(messages, json_mode=True)
            try:
                data = json.loads(raw)
                missing = [k for k in required_keys if k not in data]
                if not missing:
                    return data
                problem = f"missing keys {missing}"
            except json.JSONDecodeError as exc:
                problem = f"invalid JSON ({exc})"
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"Your output was {problem}. Return only valid JSON with keys {required_keys}."},
            ]
        raise FormatError(f"Model output did not match the requested format: {problem}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._with_retries(
            lambda: self.client.embeddings.create(model=EMBED_MODEL, input=texts), "Embedding call"
        )
        return [d.embedding for d in resp.data]

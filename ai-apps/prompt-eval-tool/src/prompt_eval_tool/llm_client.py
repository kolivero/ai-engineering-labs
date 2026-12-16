import logging
import os

import anthropic
from openai import OpenAI, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import DEFAULT_MODEL, MODELS

logger = logging.getLogger(__name__)


class LLMClient:
    """Sends prompts to OpenAI or Anthropic, picked by the model's provider."""

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("LLM_MODEL", DEFAULT_MODEL)
        if self.model not in MODELS:
            raise ValueError(f"Unknown model: {self.model}")
        self.provider = MODELS[self.model]["provider"]

        # Only the client for this model's provider is created.
        self.anthropic_client: anthropic.Anthropic | None = None
        self.openai_client: OpenAI | None = None
        if self.provider == "anthropic":
            # The Anthropic SDK retries rate limits itself (5 attempts in total).
            self.anthropic_client = anthropic.Anthropic(max_retries=4)
        else:
            self.openai_client = OpenAI()

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(RateLimitError),
    )
    def _call_openai(
        self, client: OpenAI, messages: list[dict], temperature: float, max_tokens: int
    ):
        return client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 200,
    ) -> tuple[str, int, int]:
        """Return (text, input_tokens, output_tokens)."""
        if self.anthropic_client is not None:
            # Current Claude models reject non-default temperature, so it isn't sent.
            response = self.anthropic_client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
                system=system or anthropic.omit,
            )
            text = "".join(b.text for b in response.content if b.type == "text")
            return text, response.usage.input_tokens, response.usage.output_tokens

        assert self.openai_client is not None
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        response = self._call_openai(
            self.openai_client, messages, temperature, max_tokens
        )
        content = response.choices[0].message.content or ""
        return content, response.usage.prompt_tokens, response.usage.completion_tokens

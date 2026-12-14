import logging
import os
from collections.abc import Generator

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
        # Real usage from the last stream(), when the provider reports it.
        self.last_usage: tuple[int, int] | None = None

        if self.provider == "anthropic":
            # The Anthropic SDK retries rate limits itself (5 attempts in total).
            self.client = anthropic.Anthropic(max_retries=4)
        else:
            self.client = OpenAI()

    # --- OpenAI -----------------------------------------------------------

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(RateLimitError),
    )
    def _call(
        self,
        messages: list[dict],
        stream: bool,
        temperature: float,
        max_tokens: int,
    ):
        return self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=stream,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    # --- Public API -------------------------------------------------------

    def stream(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2_000,
    ) -> Generator[str, None, None]:
        self.last_usage = None
        messages = [{"role": "user", "content": prompt}]

        if self.provider == "anthropic":
            # Current Claude models reject non-default temperature, so it isn't sent.
            with self.client.messages.stream(
                model=self.model, max_tokens=max_tokens, messages=messages
            ) as stream:
                yield from stream.text_stream
                usage = stream.get_final_message().usage
            self.last_usage = (usage.input_tokens, usage.output_tokens)
            return

        response = self._call(
            messages, stream=True, temperature=temperature, max_tokens=max_tokens
        )
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def complete(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2_000,
    ) -> tuple[str, int, int]:
        messages = [{"role": "user", "content": prompt}]

        if self.provider == "anthropic":
            response = self.client.messages.create(
                model=self.model, max_tokens=max_tokens, messages=messages
            )
            text = "".join(b.text for b in response.content if b.type == "text")
            return text, response.usage.input_tokens, response.usage.output_tokens

        response = self._call(
            messages, stream=False, temperature=temperature, max_tokens=max_tokens
        )
        content = response.choices[0].message.content
        return content, response.usage.prompt_tokens, response.usage.completion_tokens

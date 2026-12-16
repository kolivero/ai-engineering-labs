from types import SimpleNamespace

import pytest
from prompt_eval_tool import llm_client
from prompt_eval_tool.config import DEFAULT_MODEL


def test_default_model_is_claude_haiku():
    assert DEFAULT_MODEL == "claude-haiku-5-5"


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        llm_client.LLMClient("nope")


def test_anthropic_sends_system_prompt_and_returns_usage(monkeypatch):
    seen = {}

    class FakeAnthropic:
        def __init__(self, **kwargs):
            self.messages = self

        def create(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="positive")],
                usage=SimpleNamespace(input_tokens=5, output_tokens=2),
            )

    monkeypatch.setattr(llm_client.anthropic, "Anthropic", FakeAnthropic)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    text, in_tok, out_tok = llm_client.LLMClient().complete("hi", system="Be brief")

    assert (text, in_tok, out_tok) == ("positive", 5, 2)
    assert seen["model"] == "claude-haiku-5-5"
    assert seen["system"] == "Be brief"
    assert "temperature" not in seen


def test_openai_prepends_system_message(monkeypatch):
    seen = {}

    class FakeOpenAI:
        def __init__(self):
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            seen.update(kwargs)
            message = SimpleNamespace(content="negative")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)],
                usage=SimpleNamespace(prompt_tokens=7, completion_tokens=1),
            )

    monkeypatch.setattr(llm_client, "OpenAI", FakeOpenAI)

    text, in_tok, out_tok = llm_client.LLMClient("gpt-4o-mini").complete(
        "hi", system="Be brief"
    )

    assert (text, in_tok, out_tok) == ("negative", 7, 1)
    assert seen["messages"][0] == {"role": "system", "content": "Be brief"}
    assert seen["temperature"] == 0.3

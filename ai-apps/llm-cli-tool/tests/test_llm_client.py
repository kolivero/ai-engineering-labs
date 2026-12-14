from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from llm_cli_tool import llm_client
from llm_cli_tool.llm_client import LLMClient
from openai import RateLimitError
from tenacity import RetryError


@pytest.fixture
def openai_mock(monkeypatch):
    """Replace the OpenAI SDK client so no network calls or API key are needed."""
    instance = MagicMock()
    monkeypatch.setattr(llm_client, "OpenAI", lambda: instance)
    return instance


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    monkeypatch.setattr(LLMClient._call.retry, "sleep", lambda seconds: None)


def chunk(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=content))]
    )


def rate_limit_error():
    # Skip the SDK constructor, which needs a real HTTP response object.
    err = RateLimitError.__new__(RateLimitError)
    Exception.__init__(err, "rate limited")
    return err


@pytest.fixture
def anthropic_mock(monkeypatch):
    """Replace the Anthropic SDK client so no network calls or API key are needed."""
    instance = MagicMock()
    created = {}

    def factory(**kwargs):
        created.update(kwargs)
        return instance

    monkeypatch.setattr(llm_client.anthropic, "Anthropic", factory)
    instance.created_with = created
    return instance


def claude_message(*blocks, input_tokens=7, output_tokens=3):
    return SimpleNamespace(
        content=list(blocks),
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        LLMClient("not-a-model")


def test_openai_model_uses_openai_client(openai_mock, anthropic_mock):
    client = LLMClient("gpt-4o")
    assert client.provider == "openai"
    assert client.client is openai_mock


def test_claude_model_uses_anthropic_client(openai_mock, anthropic_mock):
    client = LLMClient("claude-haiku-5-5")
    assert client.provider == "anthropic"
    assert client.client is anthropic_mock
    assert anthropic_mock.created_with == {"max_retries": 4}


def test_claude_complete_joins_text_and_skips_other_blocks(anthropic_mock):
    anthropic_mock.messages.create.return_value = claude_message(
        SimpleNamespace(type="thinking", thinking=""),
        text_block("Hello "),
        text_block("there"),
    )

    result = LLMClient("claude-sonnet-5-5").complete("Hi", max_tokens=50)

    assert result == ("Hello there", 7, 3)
    anthropic_mock.messages.create.assert_called_once_with(
        model="claude-sonnet-5-5",
        max_tokens=50,
        messages=[{"role": "user", "content": "Hi"}],
    )


def test_claude_does_not_send_temperature(anthropic_mock):
    anthropic_mock.messages.create.return_value = claude_message(text_block("ok"))

    LLMClient("claude-haiku-5-5").complete("Hi", temperature=0.2)

    assert "temperature" not in anthropic_mock.messages.create.call_args.kwargs


def test_claude_stream_yields_text_and_records_usage(anthropic_mock):
    stream = MagicMock()
    stream.text_stream = iter(["Hel", "lo"])
    stream.get_final_message.return_value = claude_message(
        input_tokens=12, output_tokens=4
    )
    anthropic_mock.messages.stream.return_value.__enter__.return_value = stream

    client = LLMClient("claude-haiku-5-5")
    tokens = list(client.stream("Hi", max_tokens=99))

    assert tokens == ["Hel", "lo"]
    assert client.last_usage == (12, 4)
    anthropic_mock.messages.stream.assert_called_once_with(
        model="claude-haiku-5-5",
        max_tokens=99,
        messages=[{"role": "user", "content": "Hi"}],
    )


def test_model_from_argument(openai_mock):
    assert LLMClient("gpt-4o").model == "gpt-4o"


def test_model_from_env(openai_mock, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    assert LLMClient().model == "gpt-4o"


def test_model_default(openai_mock, monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert LLMClient().model == "gpt-4o-mini"


def test_openai_complete_returns_text_and_usage(openai_mock):
    openai_mock.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Hi!"))],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2),
    )

    result = LLMClient("gpt-4o").complete("Hello", temperature=0.2, max_tokens=50)

    assert result == ("Hi!", 5, 2)
    openai_mock.chat.completions.create.assert_called_once_with(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
        temperature=0.2,
        max_tokens=50,
    )


def test_openai_stream_yields_content_and_skips_empty_chunks(openai_mock):
    openai_mock.chat.completions.create.return_value = iter(
        [chunk("Hel"), chunk(None), chunk("lo"), chunk(""), SimpleNamespace(choices=[])]
    )

    client = LLMClient("gpt-4o")
    tokens = list(client.stream("Hi"))

    assert tokens == ["Hel", "lo"]
    assert client.last_usage is None
    assert openai_mock.chat.completions.create.call_args.kwargs["stream"] is True


def test_retries_on_rate_limit(openai_mock):
    ok = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
    )
    openai_mock.chat.completions.create.side_effect = [rate_limit_error(), ok]

    assert LLMClient("gpt-4o").complete("Hi")[0] == "ok"
    assert openai_mock.chat.completions.create.call_count == 2


def test_gives_up_after_five_rate_limits(openai_mock):
    openai_mock.chat.completions.create.side_effect = rate_limit_error()

    with pytest.raises(RetryError):
        LLMClient("gpt-4o").complete("Hi")
    assert openai_mock.chat.completions.create.call_count == 5


def test_does_not_retry_other_errors(openai_mock):
    openai_mock.chat.completions.create.side_effect = ValueError("boom")

    with pytest.raises(ValueError):
        LLMClient("gpt-4o").complete("Hi")
    assert openai_mock.chat.completions.create.call_count == 1

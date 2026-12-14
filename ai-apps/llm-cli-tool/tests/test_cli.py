import json

import pytest
from click.testing import CliRunner
from llm_cli_tool import cli


class FakeClient:
    last_usage = None

    def __init__(self, model):
        self.model = model

    def stream(self, prompt, temperature, max_tokens):
        yield from ["Hello", " ", "world"]

    def complete(self, prompt, temperature, max_tokens):
        return "Hello world", 10, 20


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr(cli, "LLMClient", FakeClient)
    # One "token" per character keeps counts predictable and offline.
    monkeypatch.setattr(cli, "count_tokens", lambda text, model: len(text))
    return CliRunner()


def parse_json(output):
    return json.loads(output[output.index("{") :])


def test_streaming_output(runner):
    result = runner.invoke(cli.main, ["Hi there"])

    assert result.exit_code == 0, result.output
    assert "Using model: gpt-4o-mini" in result.output
    assert "Input tokens: 8" in result.output
    assert "Hello world" in result.output
    assert "Output tokens: 11" in result.output
    assert "Total tokens:  19" in result.output


def test_streaming_prefers_provider_usage(runner, monkeypatch):
    class WithUsage(FakeClient):
        def stream(self, prompt, temperature, max_tokens):
            yield from super().stream(prompt, temperature, max_tokens)
            self.last_usage = (40, 50)

    monkeypatch.setattr(cli, "LLMClient", WithUsage)
    result = runner.invoke(cli.main, ["Hi", "--model", "claude-haiku-5-5"])

    assert result.exit_code == 0, result.output
    assert "Output tokens: 50" in result.output
    assert "Total tokens:  90" in result.output


def test_no_stream_uses_reported_usage(runner):
    result = runner.invoke(cli.main, ["Hi", "--no-stream"])

    assert result.exit_code == 0, result.output
    assert "Output tokens: 20" in result.output
    assert "Total tokens:  30" in result.output


def test_json_output(runner):
    result = runner.invoke(
        cli.main, ["Hi", "--no-stream", "--json-output", "--model", "gpt-4o"]
    )

    data = parse_json(result.output)
    assert data["model"] == "gpt-4o"
    assert data["input_tokens"] == 10
    assert data["output_tokens"] == 20
    assert data["response"] == "Hello world"
    assert data["cost_usd"] == pytest.approx(10 * 0.0000025 + 20 * 0.00001)
    assert data["latency_sec"] >= 0


def test_options_passed_to_client(runner, monkeypatch):
    calls = {}

    class Recorder(FakeClient):
        def complete(self, prompt, temperature, max_tokens):
            calls.update(prompt=prompt, temperature=temperature, max_tokens=max_tokens)
            return super().complete(prompt, temperature, max_tokens)

    monkeypatch.setattr(cli, "LLMClient", Recorder)
    result = runner.invoke(
        cli.main, ["Hi", "--no-stream", "--temperature", "0.1", "--max-tokens", "99"]
    )

    assert result.exit_code == 0, result.output
    assert calls == {"prompt": "Hi", "temperature": 0.1, "max_tokens": 99}


def test_rejects_unknown_model(runner):
    result = runner.invoke(cli.main, ["Hi", "--model", "not-a-model"])

    assert result.exit_code != 0
    assert "Invalid value for '--model'" in result.output


def test_requires_prompt(runner):
    result = runner.invoke(cli.main, [])

    assert result.exit_code != 0
    assert "Missing argument 'PROMPT'" in result.output

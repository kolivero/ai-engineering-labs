# llm-cli-tool

A command-line tool that sends a prompt to an LLM (OpenAI or Anthropic), streams the response, and reports latency, token usage, and cost.

## Setup

```bash
cd ai-apps/llm-cli-tool
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env     # then add your API keys
```

`.env` is git-ignored. Only the key for the provider you use is needed:

| Variable | Needed for |
|---|---|
| `OPENAI_API_KEY` | `gpt-*` models |
| `ANTHROPIC_API_KEY` | `claude-*` models (or run `ant auth login`) |
| `LLM_MODEL` | Optional default model for `LLMClient` |

## Run

```bash
python -m llm_cli_tool "Explain RAG in one sentence"
```

### Choose a model

Pass `--model`. The default is `gpt-4o-mini`.

| Model | Provider |
|---|---|
| `gpt-4o-mini` | OpenAI |
| `gpt-4o` | OpenAI |
| `claude-haiku-5-5` | Anthropic |
| `claude-sonnet-5-5` | Anthropic |

```bash
python -m llm_cli_tool "Hi" --model gpt-4o
python -m llm_cli_tool "Hi" --model claude-haiku-5-5
python -m llm_cli_tool "Hi" --model claude-sonnet-5-5 --max-tokens 4000
```

### Options

| Option | Default | Notes |
|---|---|---|
| `--model` | `gpt-4o-mini` | One of the models above |
| `--temperature` | `0.7` | OpenAI only; Claude models reject it, so it is not sent |
| `--max-tokens` | `2000` | Claude's thinking counts toward this, so raise it for long answers |
| `--no-stream` | off | Wait for the full response instead of streaming |
| `--json-output` | off | Also print metrics and the response as JSON |

```bash
python -m llm_cli_tool "Hi" --no-stream --json-output
python -m llm_cli_tool --help
```

## Test

Tests mock the OpenAI and Anthropic clients and `tiktoken`, so they need no API key or network.

```bash
python -m pytest                      # all tests
python -m pytest -v                   # verbose
python -m pytest tests/test_cli.py    # one file
python -m pytest -k "claude"          # tests matching a name
```

| File | Covers |
|---|---|
| `tests/test_cli.py` | CLI flags, streaming, JSON output |
| `tests/test_llm_client.py` | Provider selection, streaming, retries |
| `tests/test_utils.py` | Token counting, cost calculation and formatting |
| `tests/test_main.py` | `python -m llm_cli_tool` entry point |

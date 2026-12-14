# AI Engineering Labs

A collection of small projects and experiments documenting my learning path in Python, LLMs, and AI engineering.

Each lab is intended to be self-contained, with its own setup instructions, dependencies, and explanation of what it demonstrates.

## Project index

### Foundations
| Project | Description | Status |
|---|---|---|
| [Python basics](./foundations/python-basics/) | Python practice and small exercises. | Planned |
| [Data handling](./foundations/data-handling/) | Working with data and common Python tools. | Planned |

### LLMs
| Project | Description | Status |
|---|---|---|
| [Prompt engineering](./llm/prompt-engineering/) | Experiments with prompts and model outputs. | Planned |
| [Embeddings and search](./llm/embeddings-and-search/) | Semantic search and embedding workflows. | Planned |
| [RAG assistant](./llm/rag-assistant/) | A retrieval-augmented generation learning project. | Planned |

### AI applications
| Project | Description | Status |
|---|---|---|
| [LLM CLI tool](./ai-apps/llm-cli-tool/) | A command-line tool that streams LLM responses with token, latency, and cost tracking. | In progress |

#### LLM CLI tool

Click-based CLI (`src/llm_cli_tool/cli.py`) that sends a prompt via `LLMClient`, which picks the OpenAI or Anthropic SDK from the model's `provider` in `config.py` (both retry rate limits up to 5 times), counts tokens with `tiktoken`, and reports latency and cost using the prices in `config.py`.

```bash
cd ai-apps/llm-cli-tool
python -m pip install -e ".[dev]"
export OPENAI_API_KEY=...            # for gpt-* models (or put it in .env)
export ANTHROPIC_API_KEY=...         # for claude-* models (or run `ant auth login`)

python -m llm_cli_tool "Explain RAG in one sentence"
python -m llm_cli_tool "Hi" --model gpt-4o                       # OpenAI
python -m llm_cli_tool "Hi" --model claude-haiku-5-5 --no-stream  # Anthropic
python -m llm_cli_tool "Hi" --model claude-sonnet-5-5 --json-output
```

See the [lab README](./ai-apps/llm-cli-tool/README.md) for all options.

Options: `--model` (`gpt-4o-mini`, `gpt-4o`, `claude-haiku-5-5`, `claude-sonnet-5-5`), `--temperature` (default 0.7; OpenAI only, as current Claude models reject it), `--max-tokens` (default 2000), `--no-stream`, `--json-output`.

**Tests**: unit tests in `tests/` mock the OpenAI and Anthropic clients and `tiktoken`, so they need no API key or network.

```bash
cd ai-apps/llm-cli-tool
python -m pytest                     # all tests
python -m pytest tests/test_cli.py -v
```


### Deployment
| Project | Description | Status |
|---|---|---|
| [Containerized inference](./deployment/containerized-inference/) | A learning project for packaging and running an AI service. | Planned |

## Repository layout

```text
scripts/       Repository helper scripts
foundations/   Python and data fundamentals
llm/           LLM, embeddings, and retrieval experiments
ai-apps/       Small AI applications
deployment/    Packaging, serving, and deployment labs
shared/        Utilities reused by multiple projects
notes/         Learning notes and roadmap

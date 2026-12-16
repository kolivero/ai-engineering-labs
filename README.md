# AI Engineering Labs

A collection of small projects and experiments documenting my learning path in Python, LLMs, and AI engineering.

Each lab is intended to be self-contained, with its own setup instructions, dependencies, and explanation of what it demonstrates.

## Project index

Projects marked Planned have no folder yet, so they are not linked.

### Foundations
| Project | Description | Status |
|---|---|---|
| Python basics | Python practice and small exercises. | Planned |
| Data handling | Working with data and common Python tools. | Planned |

### LLMs
| Project | Description | Status |
|---|---|---|
| Prompt engineering | Experiments with prompts and model outputs. | Planned |
| Embeddings and search | Semantic search and embedding workflows. | Planned |
| RAG assistant | A retrieval-augmented generation learning project. | Planned |

### AI applications
| Project | Description | Status |
|---|---|---|
| [LLM CLI tool](./ai-apps/llm-cli-tool/) | A command-line tool that streams LLM responses with token, latency, and cost tracking. | In progress |
| [Prompt eval tool](./ai-apps/prompt-eval-tool/) | Compares prompt versions against labeled test cases, saves each run, and charts accuracy over time in an HTML report. | In progress |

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


#### Prompt eval tool

Click-based CLI that runs every prompt in `prompts.toml` against a CSV of labeled test cases (`test_cases_reviews.csv`, review sentiment as the example), scores each answer, and saves the run to `runs/` with the prompt text, hashes, model, and git commit. It works with the same OpenAI and Anthropic models as the LLM CLI tool, with `claude-haiku-5-5` as the default.

```bash
cd ai-apps/prompt-eval-tool
python -m pip install -e ".[dev]"
cp .env.example .env                                  # then add your API key

python -m prompt_eval_tool                            # evaluate every prompt in prompts.toml
python -m prompt_eval_tool.analyze_results            # best prompt, accuracy by difficulty, cases every prompt fails
python -m prompt_eval_tool.compare_runs               # compare the last two runs (what did my edit change?)
python -m prompt_eval_tool.report --open              # HTML report with accuracy-over-time charts
python -m prompt_eval_tool.ab_test --help             # A/B test a candidate prompt against the current one
```

See the [lab README](./ai-apps/prompt-eval-tool/README.md) for scoring, versioning, the report, and the A/B test.

**Tests**: unit tests in `tests/` use fake clients, so they need no API key or network.

```bash
cd ai-apps/prompt-eval-tool
python -m pytest
```

### Deployment
| Project | Description | Status |
|---|---|---|
| Containerized inference | A learning project for packaging and running an AI service. | Planned |

## Repository layout

```text
scripts/       Repository helper scripts (new_lab.sh creates a new lab)
ai-apps/       Small AI applications
foundations/   Python and data fundamentals (planned)
llm/           LLM, embeddings, and retrieval experiments (planned)
deployment/    Packaging, serving, and deployment labs (planned)
shared/        Utilities reused by multiple projects (planned)
notes/         Learning notes and roadmap (planned)
```

# prompt-eval-tool

## Goal

Test prompts the way you test code. Run several prompt versions against the same labeled test cases, score each answer, and compare the versions by accuracy. It works with OpenAI and Anthropic models (default: `claude-haiku-5-5`).

The example task is classifying review sentiment, but any task with a known expected answer works.

## How it works

```text
test_cases_reviews.csv ─┐
prompts.toml          ──┼─> 1. prompt_eval_tool ──> runs/<time>_<model>.json
model (--model)       ──┘                                    │
                                                             ▼
                          2. prompt_eval_tool.analyze_results
                             (best prompt, cases every prompt fails)
                                                             │ pick a candidate
                                                             ▼
requests + outcomes ─────────> 3. prompt_eval_tool.ab_test ──> ab_events.db
prompts.toml (A and B)                                         │
                                                               ▼
                                          stats and verdict: raise B's share or roll back
```

1. **Evaluate.** Run every prompt in `prompts.toml` against the labeled test cases and save each run in `runs/`.
2. **Analyze.** Rank the prompts and find the cases no prompt gets right. Those need a change other than rewording: different labels, more context, or a stronger model.
3. **A/B test.** Send a small share of requests to the best new prompt and compare its outcomes with the current one.

Steps 1 and 2 use only your test cases. Step 3 needs requests and a way to tell whether each answer was right.

## Quickstart

Needs Python 3.11 or newer and an API key for the provider you use. Run everything from this folder.

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env                           # then add ANTHROPIC_API_KEY (or OPENAI_API_KEY)

python -m prompt_eval_tool                     # 1. evaluate every prompt in prompts.toml
python -m prompt_eval_tool.analyze_results     # 2. best prompt, and the cases every prompt fails
python -m prompt_eval_tool.report --open       # 3. HTML report with accuracy-over-time charts
```

To try another prompt, edit or add one in [prompts.toml](prompts.toml), run the evaluation again, and compare with `python -m prompt_eval_tool.compare_runs`.

## Commands

| Command | What it does |
|---|---|
| `python -m prompt_eval_tool` | Runs every prompt against the test cases and saves the run in `runs/`. Options: `--model`, `--prompts`, `--test-cases`, `--output`. |
| `python -m prompt_eval_tool.analyze_results` | Ranks the prompts and breaks accuracy down by difficulty and test case. Lists the cases every prompt fails. `--lenient` accepts extra text around the label. |
| `python -m prompt_eval_tool.compare_runs` | Compares two runs (default: the last two) to show what a prompt edit changed. `--list` shows saved runs. |
| `python -m prompt_eval_tool.report` | Builds `report.html`, a single page with accuracy-over-time charts. `--open` opens it. |
| `python -m prompt_eval_tool.ab_test` | A/B test a candidate prompt against the current one. Subcommands: `replay`, `stats`, `prune`, `reset`. |

## Docs

- [Prompts and models](docs/prompts.md): edit or add prompts, choose a model.
- [Scoring and analysis](docs/scoring.md): the test case format, how answers are scored, and how to read the analysis.
- [Versioning](docs/versioning.md): run files, hashes, and comparing runs.
- [Report](docs/report.md): the HTML report.
- [A/B test](docs/ab-test.md): trying a prompt on incoming requests, and how events are stored.

## Tests

```bash
python -m pytest        # no API key or network needed
```

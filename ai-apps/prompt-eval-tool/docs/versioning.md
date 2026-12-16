# Versioning

How prompts, test cases, and results are tracked so you can tell what produced any result. Back to the [README](../README.md).

Three things are versioned:

| What | How |
|---|---|
| **Prompts** | `prompts.toml` is a normal file, so commit it. Each run also stores the full prompt text and an 8-character hash of it. |
| **Test cases** | Each run stores a hash of the CSV, so you can tell when two runs used different cases. |
| **Results** | Each run is its own file in `runs/` (never overwritten) with the model, the git commit, and `files_uncommitted` (true if `prompts.toml` or the CSV differed from that commit). Commit `runs/` to keep the history. |

Prompt names stay the same when you edit them, so `v1_basic` today may not be `v1_basic` last week. The hash is what tells them apart, and the run file keeps the old text even if you never committed it.

## The run file

Each run is saved to `runs/<timestamp>_<model>.json` (or `--output`). It holds what produced the results, then one record per prompt and test case:

```json
{
  "run_id": "20261216T143419Z_claude-haiku-5-5",
  "timestamp": "2026-12-16T14:34:19+00:00",
  "model": "claude-haiku-5-5",
  "git": { "commit": "f866084", "files_uncommitted": false },
  "test_cases": { "file": "test_cases_reviews.csv", "hash": "3f2a9c1e", "count": 10 },
  "prompts_file": "prompts.toml",
  "prompts": {
    "v1_basic": { "hash": "a1b2c3d4", "text": "Classify the sentiment: positive, negative, or neutral" }
  },
  "results": [
    {
      "test_id": "review_1",
      "prompt_name": "v1_basic",
      "model": "claude-haiku-5-5",
      "input": "Amazing place, would stay again",
      "output": "Positive",
      "expected": "positive",
      "exact_match": 1.0,
      "semantic_similarity": 1.0,
      "score": 1.0,
      "timestamp": "2026-12-16T14:34:19.465270"
    }
  ]
}
```

## Workflow

```bash
python -m prompt_eval_tool                      # baseline run
# edit a prompt in prompts.toml, or add v4_... as a new prompt
python -m prompt_eval_tool                      # new run
python -m prompt_eval_tool.compare_runs         # compares the last two runs
git add prompts.toml runs/ && git commit -m "prompts: tighten v2_cot"
```

## Comparing runs

`compare_runs` shows accuracy before and after for each prompt, whether the prompt text changed, which cases flipped between right and wrong, and warns if the model or test cases differ (the numbers are not comparable then):

```text
Prompt              before   after   change  prompt text
----------------------------------------------------------------------
v1_basic             40.0%   40.0%     +0.0  unchanged
v2_cot               70.0%   80.0%    +10.0  CHANGED (a1b2c3d4 -> e5f6a7b8)
v4_examples              -   60.0%            new

Cases that changed (1):
  v2_cot         review_10    ✗ -> ✓
```

```bash
python -m prompt_eval_tool.compare_runs --list            # list saved runs
python -m prompt_eval_tool.compare_runs OLD.json NEW.json  # compare two specific runs
```

To reuse the prompt text from an old run, copy it out of that run's `prompts` section back into `prompts.toml`, or check out that commit's version of the file.

To see the history as charts instead, build the [report](report.md).

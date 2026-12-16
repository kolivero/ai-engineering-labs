# Scoring and analysis

How answers are scored, what a run prints, and how to read the analysis. Back to the [README](../README.md).

## Test cases

`test_cases_reviews.csv` has one labeled review per row. Add rows to add cases; the `difficulty` column is used by the analysis and the [report](report.md).

| id | input | expected | category | difficulty |
|---|---|---|---|---|
| review_1 | Amazing place, would stay again | positive | simple | easy |
| review_3 | It was fine | neutral | simple | easy |
| review_4 | Great views but wifi was slow | positive | mixed | medium |
| review_6 | Beautiful listing, bad communication | positive | mixed | hard |

## Scoring

Each answer gets an exact match (0 or 1) and a keyword-based "semantic similarity". The score is their average.

| Model output | Expected | Exact | Similarity | Score | Why |
|---|---|---|---|---|---|
| `positive` | positive | 1.0 | 1.0 | 1.0 | Exactly the label |
| `Positive.` | positive | 1.0 | 1.0 | 1.0 | Case and punctuation are ignored |
| `The sentiment is negative` | negative | 0.0 | 0.9 | 0.45 | Right label, extra words |
| `Neutral` followed by a paragraph that also says "positive" | neutral | 0.0 | 0.5 | 0.25 | Right label, but another label appears too (hedged) |
| `Mixed` | positive | 0.0 | 0.0 | 0.0 | Wrong label |

A case counts as a failure when its score is below 0.5.

**Limits.** The "semantic similarity" is a keyword check for the expected label (and the other labels), not an embedding or a model-graded comparison. **Accuracy** everywhere in this tool means the share of exact label matches.

## What a run prints

A run prints a ranking, then the first failures for each prompt (3 per prompt). This is from `claude-haiku-5-5` on the 10 test cases:

```text
======================================================================
PROMPT COMPARISON RESULTS (claude-haiku-5-5)
======================================================================
Prompt               Accuracy        Avg Score       Status
----------------------------------------------------------------------
v2_cot               70.0%         0.700           🥇 BEST
v3_detailed          70.0%         0.700           🥈
v1_basic             40.0%         0.545           🥉
----------------------------------------------------------------------

❌ Failures for v3_detailed (3 total):

Test 1: review_4
  Input:    Great views but wifi was slow...
  Expected: positive
  Got:      Mixed
  Score:    0.0%
```

The run is also saved to `runs/` (see [versioning](versioning.md)). Your numbers will differ from run to run and from model to model.

## Analyzing results

```bash
python -m prompt_eval_tool.analyze_results            # strict: output must be exactly the label
python -m prompt_eval_tool.analyze_results --lenient  # label may appear with extra text
python -m prompt_eval_tool.analyze_results --results runs/<file>.json   # a specific run
```

Reads the newest run in `runs/` (or `--results`; an older plain list of results, such as a pre-versioning `evaluation_results.json`, still loads) and joins difficulty from the test cases CSV. It reports accuracy by prompt, by difficulty, and by test case, then lists the cases **every** prompt version fails. If those cluster in the hard cases, prompt tuning won't fix them: add context or examples, change the output schema, or try a stronger model.

The same run as above, abridged:

```text
Accuracy by difficulty:
prompt_name  cases v1_basic v2_cot v3_detailed
difficulty
easy             6      67%   100%        100%
medium           2       0%    50%         50%
hard             2       0%     0%          0%

Cases failed by at least one prompt (✓ correct, ✗ wrong):
prompt_name difficulty v1_basic v2_cot v3_detailed  failed_by
test_id
review_10         hard        ✗      ✗           ✗          3
review_4        medium        ✗      ✗           ✗          3
review_6          hard        ✗      ✗           ✗          3
review_3          easy        ✗      ✓           ✓          1

Failed by ALL 3 prompts (3 case(s)):
  review_4 [medium] expected 'positive'
      v1_basic       -> Mixed, leaning negative. The reviewer p…
      v2_cot         -> neutral
      v3_detailed    -> Mixed

✅ RECOMMENDATION: use 'v2_cot' (tied with v3_detailed): 70.0% accuracy, 0.700 avg score
```

How to read it:

- **By difficulty:** every prompt is fine on easy reviews and fails on hard ones. A prompt that only wins on easy cases isn't really better.
- **review_3 (`It was fine`):** only `v1_basic` fails it. It answered "Neutral" and then explained itself, so the exact match failed. `--lenient` counts that as correct, because the label is there. The gap between strict and lenient accuracy shows how much of a prompt's loss is only formatting.
- **review_4, review_6, review_10:** all three prompts fail, and they disagree with each other ("Mixed", "neutral", or an empty answer). The labels have no "mixed" option, so these reviews are ambiguous under the current schema. Fix the schema, add few-shot examples, or try a stronger model. Rewording the prompt won't help.

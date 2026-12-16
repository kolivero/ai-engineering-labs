# A/B test

Compare a candidate prompt against the current one on incoming requests. Back to the [README](../README.md).

After the offline evaluation picks a winner, you can send a small share of requests to it. `ab_test.py` keeps A as the current prompt and B as the candidate, and routes 10% of requests to B by default. It needs requests and a way to tell whether each answer was right. If you only have the test cases, use `replay` below to try it.

```python
from prompt_eval_tool.ab_store import EventStore
from prompt_eval_tool.ab_test import ABTestRunner
from prompt_eval_tool.prompts import load_prompts

prompts = load_prompts("prompts.toml")

# A is the current prompt, B the candidate. EventStore keeps events in a SQLite
# file; leave store out for a throwaway in-memory store.
runner = ABTestRunner(
    prompts["v1_basic"],
    prompts["v3_detailed"],
    b_share=0.1,
    store=EventStore("ab_events.db"),
)

# Routes the request, calls the model, and logs the event.
event = runner.classify("Great views but wifi was slow")

# Later, when you know whether the answer was right.
runner.record_outcome(event.request_id, success=True)

# Samples, success rate, errors, latency, and p-value per variant.
print(runner.get_stats())

# "B is better ... Raise B's share." / "Roll back to A." / "Not enough outcomes yet"
print(runner.verdict())
```

Incoming requests have no expected label, so you report the outcome yourself (a user correction, a thumbs-up, a spot check). The verdict waits for 100 outcomes per variant, then uses a two-proportion z-test (p < 0.05). Raise `b_share` only after it says B is better.

## Storage and stale data

Events are saved in SQLite (`ab_events.db`, gitignored), so they survive restarts and late feedback can still find its request by `request_id`. `record_outcome` returns `False` if the request is gone. Only the model output is stored, not the review text.

Old data is kept out of the results in two ways:

- **Experiment id.** Each event is tagged with a hash of prompt A, prompt B and the model. Stats only count the current experiment, so editing a prompt or switching models starts a fresh comparison. Changing `b_share` does not.
- **Retention window.** Stats only count the last 30 days (`retention_days`). Pass `prune_on_start=True` to also delete older rows when the runner is created.

## Commands

```bash
python -m prompt_eval_tool.ab_test stats --a v1_basic --b v3_detailed  # results for these prompts and the model
python -m prompt_eval_tool.ab_test prune --older-than 30  # delete events older than 30 days
python -m prompt_eval_tool.ab_test reset                 # delete everything (asks first; --yes to skip)
```

`stats` says how many stored events it did not count (other prompts or models, or outside the window). `--a` and `--b` are prompt names from `prompts.toml`; use `--model` to match the experiment you ran and `--db` to point at another file.

To try it with the test cases instead of your own requests, replay them as simulated requests (uses API calls):

```bash
python -m prompt_eval_tool.ab_test replay --a v1_basic --b v3_detailed --split 0.1 --repeat 20 --seed 1
```

Replay uses a throwaway in-memory store by default. Simulated events look the same as other events to `stats`, so only pass `--db` to replay if that file holds nothing you want to keep separate.

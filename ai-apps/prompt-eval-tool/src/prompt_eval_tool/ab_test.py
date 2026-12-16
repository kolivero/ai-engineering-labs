"""A/B test a candidate prompt against the current one.

Variant A is the current prompt (control). Variant B is the candidate that won
the offline evaluation. A small share of requests (10% by default) goes to B.
Incoming requests have no expected label, so the caller reports each outcome
later with `record_outcome()` (a user correction, a thumbs-up, a spot check).

Events are stored in SQLite so they survive restarts. Stale data is handled two
ways:
- Each event is tagged with an experiment id (a hash of both prompts and the
  model). Stats only cover the current experiment, so editing a prompt or
  switching models starts a fresh comparison.
- Stats only count events from the last `retention_days`. Old rows can be
  deleted with `prune` or `reset`.
"""

import csv
import hashlib
import json
import math
import os
import random
import time
import uuid
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import click
from dotenv import load_dotenv

from .ab_store import Event, EventStore, utc_now
from .config import DEFAULT_MODEL, MODELS
from .evaluation_system import score_output
from .llm_client import LLMClient
from .prompts import DEFAULT_PROMPTS_FILE, get_prompt, load_prompts

load_dotenv()

DEFAULT_DB = "ab_events.db"
DEFAULT_RETENTION_DAYS = 30


def two_proportion_p_value(
    successes_a: int, n_a: int, successes_b: int, n_b: int
) -> float | None:
    """Two-sided p-value that A and B have the same success rate (z-test)."""
    if n_a == 0 or n_b == 0:
        return None
    pooled = (successes_a + successes_b) / (n_a + n_b)
    std_err = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if std_err == 0:  # everything succeeded, or everything failed, in both groups
        return 1.0
    z = (successes_b / n_b - successes_a / n_a) / std_err
    return math.erfc(abs(z) / math.sqrt(2))


def make_experiment_id(prompt_a: str, prompt_b: str, model: str) -> str:
    """Same prompts and model -> same id. The traffic split is not part of it."""
    payload = json.dumps([prompt_a, prompt_b, model]).encode()
    return hashlib.sha256(payload).hexdigest()[:12]


class ABTestRunner:
    def __init__(
        self,
        prompt_a: str,
        prompt_b: str,
        b_share: float = 0.1,
        client=None,
        model: str | None = None,
        rng: random.Random | None = None,
        store: EventStore | None = None,
        retention_days: float | None = DEFAULT_RETENTION_DAYS,
        prune_on_start: bool = False,
    ):
        """`b_share` is the fraction of traffic sent to the candidate prompt B.

        `store` defaults to a throwaway in-memory store; pass
        `EventStore("ab_events.db")` to keep events across restarts. Stats cover
        the last `retention_days` (None = no limit). With `prune_on_start`, rows
        older than that are also deleted when the runner is created.
        """
        if not 0 <= b_share <= 1:
            raise ValueError(f"b_share must be between 0 and 1, got {b_share}")
        self.prompt_a = prompt_a
        self.prompt_b = prompt_b
        self.b_share = b_share
        self._client = client
        self.model = (
            client.model if client else model or os.getenv("LLM_MODEL", DEFAULT_MODEL)
        )
        self.rng = rng or random.Random()
        self.store = store or EventStore()
        self.retention_days = retention_days
        self.experiment_id = make_experiment_id(prompt_a, prompt_b, self.model)
        if prune_on_start and retention_days is not None:
            self.store.prune(retention_days)

    @property
    def client(self):
        # Created on first use, so stats/prune don't need an API key.
        if self._client is None:
            self._client = LLMClient(self.model)
        return self._client

    @property
    def events(self) -> list[Event]:
        """Events of the current experiment inside the retention window."""
        since = None
        if self.retention_days is not None:
            since = utc_now() - timedelta(days=self.retention_days)
        return self.store.events(self.experiment_id, since)

    def choose_variant(self) -> str:
        """Route one request: "B" with probability `b_share`, otherwise "A"."""
        return "B" if self.rng.random() < self.b_share else "A"

    def classify(self, review_text: str) -> Event:
        """Classify a review with the routed prompt and log which one was used."""
        variant = self.choose_variant()
        prompt = self.prompt_b if variant == "B" else self.prompt_a
        event = Event(
            request_id=uuid.uuid4().hex,
            variant=variant,
            model=self.model,
            output="",
            latency_s=0.0,
            timestamp=utc_now().isoformat(),
        )
        start = time.perf_counter()
        try:
            event.output = self.client.complete(review_text, system=prompt)[0].strip()
        except Exception as exc:
            event.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:  # failed calls are logged too, so errors show up in the stats
            event.latency_s = time.perf_counter() - start
            self.store.add(event, self.experiment_id)
        return event

    def record_outcome(self, request_id: str, success: bool) -> bool:
        """Report whether a past classification turned out to be right.

        Returns False if the request is unknown, for example because it was
        pruned before the feedback arrived.
        """
        return self.store.set_outcome(request_id, success)

    @staticmethod
    def _variant_stats(events: list[Event], variant: str) -> dict:
        events = [e for e in events if e.variant == variant]
        labeled = [e for e in events if e.success is not None]
        wins = sum(e.success is True for e in labeled)
        return {
            "samples": len(events),
            "errors": sum(e.error is not None for e in events),
            "labeled": len(labeled),
            "successes": wins,
            "success_rate": wins / len(labeled) if labeled else None,
            "avg_latency_s": (
                sum(e.latency_s for e in events) / len(events) if events else None
            ),
        }

    def get_stats(self) -> dict:
        """Counts, success rate (from recorded outcomes), latency, and p-value."""
        events = self.events
        a, b = self._variant_stats(events, "A"), self._variant_stats(events, "B")
        stats = {f"A_{k}": v for k, v in a.items()}
        stats.update({f"B_{k}": v for k, v in b.items()})
        stats["p_value"] = two_proportion_p_value(
            a["successes"], a["labeled"], b["successes"], b["labeled"]
        )
        return stats

    def verdict(self, min_samples: int = 100, alpha: float = 0.05) -> str:
        """What the data says so far, and what to do with the traffic split."""
        s = self.get_stats()
        a_n, b_n = s["A_labeled"], s["B_labeled"]
        if min(a_n, b_n) < min_samples:
            return (
                f"Not enough outcomes yet (A: {a_n}, B: {b_n}, need {min_samples} "
                f"each). Keep B at {self.b_share:.0%}."
            )

        a_rate, b_rate, p = s["A_success_rate"], s["B_success_rate"], s["p_value"]
        detail = f"A {a_rate:.1%} vs B {b_rate:.1%}, p={p:.3f}"
        if p >= alpha:
            return f"No clear difference ({detail}). Keep collecting data."
        if b_rate > a_rate:
            return f"B is better ({detail}). Raise B's share."
        return f"B is worse ({detail}). Roll back to A."

    def save_results(self, output_file: str) -> None:
        """Write the current experiment's events as JSON lines."""
        lines = (json.dumps(asdict(e)) for e in self.events)
        Path(output_file).write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- Command line -----------------------------------------------------------


def _fmt(value, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def experiment_options(command):
    """Options that identify an experiment (prompts + model) and its split."""
    options = [
        click.option("--model", default=None, type=click.Choice(list(MODELS.keys()))),
        click.option(
            "--prompts",
            "prompts_file",
            default=DEFAULT_PROMPTS_FILE,
            show_default=True,
            type=click.Path(dir_okay=False),
            help="TOML file with the prompts",
        ),
        click.option(
            "--a", "prompt_a", required=True, help="Name of the current prompt (A)"
        ),
        click.option(
            "--b", "prompt_b", required=True, help="Name of the candidate prompt (B)"
        ),
        click.option(
            "--split",
            default=0.1,
            type=click.FloatRange(0, 1),
            show_default=True,
            help="Share of traffic sent to B",
        ),
    ]
    for option in reversed(options):
        command = option(command)
    return command


def resolve_prompts(prompts_file: str, name_a: str, name_b: str) -> tuple[str, str]:
    """Look up prompts A and B by name, turning problems into CLI errors."""
    try:
        prompts = load_prompts(prompts_file)
        return (
            get_prompt(prompts, name_a, prompts_file),
            get_prompt(prompts, name_b, prompts_file),
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


def open_existing_store(db: str) -> EventStore:
    if not Path(db).exists():
        raise click.ClickException(f"No database at {db}. Nothing to do.")
    return EventStore(db)


def print_stats(runner: ABTestRunner, min_samples: int) -> None:
    s = runner.get_stats()
    click.echo(f"\n{'':<10}{'samples':>8}{'success':>10}{'errors':>8}{'latency':>10}")
    for variant in ("A", "B"):
        click.echo(
            f"{variant:<10}{s[f'{variant}_samples']:>8}"
            f"{_fmt(s[f'{variant}_success_rate'], '.1%'):>10}"
            f"{s[f'{variant}_errors']:>8}"
            f"{_fmt(s[f'{variant}_avg_latency_s'], '.2f') + 's':>10}"
        )
    click.echo(f"\n{runner.verdict(min_samples)}")

    ignored = runner.store.count() - len(runner.events)
    if ignored:
        click.echo(
            f"\n{ignored} stored event(s) are not counted: from other prompts or "
            "models, or older than the retention window. Remove them with "
            "`prune` or `reset`."
        )


@click.group()
def main():
    """Run and inspect an A/B test of two prompts."""


@main.command()
@experiment_options
@click.option(
    "--db",
    default=None,
    help="SQLite file to save events to (default: throwaway, in memory)",
)
@click.option(
    "--test-cases", default="test_cases_reviews.csv", type=click.Path(exists=True)
)
@click.option("--repeat", default=1, type=click.IntRange(min=1), help="Replay N times")
@click.option("--seed", default=None, type=int, help="Make the routing repeatable")
@click.option("--min-samples", default=100, type=int, show_default=True)
def replay(
    model,
    prompts_file,
    prompt_a,
    prompt_b,
    split,
    db,
    test_cases,
    repeat,
    seed,
    min_samples,
):
    """Replay the test cases as simulated traffic to try the A/B test.

    Normally you call ABTestRunner.classify() per request and
    record_outcome() when the outcome is known. Here the CSV's expected
    label stands in for that outcome.

    Simulated events look like real ones to `stats`. Only pass --db if you
    want to keep them, and not a file that holds other results.
    """
    text_a, text_b = resolve_prompts(prompts_file, prompt_a, prompt_b)
    runner = ABTestRunner(
        text_a,
        text_b,
        b_share=split,
        model=model,
        rng=random.Random(seed),
        store=EventStore(db or ":memory:"),
    )
    click.echo(
        f"Model: {runner.model} | A={prompt_a} | B={prompt_b} ({split:.0%} of traffic)"
    )

    with open(test_cases, newline="", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    for _ in range(repeat):
        for case in cases:
            event = runner.classify(case["input"])
            runner.record_outcome(
                event.request_id, score_output(event.output, case["expected"])[0] == 1.0
            )
    print_stats(runner, min_samples)


@main.command()
@experiment_options
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option(
    "--days",
    default=DEFAULT_RETENTION_DAYS,
    type=float,
    show_default=True,
    help="Only count events from the last N days",
)
@click.option("--min-samples", default=100, type=int, show_default=True)
def stats(model, prompts_file, prompt_a, prompt_b, split, db, days, min_samples):
    """Show results for the current prompts and model, and what to do next."""
    text_a, text_b = resolve_prompts(prompts_file, prompt_a, prompt_b)
    runner = ABTestRunner(
        text_a,
        text_b,
        b_share=split,
        model=model,
        store=open_existing_store(db),
        retention_days=days,
    )
    click.echo(
        f"Model: {runner.model} | A={prompt_a} | B={prompt_b} | last {days:g} days"
    )
    print_stats(runner, min_samples)


@main.command()
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option(
    "--older-than",
    default=DEFAULT_RETENTION_DAYS,
    type=float,
    show_default=True,
    help="Delete events older than this many days",
)
def prune(db, older_than):
    """Delete old events (all experiments)."""
    deleted = open_existing_store(db).prune(older_than)
    click.echo(f"Deleted {deleted} event(s) older than {older_than:g} days.")


@main.command()
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option("--yes", is_flag=True, help="Don't ask for confirmation")
def reset(db, yes):
    """Delete ALL stored events."""
    store = open_existing_store(db)
    if not yes:
        click.confirm(f"Delete all {store.count()} event(s) in {db}?", abort=True)
    click.echo(f"Deleted {store.reset()} event(s).")


if __name__ == "__main__":
    main()

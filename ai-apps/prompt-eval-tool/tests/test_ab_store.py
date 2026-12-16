import random
from datetime import timedelta

import pytest
from click.testing import CliRunner
from prompt_eval_tool import ab_test
from prompt_eval_tool.ab_store import Event, EventStore, utc_now
from prompt_eval_tool.ab_test import ABTestRunner


class FakeClient:
    model = "fake-model"

    def complete(self, prompt, system=None, temperature=0.3, max_tokens=200):
        return "positive", 1, 1


def make_runner(store, prompt_b="prompt B", model="fake-model", **kwargs):
    client = FakeClient()
    client.model = model
    return ABTestRunner(
        "prompt A",
        prompt_b,
        b_share=0.5,
        client=client,
        rng=random.Random(0),
        store=store,
        **kwargs,
    )


def old_event(request_id, days_old, success=True):
    stamp = (utc_now() - timedelta(days=days_old)).isoformat()
    return Event(request_id, "A", "fake-model", "positive", 0.1, stamp, success)


def test_events_survive_a_restart_and_late_feedback_links_up(tmp_path):
    db = str(tmp_path / "ab.db")
    first = make_runner(EventStore(db))
    event = first.classify("great")
    first.store.close()

    second = make_runner(EventStore(db))  # a new process, same file

    assert len(second.events) == 1
    assert second.record_outcome(event.request_id, True) is True
    assert second.events[0].success is True


def test_changing_a_prompt_starts_a_fresh_experiment():
    store = EventStore()
    make_runner(store).classify("x")

    changed = make_runner(store, prompt_b="a better prompt B")

    assert changed.get_stats()["A_samples"] + changed.get_stats()["B_samples"] == 0
    assert store.count() == 1  # old row is kept, just not counted


def test_changing_the_model_starts_a_fresh_experiment():
    store = EventStore()
    make_runner(store).classify("x")
    assert make_runner(store, model="other-model").events == []


def test_split_change_keeps_the_same_experiment():
    store = EventStore()
    first = make_runner(store)
    first.classify("x")
    second = make_runner(store)
    second.b_share = 0.9
    assert len(second.events) == 1


def test_stats_ignore_events_outside_retention_window():
    store = EventStore()
    runner = make_runner(store, retention_days=30)
    store.add(old_event("old", days_old=45), runner.experiment_id)
    store.add(old_event("recent", days_old=2), runner.experiment_id)

    assert [e.request_id for e in runner.events] == ["recent"]


def test_no_retention_limit_counts_everything():
    store = EventStore()
    runner = make_runner(store, retention_days=None)
    store.add(old_event("old", days_old=400), runner.experiment_id)
    assert len(runner.events) == 1


def test_prune_deletes_only_old_rows_of_any_experiment():
    store = EventStore()
    store.add(old_event("old", 45), "exp1")
    store.add(old_event("older", 90), "exp2")
    store.add(old_event("fresh", 1), "exp1")

    assert store.prune(30) == 2
    assert store.count() == 1


def test_prune_on_start_removes_expired_rows():
    store = EventStore()
    store.add(old_event("old", 45), "whatever")
    make_runner(store, retention_days=30, prune_on_start=True)
    assert store.count() == 0


def test_late_feedback_for_pruned_row_is_ignored_not_an_error():
    store = EventStore()
    store.add(old_event("old", 45), "exp")
    store.prune(30)
    assert store.set_outcome("old", True) is False


def test_reset_deletes_everything():
    store = EventStore()
    store.add(old_event("a", 1), "exp")
    store.add(old_event("b", 1), "exp")
    assert store.reset() == 2
    assert store.count() == 0


# --- CLI ---------------------------------------------------------------------


@pytest.fixture
def db_with_events(tmp_path):
    db = str(tmp_path / "ab.db")
    store = EventStore(db)
    store.add(old_event("old", 45), "some-old-experiment")
    store.add(old_event("fresh", 1), "some-old-experiment")
    store.close()
    return db


def stats_args(prompts_file, db):
    return [
        "stats",
        "--prompts",
        str(prompts_file),
        "--a",
        "one",
        "--b",
        "two",
        "--db",
        db,
    ]


def test_cli_commands_fail_cleanly_without_a_database(tmp_path, prompts_file):
    result = CliRunner().invoke(
        ab_test.main, stats_args(prompts_file, str(tmp_path / "no.db"))
    )
    assert result.exit_code != 0
    assert "No database" in result.output
    assert not (tmp_path / "no.db").exists()  # didn't create an empty one


def test_cli_stats_reports_uncounted_events(db_with_events, prompts_file):
    result = CliRunner().invoke(ab_test.main, stats_args(prompts_file, db_with_events))

    assert result.exit_code == 0, result.output
    assert "2 stored event(s) are not counted" in result.output


def test_cli_prune_then_reset(db_with_events):
    runner = CliRunner()

    pruned = runner.invoke(
        ab_test.main, ["prune", "--db", db_with_events, "--older-than", "30"]
    )
    assert "Deleted 1 event(s)" in pruned.output

    declined = runner.invoke(
        ab_test.main, ["reset", "--db", db_with_events], input="n\n"
    )
    assert declined.exit_code != 0
    assert EventStore(db_with_events).count() == 1

    done = runner.invoke(ab_test.main, ["reset", "--db", db_with_events, "--yes"])
    assert "Deleted 1 event(s)" in done.output
    assert EventStore(db_with_events).count() == 0


def test_cli_replay_in_memory_by_default(monkeypatch, tmp_path, prompts_file):
    monkeypatch.setattr(ab_test, "LLMClient", lambda model: FakeClient())
    csv_file = tmp_path / "cases.csv"
    csv_file.write_text("id,input,expected,category,difficulty\nr1,hi,positive,s,e\n")
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        ab_test.main,
        [
            "replay",
            "--prompts",
            str(prompts_file),
            "--a",
            "one",
            "--b",
            "two",
            "--test-cases",
            str(csv_file),
        ],
    )

    assert result.exit_code == 0, result.output
    assert not list(tmp_path.glob("*.db"))

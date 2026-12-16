import json
import random

import pytest
from click.testing import CliRunner
from prompt_eval_tool import ab_test
from prompt_eval_tool.ab_test import ABTestRunner, two_proportion_p_value


class FakeClient:
    model = "fake-model"

    def __init__(self, answer="positive", fail=False):
        self.answer = answer
        self.fail = fail
        self.systems = []

    def complete(self, prompt, system=None, temperature=0.3, max_tokens=200):
        self.systems.append(system)
        if self.fail:
            raise RuntimeError("boom")
        return f" {self.answer} ", 1, 1


def runner(b_share=0.1, client=None, seed=0):
    return ABTestRunner(
        "prompt A",
        "prompt B",
        b_share=b_share,
        client=client or FakeClient(),
        rng=random.Random(seed),
    )


@pytest.mark.parametrize("share", [-0.1, 1.5])
def test_b_share_must_be_a_fraction(share):
    with pytest.raises(ValueError):
        runner(b_share=share)


def test_split_sends_about_b_share_to_b():
    r = runner(b_share=0.1)
    variants = [r.choose_variant() for _ in range(5000)]
    assert 0.08 < variants.count("B") / len(variants) < 0.12


def test_all_traffic_to_a_or_b_at_the_extremes():
    assert {runner(b_share=0).choose_variant() for _ in range(50)} == {"A"}
    assert {runner(b_share=1).choose_variant() for _ in range(50)} == {"B"}


def test_classify_uses_routed_prompt_even_if_prompts_are_identical():
    client = FakeClient()
    r = ABTestRunner("same", "same", b_share=1, client=client)

    event = r.classify("great stay")

    assert event.variant == "B"  # decided by routing, not by comparing prompt text
    assert event.output == "positive"
    assert client.systems == ["same"]


def test_classify_logs_errors_and_reraises():
    r = runner(client=FakeClient(fail=True))
    with pytest.raises(RuntimeError):
        r.classify("x")
    assert r.events[0].error == "RuntimeError: boom"
    assert r.get_stats()["A_errors"] + r.get_stats()["B_errors"] == 1


def test_stats_use_recorded_outcomes_only():
    r = runner(b_share=0)
    first, second, _ = (r.classify("x") for _ in range(3))
    r.record_outcome(first.request_id, True)
    r.record_outcome(second.request_id, False)

    stats = r.get_stats()

    assert stats["A_samples"] == 3
    assert stats["A_labeled"] == 2
    assert stats["A_success_rate"] == 0.5
    assert stats["B_success_rate"] is None
    assert stats["p_value"] is None


def test_record_outcome_for_unknown_request_returns_false():
    assert runner().record_outcome("nope", True) is False


def test_p_value_detects_real_difference_and_ignores_noise():
    assert two_proportion_p_value(50, 100, 80, 100) < 0.001
    assert two_proportion_p_value(50, 100, 52, 100) > 0.5
    assert two_proportion_p_value(10, 10, 10, 10) == 1.0
    assert two_proportion_p_value(0, 0, 5, 10) is None


def fill(r, a_wins, a_n, b_wins, b_n):
    for variant, wins, n in (("A", a_wins, a_n), ("B", b_wins, b_n)):
        r.b_share = 1.0 if variant == "B" else 0.0
        for i in range(n):
            r.record_outcome(r.classify("x").request_id, i < wins)


def test_verdict_waits_for_enough_data():
    r = runner()
    fill(r, 5, 5, 5, 5)
    assert "Not enough outcomes" in r.verdict(min_samples=100)


@pytest.mark.parametrize(
    "a_wins, b_wins, expected",
    [(50, 80, "B is better"), (80, 50, "B is worse"), (50, 52, "No clear difference")],
)
def test_verdict(a_wins, b_wins, expected):
    r = runner()
    fill(r, a_wins, 100, b_wins, 100)
    assert expected in r.verdict(min_samples=100)


def test_save_results_writes_json_lines(tmp_path):
    r = runner(b_share=0)
    r.classify("x")
    out = tmp_path / "ab.jsonl"
    r.save_results(str(out))
    assert json.loads(out.read_text().splitlines()[0])["variant"] == "A"


def test_cli_replays_cases_and_prints_verdict(monkeypatch, tmp_path, prompts_file):
    monkeypatch.setattr(ab_test, "LLMClient", lambda model: FakeClient())
    csv_file = tmp_path / "cases.csv"
    csv_file.write_text(
        "id,input,expected,category,difficulty\n"
        "r1,hi,positive,s,e\nr2,bye,negative,s,e\n"
    )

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
            "--split",
            "0.5",
            "--seed",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "samples" in result.output
    assert "Not enough outcomes" in result.output

import json

import pytest
from click.testing import CliRunner
from prompt_eval_tool import cli
from prompt_eval_tool.evaluation_system import (
    EvalCase,
    ReviewClassifierEvaluator,
    score_output,
)


class FakeClient:
    model = "fake-model"

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def complete(self, prompt, system=None, temperature=0.3, max_tokens=200):
        self.calls.append((prompt, system))
        return self.answers[prompt], 1, 1


class AlwaysPositive(FakeClient):
    def __init__(self, model):
        super().__init__({})

    def complete(self, prompt, system=None, temperature=0.3, max_tokens=200):
        return "positive", 1, 1


@pytest.mark.parametrize(
    "output, expected, score",
    [
        ("positive", "positive", (1.0, 1.0)),
        ("Positive.", "positive", (1.0, 1.0)),
        ("The sentiment is negative", "negative", (0.0, 0.9)),
        ("positive or negative", "negative", (0.0, 0.5)),
        ("neutral", "positive", (0.0, 0.0)),
    ],
)
def test_score_output(output, expected, score):
    assert score_output(output, expected) == score


def make_cases():
    return [
        EvalCase("a", "great", "positive", "simple", "easy"),
        EvalCase("b", "awful", "negative", "simple", "easy"),
    ]


def test_evaluate_prompt_passes_system_prompt_and_summarizes():
    client = FakeClient({"great": "positive", "awful": "neutral"})
    evaluator = ReviewClassifierEvaluator(client)

    summary = evaluator.evaluate_prompt("v1", "Be brief", make_cases())

    assert client.calls == [("great", "Be brief"), ("awful", "Be brief")]
    assert summary["total_tests"] == 2
    assert summary["exact_match_accuracy"] == 0.5
    assert summary["average_score"] == 0.5
    assert {r.model for r in evaluator.results} == {"fake-model"}


def test_evaluate_prompt_rejects_empty_cases():
    with pytest.raises(ValueError):
        ReviewClassifierEvaluator(FakeClient({})).evaluate_prompt("v1", "x", [])


def test_load_test_cases(tmp_path):
    csv_file = tmp_path / "cases.csv"
    csv_file.write_text(
        'id,input,expected,category,difficulty\nr1,"Nice, clean",positive,simple,easy\n'
    )
    evaluator = ReviewClassifierEvaluator(FakeClient({"Nice, clean": "positive"}))

    cases = evaluator.load_test_cases(str(csv_file))

    assert cases[0].input == "Nice, clean"
    assert cases[0].expected == "positive"


def test_cli_runs_every_prompt_and_writes_results(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "LLMClient", AlwaysPositive)
    csv_file = tmp_path / "cases.csv"
    csv_file.write_text("id,input,expected,category,difficulty\nr1,hi,positive,s,e\n")
    prompts_file = tmp_path / "prompts.toml"
    prompts_file.write_text('[prompts]\none = "Be brief"\ntwo = "Be terse"\n')
    out = tmp_path / "out.json"

    result = CliRunner().invoke(
        cli.main,
        [
            "--test-cases",
            str(csv_file),
            "--prompts",
            str(prompts_file),
            "--output",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "PROMPT COMPARISON RESULTS" in result.output
    run = json.loads(out.read_text())
    assert {r["prompt_name"] for r in run["results"]} == {"one", "two"}
    assert set(run["prompts"]) == {"one", "two"}
    assert run["prompts"]["one"]["text"] == "Be brief"
    assert run["model"] == "fake-model"


def test_cli_saves_a_new_run_file_each_time_by_default(
    monkeypatch, tmp_path, prompts_file
):
    monkeypatch.setattr(cli, "LLMClient", AlwaysPositive)
    monkeypatch.chdir(tmp_path)
    csv_file = tmp_path / "cases.csv"
    csv_file.write_text("id,input,expected,category,difficulty\nr1,hi,positive,s,e\n")
    args = ["--test-cases", str(csv_file), "--prompts", str(prompts_file)]

    for _ in range(2):
        assert CliRunner().invoke(cli.main, args).exit_code == 0

    assert len(list((tmp_path / "runs").glob("*.json"))) == 2


def test_cli_reports_a_bad_prompts_file(tmp_path):
    csv_file = tmp_path / "cases.csv"
    csv_file.write_text("id,input,expected,category,difficulty\n")

    result = CliRunner().invoke(
        cli.main,
        ["--test-cases", str(csv_file), "--prompts", str(tmp_path / "nope.toml")],
    )

    assert result.exit_code != 0
    assert "Prompts file not found" in result.output

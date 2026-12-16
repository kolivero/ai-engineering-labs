import json

import pytest
from click.testing import CliRunner
from prompt_eval_tool import analyze_results as ar

CASES_CSV = (
    "id,input,expected,category,difficulty\n"
    "c1,great,positive,simple,easy\n"
    "c2,meh but ok,positive,mixed,hard\n"
    "c3,awful,negative,simple,easy\n"
)


def row(test_id, prompt, output, expected, exact, sem):
    return {
        "test_id": test_id,
        "prompt_name": prompt,
        "model": "m1",
        "input": "x",
        "output": output,
        "expected": expected,
        "exact_match": exact,
        "semantic_similarity": sem,
        "score": (exact + sem) / 2,
        "timestamp": "t",
    }


RESULTS = [
    # c1: both right. c2: both wrong.
    # c3: only p2 is exactly right (p1 names the label but adds words).
    row("c1", "p1", "positive", "positive", 1.0, 1.0),
    row("c1", "p2", "positive", "positive", 1.0, 1.0),
    row("c2", "p1", "Mixed", "positive", 0.0, 0.0),
    row("c2", "p2", "", "positive", 0.0, 0.0),
    row("c3", "p1", "negative, clearly", "negative", 0.0, 0.9),
    row("c3", "p2", "negative", "negative", 1.0, 1.0),
]


@pytest.fixture
def files(tmp_path):
    results = tmp_path / "results.json"
    results.write_text(json.dumps(RESULTS))
    cases = tmp_path / "cases.csv"
    cases.write_text(CASES_CSV)
    return str(results), str(cases)


@pytest.fixture
def df(files):
    return ar.mark_correct(ar.load_results(*files))


def test_load_results_joins_difficulty(df):
    assert df.groupby("test_id")["difficulty"].first().to_dict() == {
        "c1": "easy",
        "c2": "hard",
        "c3": "easy",
    }


def test_load_results_without_csv_marks_difficulty_unknown(files):
    df = ar.load_results(files[0])
    assert set(df["difficulty"]) == {"unknown"}


def test_load_results_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"test_id": "c1"}]))
    with pytest.raises(ValueError):
        ar.load_results(str(bad))


def test_accuracy_by_prompt_best_first_and_counts_empty(df):
    table = ar.accuracy_by_prompt(df)
    assert list(table.index) == ["p2", "p1"]
    assert table.loc["p2", "accuracy"] == pytest.approx(2 / 3)
    assert table.loc["p1", "accuracy"] == pytest.approx(1 / 3)
    assert table.loc["p2", "empty_outputs"] == 1


def test_lenient_counts_label_with_extra_text(files):
    df = ar.mark_correct(ar.load_results(*files), lenient=True)
    assert ar.accuracy_by_prompt(df).loc["p1", "accuracy"] == pytest.approx(2 / 3)


def test_accuracy_by_difficulty_ordered(df):
    table = ar.accuracy_by_difficulty(df)
    assert list(table.index) == ["easy", "hard"]
    assert table.loc["easy", "p1"] == 0.5
    assert table.loc["hard", "p1"] == 0.0
    assert table.loc["easy", "cases"] == 2


def test_irreducible_failures_are_cases_every_prompt_fails(df):
    assert ar.irreducible_failures(df) == ["c2"]


def test_cli_reports_recommendation_and_irreducible(files):
    results, cases = files
    result = CliRunner().invoke(ar.main, ["--results", results, "--test-cases", cases])

    assert result.exit_code == 0, result.output
    assert "Failed by ALL 2 prompts (1 case(s))" in result.output
    assert "RECOMMENDATION: use 'p2'" in result.output


def test_cli_works_without_test_cases_file(files, tmp_path):
    result = CliRunner().invoke(
        ar.main,
        ["--results", files[0], "--test-cases", str(tmp_path / "missing.csv")],
    )

    assert result.exit_code == 0, result.output
    assert "difficulty will be 'unknown'" in result.output


def test_cli_defaults_to_newest_run_file(tmp_path, monkeypatch, files):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "runs"
    folder.mkdir()
    run = {"run_id": "r", "model": "m1", "results": RESULTS}
    (folder / "20261216T100000Z_m1.json").write_text(json.dumps({**run, "results": []}))
    (folder / "20261217T100000Z_m1.json").write_text(json.dumps(run))

    result = CliRunner().invoke(ar.main, ["--test-cases", files[1]])

    assert result.exit_code == 0, result.output
    assert "20261217T100000Z_m1.json" in result.output
    assert "RECOMMENDATION: use 'p2'" in result.output


def test_cli_without_any_runs_explains_what_to_do(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(ar.main, [])
    assert result.exit_code != 0
    assert "No runs found in runs/" in result.output

import json

import pytest
from click.testing import CliRunner
from prompt_eval_tool import compare_runs
from test_runs import record


def write_run(path, prompts, records, model="m", cases_hash="aaaa1111"):
    run = {
        "run_id": path.stem,
        "model": model,
        "git": {"commit": "abc1234", "files_uncommitted": False},
        "test_cases": {"file": "c.csv", "hash": cases_hash, "count": 2},
        "prompts": {n: {"hash": h, "text": "t"} for n, h in prompts.items()},
        "results": records,
    }
    path.write_text(json.dumps(run))
    return str(path)


@pytest.fixture
def two_runs(tmp_path):
    folder = tmp_path / "runs"
    folder.mkdir()
    before = write_run(
        folder / "20261216T100000Z_m.json",
        {"one": "h1h1h1h1", "gone": "g1g1g1g1"},
        [record("r1", "one", 0.0), record("r2", "one", 1.0), record("r1", "gone", 1.0)],
    )
    after = write_run(
        folder / "20261217T100000Z_m.json",
        {"one": "h2h2h2h2", "fresh": "f1f1f1f1"},
        [
            record("r1", "one", 1.0),
            record("r2", "one", 1.0),
            record("r1", "fresh", 0.0),
        ],
    )
    return before, after


def run_cli(*args):
    return CliRunner().invoke(compare_runs.main, list(args))


def test_compare_shows_change_and_whether_prompt_text_changed(two_runs):
    result = run_cli(*two_runs)

    assert result.exit_code == 0, result.output
    assert "50.0%" in result.output and "100.0%" in result.output
    assert "+50.0" in result.output
    assert "CHANGED (h1h1h1h1 -> h2h2h2h2)" in result.output
    assert "new" in result.output and "removed" in result.output
    assert "one            r1           ✗ -> ✓" in result.output


def test_compare_warns_when_test_cases_or_model_differ(tmp_path):
    a = write_run(tmp_path / "a.json", {"one": "x"}, [record("r1", "one", 1.0)])
    b = write_run(
        tmp_path / "b.json",
        {"one": "x"},
        [record("r1", "one", 1.0)],
        model="other",
        cases_hash="bbbb2222",
    )

    result = run_cli(a, b)

    assert "Different models" in result.output
    assert "Test cases changed" in result.output


def test_compare_defaults_to_last_two_runs(two_runs, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    result = run_cli()
    assert result.exit_code == 0, result.output
    assert "20261216T100000Z_m.json" in result.output
    assert "20261217T100000Z_m.json" in result.output


def test_compare_needs_two_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "Need at least two runs" in run_cli().output


def test_compare_handles_old_format_files(tmp_path):
    old = tmp_path / "old.json"
    old.write_text(json.dumps([record("r1", "one", 1.0)]))
    new = write_run(tmp_path / "new.json", {"one": "x"}, [record("r1", "one", 1.0)])

    result = run_cli(str(old), new)

    assert result.exit_code == 0, result.output
    assert "unknown (no metadata)" in result.output


def test_list_shows_saved_runs(two_runs, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert "20261217T100000Z_m.json" in run_cli("--list").output

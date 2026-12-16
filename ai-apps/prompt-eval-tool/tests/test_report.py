import json
from importlib import resources
from pathlib import Path

import pytest
from click.testing import CliRunner
from prompt_eval_tool import report
from prompt_eval_tool.runs import LoadedRun
from test_runs import record

CASES = (
    "id,input,expected,category,difficulty\n"
    "r1,a,positive,s,easy\n"
    "r2,b,positive,s,hard\n"
)


def make_run(stamp, p1_hash="h1", records=None, name="2026"):
    return {
        "run_id": f"{stamp}_m",
        "timestamp": f"2026-12-{stamp}T10:00:00+00:00",
        "model": "m",
        "git": {"commit": "abc1234", "files_uncommitted": True},
        "test_cases": {"file": "c.csv", "hash": "cc", "count": 2},
        "prompts": {
            "one": {"hash": p1_hash, "text": "t"},
            "two": {"hash": "h2", "text": "t"},
        },
        "results": records
        or [
            record("r1", "one", 1.0),
            record("r2", "one", 0.0),
            record("r1", "two", 1.0),
            record("r2", "two", 0.0),
        ],
    }


@pytest.fixture
def cases_csv(tmp_path):
    path = tmp_path / "cases.csv"
    path.write_text(CASES)
    return str(path)


def write(folder, run):
    folder.mkdir(exist_ok=True)
    (folder / f"{run['run_id']}.json").write_text(json.dumps(run))


def test_summarize_run_computes_accuracy_by_prompt_and_difficulty():
    loaded = LoadedRun(Path("x.json"), make_run("01"), make_run("01")["results"])
    summary = report.summarize_run(loaded, {"r1": "easy", "r2": "hard"})

    one = summary["prompts"]["one"]
    assert one["accuracy"] == 0.5
    assert one["hash"] == "h1"
    assert one["by_difficulty"] == {
        "easy": {"accuracy": 1.0, "n": 1},
        "hard": {"accuracy": 0.0, "n": 1},
    }
    assert summary["commit"] == "abc1234" and summary["uncommitted"] is True
    assert summary["case_count"] == 2


def test_failed_by_all_lists_cases_no_prompt_gets_right():
    loaded = LoadedRun(Path("x.json"), make_run("01"), make_run("01")["results"])
    summary = report.summarize_run(loaded, {"r1": "easy", "r2": "hard"})

    assert [c["test_id"] for c in summary["failed_by_all"]] == ["r2"]
    assert summary["failed_by_all"][0]["difficulty"] == "hard"
    assert set(summary["failed_by_all"][0]["outputs"]) == {"one", "two"}


def test_old_format_run_still_summarizes():
    loaded = LoadedRun(Path("old.json"), None, [record("r1", "one", 1.0)])
    summary = report.summarize_run(loaded, {})

    assert summary["timestamp"] == "t"  # taken from the records
    assert summary["prompts"]["one"]["hash"] is None
    assert summary["prompts"]["one"]["by_difficulty"] == {
        "unknown": {"accuracy": 1.0, "n": 1}
    }


def test_build_report_data_sorts_runs_and_skips_bad_files(tmp_path, cases_csv):
    folder = tmp_path / "runs"
    write(folder, make_run("09"))
    write(folder, make_run("03"))
    (folder / "broken.json").write_text("{not json")
    (folder / "other.json").write_text(json.dumps({"hello": 1}))

    data, warnings = report.build_report_data(str(folder), cases_csv)

    assert [r["id"][:2] for r in data["runs"]] == ["03", "09"]
    assert len(warnings) == 2
    assert data["runs"][0]["prompts"]["one"]["by_difficulty"]["hard"]["n"] == 1


def test_render_html_embeds_data_and_cannot_be_broken_out_of():
    hostile = "</script><script>alert(1)</script>"
    data = {
        "generated": "now",
        "runs": [{"id": hostile, "prompts": {hostile: {}}}],
    }

    html = report.render_html(data)

    assert "__REPORT_DATA__" not in html
    assert hostile not in html
    assert "\\u003c/script>" in html
    assert html.count("</script>") == 2  # the data block and the page script only


def test_template_ships_with_the_package():
    assert (
        resources.files("prompt_eval_tool").joinpath("report_template.html").is_file()
    )


def test_cli_writes_the_page(tmp_path, cases_csv, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write(tmp_path / "runs", make_run("01"))
    write(tmp_path / "runs", make_run("02", p1_hash="changed"))
    out = tmp_path / "r.html"

    result = CliRunner().invoke(
        report.main, ["--test-cases", cases_csv, "--output", str(out)]
    )

    assert result.exit_code == 0, result.output
    assert "2 run(s)" in result.output
    html = out.read_text()
    assert "Accuracy over time" in html
    assert '"id": "01_m"' in html


def test_cli_without_runs_explains_what_to_do(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(report.main, [])
    assert result.exit_code != 0
    assert "No runs found in runs/" in result.output

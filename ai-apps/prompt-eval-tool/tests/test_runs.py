import json
from datetime import UTC, datetime

import pytest
from prompt_eval_tool import runs
from prompt_eval_tool.runs import build_run, latest_run, list_runs, load_run, save_run

NOW = datetime(2026, 12, 16, 14, 30, 5, tzinfo=UTC)


def record(test_id, prompt, exact):
    return {
        "test_id": test_id,
        "prompt_name": prompt,
        "model": "m",
        "input": "x",
        "output": "o",
        "expected": "positive",
        "exact_match": exact,
        "semantic_similarity": exact,
        "score": exact,
        "timestamp": "t",
    }


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "cases.csv"
    path.write_text("id,input,expected,category,difficulty\nr1,hi,positive,s,e\n")
    return str(path)


@pytest.fixture(autouse=True)
def no_real_git(monkeypatch):
    monkeypatch.setattr(
        runs,
        "git_info",
        lambda paths: {"commit": "abc1234", "files_uncommitted": False},
    )


def make_run(csv_file, prompts=None, results=None, model="m"):
    return build_run(
        model=model,
        prompts_file="prompts.toml",
        prompts=prompts or {"one": "Be brief"},
        test_cases_file=csv_file,
        results=results or [record("r1", "one", 1.0)],
        now=NOW,
    )


def test_run_records_what_produced_it(csv_file):
    run = make_run(csv_file)

    assert run["run_id"] == "20261216T143005Z_m"
    assert run["git"] == {"commit": "abc1234", "files_uncommitted": False}
    assert run["prompts"]["one"]["text"] == "Be brief"
    assert run["test_cases"]["count"] == 1
    assert len(run["prompts"]["one"]["hash"]) == 8


def test_prompt_hash_changes_when_text_changes_not_when_name_does(csv_file):
    a = make_run(csv_file, prompts={"one": "Be brief"})["prompts"]["one"]["hash"]
    b = make_run(csv_file, prompts={"one": "Be very brief"})["prompts"]["one"]["hash"]
    c = make_run(csv_file, prompts={"renamed": "Be brief"})["prompts"]["renamed"][
        "hash"
    ]
    assert a != b
    assert a == c


def test_test_case_hash_changes_when_csv_changes(csv_file, tmp_path):
    before = make_run(csv_file)["test_cases"]["hash"]
    (tmp_path / "cases.csv").write_text(
        "id,input,expected,category,difficulty\nr2,x,negative,s,e\n"
    )
    assert make_run(csv_file)["test_cases"]["hash"] != before


def test_save_never_overwrites_and_load_round_trips(csv_file, tmp_path):
    run = make_run(csv_file)
    first = save_run(run, runs_dir=str(tmp_path / "runs"))
    second = save_run(run, runs_dir=str(tmp_path / "runs"))

    assert first != second
    loaded = load_run(first)
    assert loaded.meta["model"] == "m"
    assert loaded.records == run["results"]


def test_save_to_explicit_path_creates_folders(csv_file, tmp_path):
    target = tmp_path / "nested" / "mine.json"
    assert save_run(make_run(csv_file), str(target)) == target
    assert target.exists()


def test_old_format_file_loads_without_metadata(tmp_path):
    old = tmp_path / "old.json"
    old.write_text(json.dumps([record("r1", "one", 1.0)]))

    loaded = load_run(old)

    assert loaded.meta is None
    assert len(loaded.records) == 1


def test_load_rejects_other_json(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"hello": 1}))
    with pytest.raises(ValueError):
        load_run(bad)


def test_list_and_latest_runs_are_ordered_by_name(tmp_path):
    folder = tmp_path / "runs"
    folder.mkdir()
    for name in [
        "20261216T100000Z_m.json",
        "20261217T090000Z_m.json",
        "20261215T230000Z_m.json",
    ]:
        (folder / name).write_text("[]")

    assert [p.name[:8] for p in list_runs(str(folder))] == [
        "20261215",
        "20261216",
        "20261217",
    ]
    assert latest_run(str(folder)).name.startswith("20261217")
    assert latest_run(str(tmp_path / "missing")) is None


def test_git_info_outside_a_repository_is_none(tmp_path, monkeypatch):
    monkeypatch.undo()  # use the real git_info
    monkeypatch.chdir(tmp_path)
    assert runs.git_info(["x"]) is None

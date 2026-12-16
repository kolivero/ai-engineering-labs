import pytest
from click.testing import CliRunner
from prompt_eval_tool import ab_test
from prompt_eval_tool.prompts import get_prompt, load_prompts


def write(tmp_path, text):
    path = tmp_path / "p.toml"
    path.write_text(text)
    return str(path)


def test_load_prompts_trims_and_keeps_order(tmp_path):
    path = write(
        tmp_path,
        "[prompts]\nb = '''\nLine one\nLine two\n'''\na = \"  short  \"\n",
    )
    prompts = load_prompts(path)
    assert list(prompts) == ["b", "a"]
    assert prompts["b"] == "Line one\nLine two"
    assert prompts["a"] == "short"


def test_repo_prompts_file_is_valid():
    prompts = load_prompts("prompts.toml")
    assert {"v1_basic", "v2_cot", "v3_detailed"} <= set(prompts)


@pytest.mark.parametrize(
    "text, message",
    [
        ("[prompts\n", "not valid TOML"),
        ("title = 'x'\n", r"needs a \[prompts\] table"),
        ("[prompts]\n", r"needs a \[prompts\] table"),
        ("[prompts]\nbad = '   '\n", "'bad'"),
        ("[prompts]\nbad = 3\n", "'bad'"),
    ],
)
def test_load_prompts_rejects_bad_files(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        load_prompts(write(tmp_path, text))


def test_load_prompts_missing_file(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_prompts(str(tmp_path / "nope.toml"))


def test_get_prompt_lists_available_names_when_unknown():
    with pytest.raises(ValueError, match="Available: one, two"):
        get_prompt({"one": "x", "two": "y"}, "three", "p.toml")


def test_ab_cli_reports_unknown_prompt_name(tmp_path, prompts_file):
    result = CliRunner().invoke(
        ab_test.main,
        [
            "stats",
            "--prompts",
            str(prompts_file),
            "--a",
            "one",
            "--b",
            "missing",
            "--db",
            str(tmp_path / "x.db"),
        ],
    )
    assert result.exit_code != 0
    assert "No prompt named 'missing'" in result.output

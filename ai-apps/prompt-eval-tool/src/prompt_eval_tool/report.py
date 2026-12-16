"""Build a single HTML page with charts of accuracy over time from saved runs.

python -m prompt_eval_tool.report            # writes report.html
"""

import csv
import json
import webbrowser
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path

import click

from .runs import RUNS_DIR, LoadedRun, list_runs, load_run

PLACEHOLDER = "__REPORT_DATA__"


def read_difficulties(test_cases_file: str) -> dict[str, str]:
    """Map test id -> difficulty from the CSV (empty if the file is missing)."""
    path = Path(test_cases_file)
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {
            row["id"]: row.get("difficulty") or "unknown" for row in csv.DictReader(f)
        }


def first_line(text: str, width: int = 90) -> str:
    line = text.strip().splitlines()[0] if text.strip() else "(empty)"
    return line if len(line) <= width else line[: width - 1] + "…"


def summarize_run(run: LoadedRun, difficulties: dict[str, str]) -> dict:
    """Everything the page needs from one run, already computed."""
    meta = run.meta or {}
    prompts: dict[str, dict] = {}
    cases: dict[str, list[dict]] = {}

    for r in run.records:
        correct = r["exact_match"] >= 0.5
        difficulty = difficulties.get(r["test_id"], "unknown")
        p = prompts.setdefault(
            r["prompt_name"], {"n": 0, "correct": 0, "by_difficulty": {}}
        )
        p["n"] += 1
        p["correct"] += correct
        bucket = p["by_difficulty"].setdefault(difficulty, [0, 0])
        bucket[0] += correct
        bucket[1] += 1
        cases.setdefault(r["test_id"], []).append(
            {**r, "correct": correct, "difficulty": difficulty}
        )

    saved_prompts = meta.get("prompts") or {}
    for name, p in prompts.items():
        p["accuracy"] = p["correct"] / p["n"]
        p["hash"] = (saved_prompts.get(name) or {}).get("hash")
        p["by_difficulty"] = {
            d: {"accuracy": right / total, "n": total}
            for d, (right, total) in p["by_difficulty"].items()
        }

    failed_by_all = [
        {
            "test_id": test_id,
            "difficulty": rows[0]["difficulty"],
            "expected": rows[0]["expected"],
            "outputs": {r["prompt_name"]: first_line(r["output"] or "") for r in rows},
        }
        for test_id, rows in cases.items()
        if not any(r["correct"] for r in rows)
    ]

    git = meta.get("git") or {}
    stamps = [r["timestamp"] for r in run.records if r.get("timestamp")]
    return {
        "id": meta.get("run_id") or run.path.stem,
        "file": run.path.name,
        "timestamp": meta.get("timestamp") or (min(stamps) if stamps else ""),
        "model": meta.get("model") or run.records[0].get("model") or "unknown",
        "commit": git.get("commit"),
        "uncommitted": bool(git.get("files_uncommitted")),
        "cases_hash": (meta.get("test_cases") or {}).get("hash"),
        "case_count": len(cases),
        "prompts": prompts,
        "failed_by_all": failed_by_all,
    }


def build_report_data(runs_dir: str, test_cases_file: str) -> tuple[dict, list[str]]:
    """Return (page data, warnings about files that were skipped)."""
    difficulties = read_difficulties(test_cases_file)
    runs, warnings = [], []
    for path in list_runs(runs_dir):
        try:
            loaded = load_run(path)
            if not loaded.records:
                raise ValueError("no results")
            runs.append(summarize_run(loaded, difficulties))
        except (OSError, ValueError, KeyError) as exc:
            warnings.append(f"Skipped {path}: {exc}")
    runs.sort(key=lambda r: r["timestamp"])
    generated = datetime.now(UTC).isoformat()
    return {"generated": generated, "runs": runs}, warnings


def render_html(data: dict) -> str:
    template = (
        resources.files("prompt_eval_tool")
        .joinpath("report_template.html")
        .read_text(encoding="utf-8")
    )
    # "<" is escaped so a prompt name or model output can never close the script tag.
    payload = json.dumps(data).replace("<", "\\u003c")
    return template.replace(PLACEHOLDER, payload)


@click.command()
@click.option("--runs-dir", default=RUNS_DIR, show_default=True)
@click.option(
    "--test-cases",
    default="test_cases_reviews.csv",
    show_default=True,
    help="CSV used to look up each case's difficulty",
)
@click.option("--output", default="report.html", show_default=True)
@click.option("--open", "open_browser", is_flag=True, help="Open the page when done")
def main(runs_dir, test_cases, output, open_browser):
    """Write an HTML report with accuracy-over-time charts from the saved runs."""
    data, warnings = build_report_data(runs_dir, test_cases)
    for warning in warnings:
        click.echo(warning, err=True)
    if not data["runs"]:
        raise click.ClickException(
            f"No runs found in {runs_dir}/. Run `python -m prompt_eval_tool` first."
        )
    Path(output).write_text(render_html(data), encoding="utf-8")
    click.echo(f"Report for {len(data['runs'])} run(s) written to {output}")
    if open_browser:
        webbrowser.open(Path(output).resolve().as_uri())


if __name__ == "__main__":
    main()

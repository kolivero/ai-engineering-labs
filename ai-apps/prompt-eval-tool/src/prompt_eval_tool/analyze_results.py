"""Analyze a run file written by `python -m prompt_eval_tool`.

Slices accuracy by prompt version, difficulty level, and individual test case,
then flags the cases that fail under *every* prompt version. Those are the
ones prompt tuning is unlikely to fix.
"""

from pathlib import Path

import click
import pandas as pd

from .runs import latest_run, load_run

REQUIRED_COLUMNS = {
    "test_id",
    "prompt_name",
    "output",
    "expected",
    "exact_match",
    "semantic_similarity",
    "score",
}
DIFFICULTY_ORDER = ["easy", "medium", "hard"]


def load_results(results_file: str, test_cases_file: str | None = None):
    """Load results and add `model`, `difficulty`, `category`, and `correct` columns.

    Difficulty and category are not stored in the results file, so they are
    joined in from the test cases CSV by test id.
    """
    df = pd.DataFrame(load_run(results_file).records)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if df.empty or missing:
        raise ValueError(
            f"{results_file} has no usable results (missing: {sorted(missing)})"
        )

    if "model" not in df:  # results written before the tool recorded the model
        df["model"] = "unknown"
    df["output"] = df["output"].fillna("")

    if test_cases_file:
        cases = pd.read_csv(test_cases_file, dtype=str)
        cases = cases.rename(columns={"id": "test_id"})
        df = df.merge(cases[["test_id", "category", "difficulty"]], how="left")
    for column in ("category", "difficulty"):
        if column not in df:
            df[column] = "unknown"
        df[column] = df[column].fillna("unknown")
    return df


def mark_correct(df, lenient: bool = False):
    """Set `correct`: an exact label match, or (lenient) the label appears unhedged."""
    column = "semantic_similarity" if lenient else "exact_match"
    threshold = 0.9 if lenient else 0.5
    return df.assign(correct=df[column] >= threshold)


def accuracy_by_prompt(df):
    """One row per prompt version, best first."""
    table = df.groupby("prompt_name").agg(
        tests=("test_id", "count"),
        accuracy=("correct", "mean"),
        avg_score=("score", "mean"),
        empty_outputs=("output", lambda s: int((s.str.strip() == "").sum())),
    )
    return table.sort_values(["accuracy", "avg_score"], ascending=False)


def accuracy_by_difficulty(df):
    """Accuracy per difficulty level (rows) and prompt version (columns)."""
    table = df.pivot_table(
        index="difficulty", columns="prompt_name", values="correct", aggfunc="mean"
    )
    table.insert(0, "cases", df.groupby("difficulty")["test_id"].nunique())
    levels = sorted(
        table.index,
        key=lambda d: (
            DIFFICULTY_ORDER.index(d)
            if d in DIFFICULTY_ORDER
            else len(DIFFICULTY_ORDER)
        ),
    )
    return table.loc[levels]


def correctness_by_case(df):
    """Per test case: did each prompt version get it right? Hardest cases first."""
    matrix = df.pivot_table(
        index="test_id", columns="prompt_name", values="correct", aggfunc="mean"
    )
    matrix = matrix >= 0.5
    matrix.insert(0, "difficulty", df.groupby("test_id")["difficulty"].first())
    prompts = [c for c in matrix.columns if c != "difficulty"]
    matrix["failed_by"] = (~matrix[prompts]).sum(axis=1)
    return matrix.sort_values("failed_by", ascending=False, kind="stable")


def irreducible_failures(df):
    """Test ids that every prompt version got wrong."""
    matrix = correctness_by_case(df)
    prompts = [c for c in matrix.columns if c not in ("difficulty", "failed_by")]
    return list(matrix.index[matrix["failed_by"] == len(prompts)])


def _first_line(text: str, width: int = 40) -> str:
    line = text.strip().splitlines()[0] if text.strip() else "(empty)"
    return line if len(line) <= width else line[: width - 1] + "…"


def print_report(df, model: str) -> None:
    prompts = accuracy_by_prompt(df)
    n_prompts = df["prompt_name"].nunique()

    print("\n" + "=" * 70)
    print(f"ANALYSIS: {model}  ({df['test_id'].nunique()} cases, {n_prompts} prompts)")
    print("=" * 70)

    print("\nAccuracy by prompt:")
    print(
        prompts.to_string(
            formatters={
                "accuracy": "{:.1%}".format,
                "avg_score": "{:.3f}".format,
            }
        )
    )
    for name, empty in prompts["empty_outputs"].items():
        if empty:
            print(
                f"  ⚠️  {name}: {empty} empty output(s) "
                "(truncated or refused? check max_tokens)"
            )

    print("\nAccuracy by difficulty:")
    by_difficulty = accuracy_by_difficulty(df)
    formatters = {c: "{:.0%}".format for c in by_difficulty.columns if c != "cases"}
    print(by_difficulty.to_string(formatters=formatters))

    print("\nCases failed by at least one prompt (✓ correct, ✗ wrong):")
    matrix = correctness_by_case(df)
    shown = matrix[matrix["failed_by"] > 0]
    if shown.empty:
        print("  none")
    else:
        symbols = shown.drop(columns=["difficulty", "failed_by"]).map(
            lambda ok: "✓" if ok else "✗"
        )
        symbols.insert(0, "difficulty", shown["difficulty"])
        symbols["failed_by"] = shown["failed_by"]
        print(symbols.to_string())

    stuck = irreducible_failures(df)
    print(f"\nFailed by ALL {n_prompts} prompts ({len(stuck)} case(s)):")
    if not stuck:
        print("  none: every case is solved by at least one prompt version.")
    else:
        for test_id in stuck:
            rows = df[df["test_id"] == test_id]
            first = rows.iloc[0]
            print(f"  {test_id} [{first['difficulty']}] expected '{first['expected']}'")
            for _, row in rows.iterrows():
                print(f"      {row['prompt_name']:<14} -> {_first_line(row['output'])}")
        hard_share = df[df["test_id"].isin(stuck)].groupby("difficulty")["test_id"]
        spread = ", ".join(f"{d}: {s.nunique()}" for d, s in hard_share)
        print(
            f"\n  By difficulty -> {spread}\n"
            "  These fail no matter how the prompt is worded, so more prompt tuning\n"
            "  is unlikely to help. Consider more context or few-shot examples, a\n"
            "  different output schema (e.g. allow a 'mixed' label), or a stronger\n"
            "  model."
        )

    best = prompts.iloc[0]
    tied = prompts[
        (prompts["accuracy"] == best["accuracy"])
        & (prompts["avg_score"] == best["avg_score"])
    ]
    note = f" (tied with {', '.join(tied.index[1:])})" if len(tied) > 1 else ""
    print(
        f"\n✅ RECOMMENDATION: use '{prompts.index[0]}'{note}: "
        f"{best['accuracy']:.1%} accuracy, {best['avg_score']:.3f} avg score"
    )


@click.command()
@click.option(
    "--results",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Run file to analyze (default: the newest file in runs/)",
)
@click.option(
    "--test-cases",
    default="test_cases_reviews.csv",
    type=click.Path(dir_okay=False),
    help="CSV of test cases, used to look up each case's difficulty",
)
@click.option(
    "--lenient",
    is_flag=True,
    help="Count an answer as correct if it names the right label, even with "
    "extra text (default: the output must be exactly the label)",
)
def main(results, test_cases, lenient):
    """Analyze evaluation results by prompt, difficulty, and test case."""
    if results is None:
        results = latest_run()
        if results is None:
            raise click.ClickException(
                "No runs found in runs/. Run `python -m prompt_eval_tool` first, "
                "or pass --results."
            )
    click.echo(f"Run: {results}")
    if not Path(test_cases).exists():
        click.echo(f"Note: {test_cases} not found, difficulty will be 'unknown'.")
        test_cases = None
    try:
        df = mark_correct(load_results(results, test_cases), lenient)
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc

    rule = "label appears, unhedged" if lenient else "output is exactly the label"
    click.echo(f"Correct = {rule}")
    for model, group in df.groupby("model"):
        print_report(group, str(model))


if __name__ == "__main__":
    main()

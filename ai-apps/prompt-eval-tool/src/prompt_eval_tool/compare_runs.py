"""Compare two saved runs, e.g. before and after editing a prompt."""

import click

from .runs import LoadedRun, list_runs, load_run


def accuracy(records: list[dict]) -> dict[str, float]:
    """Exact-match accuracy per prompt name."""
    by_prompt: dict[str, list[bool]] = {}
    for r in records:
        by_prompt.setdefault(r["prompt_name"], []).append(r["exact_match"] >= 0.5)
    return {name: sum(v) / len(v) for name, v in by_prompt.items()}


def prompt_status(name: str, before: LoadedRun, after: LoadedRun) -> str:
    in_before = any(r["prompt_name"] == name for r in before.records)
    in_after = any(r["prompt_name"] == name for r in after.records)
    if not in_before:
        return "new"
    if not in_after:
        return "removed"
    old = ((before.meta or {}).get("prompts") or {}).get(name)
    new = ((after.meta or {}).get("prompts") or {}).get(name)
    if not old or not new:
        return "unknown (no metadata)"
    if old["hash"] == new["hash"]:
        return "unchanged"
    return f"CHANGED ({old['hash']} -> {new['hash']})"


def flipped_cases(
    before: LoadedRun, after: LoadedRun
) -> list[tuple[str, str, bool, bool]]:
    """(prompt, test_id, was_correct, is_correct) for cases whose result changed."""

    def table(run):
        return {
            (r["prompt_name"], r["test_id"]): r["exact_match"] >= 0.5
            for r in run.records
        }

    old, new = table(before), table(after)
    return [
        (prompt, test_id, old[key], new[key])
        for key in old
        if key in new and old[key] != new[key]
        for prompt, test_id in [key]
    ]


def describe(run: LoadedRun) -> str:
    if not run.meta:
        return f"{run.path} (old format, no metadata)"
    git = run.meta.get("git") or {}
    commit = git.get("commit", "no git")
    if git.get("files_uncommitted"):
        commit += "+uncommitted"
    return f"{run.path} ({run.meta['model']}, {commit})"


def print_comparison(before: LoadedRun, after: LoadedRun) -> None:
    click.echo(f"before: {describe(before)}")
    click.echo(f"after:  {describe(after)}\n")

    if before.meta and after.meta:
        if before.meta["model"] != after.meta["model"]:
            click.echo("⚠️  Different models: differences may come from the model.")
        if before.meta["test_cases"]["hash"] != after.meta["test_cases"]["hash"]:
            click.echo("⚠️  Test cases changed: accuracy is not directly comparable.")

    old, new = accuracy(before.records), accuracy(after.records)
    click.echo(f"{'Prompt':<18}{'before':>8}{'after':>8}{'change':>9}  prompt text")
    click.echo("-" * 70)
    for name in dict.fromkeys([*old, *new]):
        was = f"{old[name]:.1%}" if name in old else "-"
        now = f"{new[name]:.1%}" if name in new else "-"
        change = ""
        if name in old and name in new:
            change = f"{(new[name] - old[name]) * 100:+.1f}"
        status = prompt_status(name, before, after)
        click.echo(f"{name:<18}{was:>8}{now:>8}{change:>9}  {status}")

    flips = flipped_cases(before, after)
    if flips:
        click.echo(f"\nCases that changed ({len(flips)}):")
        for prompt, test_id, was, is_now in flips[:20]:
            mark = {True: "✓", False: "✗"}
            click.echo(f"  {prompt:<14} {test_id:<12} {mark[was]} -> {mark[is_now]}")
        if len(flips) > 20:
            click.echo(f"  ... and {len(flips) - 20} more")


@click.command()
@click.argument("runs", nargs=-1, type=click.Path(dir_okay=False))
@click.option("--list", "list_only", is_flag=True, help="List saved runs and exit")
def main(runs, list_only):
    """Compare two runs. With no arguments, compares the last two in runs/.

    Pass two run files to pick which ones: compare_runs OLD.json NEW.json
    """
    if list_only:
        found = list_runs()
        if not found:
            click.echo("No runs saved yet in runs/.")
        for path in found:
            click.echo(path)
        return

    if len(runs) not in (0, 2):
        raise click.UsageError("Pass either two run files or none.")
    if not runs:
        found = list_runs()
        if len(found) < 2:
            raise click.ClickException("Need at least two runs in runs/ to compare.")
        runs = found[-2:]

    try:
        before, after = (load_run(path) for path in runs)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    print_comparison(before, after)


if __name__ == "__main__":
    main()

"""Versioned run files: every evaluation is saved with what produced it.

A run file (`runs/<timestamp>_<model>.json`) holds the results plus the exact
prompt text and hashes, a hash of the test cases, the model, and the git commit.
Prompts keep their names when you edit them, so the hash is what tells two
versions of "v1_basic" apart. Commit `runs/` to keep a history.
"""

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

RUNS_DIR = "runs"


@dataclass
class LoadedRun:
    path: Path
    meta: dict | None  # None for old files that are just a list of results
    records: list[dict]


def short_hash(data: str | bytes) -> str:
    raw = data.encode() if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()[:8]


def git_info(paths: list[str]) -> dict | None:
    """Current commit, and whether the given files differ from it."""

    def git(*args: str) -> str | None:
        done = subprocess.run(["git", *args], capture_output=True, text=True, timeout=5)
        return done.stdout.strip() if done.returncode == 0 else None

    try:
        commit = git("rev-parse", "--short", "HEAD")
        if not commit:
            return None
        status = git("status", "--porcelain", "--", *paths)
    except (OSError, subprocess.SubprocessError):
        return None  # no git, or not a repository
    return {"commit": commit, "files_uncommitted": bool(status)}


def build_run(
    model: str,
    prompts_file: str,
    prompts: dict[str, str],
    test_cases_file: str,
    results: list[dict],
    now: datetime | None = None,
) -> dict:
    now = now or datetime.now(UTC)
    return {
        "run_id": f"{now:%Y%m%dT%H%M%SZ}_{model}",
        "timestamp": now.isoformat(),
        "model": model,
        "git": git_info([prompts_file, test_cases_file]),
        "test_cases": {
            "file": test_cases_file,
            "hash": short_hash(Path(test_cases_file).read_bytes()),
            "count": len({r["test_id"] for r in results}),
        },
        "prompts_file": prompts_file,
        "prompts": {
            name: {"hash": short_hash(text), "text": text}
            for name, text in prompts.items()
        },
        "results": results,
    }


def save_run(run: dict, path: str | None = None, runs_dir: str = RUNS_DIR) -> Path:
    """Write a run to `path`, or to `runs_dir/<run_id>.json` (never overwriting)."""
    if path:
        target = Path(path)
    else:
        target = Path(runs_dir) / f"{run['run_id']}.json"
        n = 1
        while target.exists():  # two runs in the same second
            n += 1
            target = target.with_name(f"{run['run_id']}-{n}.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(run, indent=2), encoding="utf-8")
    return target


def load_run(path: str | Path) -> LoadedRun:
    """Load a run file. Old files (a bare list of results) load without metadata."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return LoadedRun(Path(path), None, data)
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        meta = {k: v for k, v in data.items() if k != "results"}
        return LoadedRun(Path(path), meta, data["results"])
    raise ValueError(f"{path} is not a run file (no 'results' list)")


def list_runs(runs_dir: str = RUNS_DIR) -> list[Path]:
    """Run files, oldest first (names start with a UTC timestamp)."""
    folder = Path(runs_dir)
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


def latest_run(runs_dir: str = RUNS_DIR) -> Path | None:
    runs = list_runs(runs_dir)
    return runs[-1] if runs else None

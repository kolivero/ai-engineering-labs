import subprocess
import sys


def test_module_entry_point_runs_cli():
    result = subprocess.run(
        [sys.executable, "-m", "llm_cli_tool", "--help"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Usage:" in result.stdout
    assert "--model" in result.stdout

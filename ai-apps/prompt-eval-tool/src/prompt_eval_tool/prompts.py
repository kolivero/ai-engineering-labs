"""Load the prompts to compare from a TOML file (see prompts.toml)."""

import tomllib
from pathlib import Path

DEFAULT_PROMPTS_FILE = "prompts.toml"


def load_prompts(path: str = DEFAULT_PROMPTS_FILE) -> dict[str, str]:
    """Return {name: system prompt text} from the file's [prompts] table."""
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"Prompts file not found: {path}") from None
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path} is not valid TOML: {exc}") from exc

    table = data.get("prompts")
    if not isinstance(table, dict) or not table:
        raise ValueError(f"{path} needs a [prompts] table with at least one prompt")

    prompts = {}
    for name, text in table.items():
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Prompt '{name}' in {path} must be non-empty text")
        prompts[name] = text.strip()
    return prompts


def get_prompt(prompts: dict[str, str], name: str, path: str) -> str:
    """Look up one prompt by name, with a helpful error."""
    if name not in prompts:
        raise ValueError(
            f"No prompt named '{name}' in {path}. Available: {', '.join(prompts)}"
        )
    return prompts[name]

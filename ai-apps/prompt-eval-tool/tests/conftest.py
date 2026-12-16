import pytest


@pytest.fixture
def prompts_file(tmp_path):
    """A prompts TOML file with two prompts, "one" and "two"."""
    path = tmp_path / "prompts.toml"
    path.write_text('[prompts]\none = "Be brief"\ntwo = "Be terse"\n')
    return path

import pytest


class FakeEncoding:
    """Stand-in for a tiktoken encoding: one token per whitespace-separated word."""

    def encode(self, text):
        return text.split()


@pytest.fixture
def fake_tiktoken(monkeypatch):
    """Keep token counting offline (tiktoken downloads encodings on first use)."""
    import llm_cli_tool.utils as utils

    monkeypatch.setattr(utils.tiktoken, "encoding_for_model", lambda m: FakeEncoding())
    monkeypatch.setattr(utils.tiktoken, "get_encoding", lambda n: FakeEncoding())

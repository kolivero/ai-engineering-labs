import pytest
from llm_cli_tool import utils
from llm_cli_tool.utils import calculate_cost, count_tokens, format_cost


def test_count_tokens(fake_tiktoken):
    assert count_tokens("hello there world", "gpt-4o") == 3


def test_count_tokens_falls_back_for_unknown_model(fake_tiktoken, monkeypatch):
    def unknown(model):
        raise KeyError(model)

    fallback = utils.tiktoken.get_encoding  # the fake from the fixture
    used = []

    def get_encoding(name):
        used.append(name)
        return fallback(name)

    monkeypatch.setattr(utils.tiktoken, "encoding_for_model", unknown)
    monkeypatch.setattr(utils.tiktoken, "get_encoding", get_encoding)
    assert count_tokens("a b", "claude-3-5-haiku") == 2
    assert used == ["cl100k_base"]


def test_calculate_cost():
    assert calculate_cost(1000, 500, 0.000001, 0.000002) == pytest.approx(0.002)


def test_calculate_cost_zero_tokens():
    assert calculate_cost(0, 0, 1.0, 1.0) == 0


@pytest.mark.parametrize(
    "cost, expected",
    [
        (0.0, "$0.000000"),
        (0.0001234, "$0.000123"),
        (0.001, "$0.0010"),
        (1.23456, "$1.2346"),
    ],
)
def test_format_cost(cost, expected):
    assert format_cost(cost) == expected

MODELS = {
    "gpt-4o-mini": {
        "provider": "openai",
        "context_window": 128_000,
        "cost": {"input": 0.00000015, "output": 0.00000060},
    },
    "gpt-4o": {
        "provider": "openai",
        "context_window": 128_000,
        "cost": {"input": 0.0000025, "output": 0.00001},
    },
    "claude-haiku-5-5": {
        "provider": "anthropic",
        "context_window": 1_000_000,
        "cost": {
            "input": 0.0000001,
            "output": 0.0000005,
        },  # $0.10 / $0.50 per 1M (prompts up to 100K)
    },
    "claude-sonnet-5-5": {
        "provider": "anthropic",
        "context_window": 1_000_000,
        "cost": {"input": 0.000002, "output": 0.00001},  # $2 / $10 per 1M
    },
}

DEFAULT_MODEL = "claude-haiku-5-5"

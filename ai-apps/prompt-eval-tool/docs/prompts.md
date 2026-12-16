# Prompts and models

How to change what is tested. Back to the [README](../README.md).

## Prompts

The prompts live in [prompts.toml](../prompts.toml), not in the code:

```toml
[prompts]

v1_basic = "Classify the sentiment: positive, negative, or neutral"

v4_examples = '''
You classify hospitality reviews as positive, negative, or neutral.
Return only the label.
'''
```

- **Change a prompt:** edit its text. The next run uses it.
- **Add a prompt:** add a `name = "text"` line under `[prompts]`. The next run compares it with the others.
- **Remove a prompt:** delete its entry.
- **Use another file:** pass `--prompts path/to/file.toml` to the evaluation and to the `ab_test` commands.

Names appear in the results and the comparison table, so keep them short and unique. Every run is saved to its own file, so editing a prompt and rerunning keeps the earlier results. Editing a prompt's text also starts a new [A/B experiment](ab-test.md), so old results are not mixed with the new wording. See [versioning](versioning.md).

## Models

```bash
python -m prompt_eval_tool                               # default: claude-haiku-5-5
python -m prompt_eval_tool --model gpt-4o-mini           # OpenAI
python -m prompt_eval_tool --model claude-sonnet-5-5 --output sonnet.json   # choose the file name
```

The model is picked from `--model`, then `LLM_MODEL` in `.env`, then the default in `config.py`. Add a model by adding an entry to `MODELS` in `src/prompt_eval_tool/config.py`.

OpenAI models need `OPENAI_API_KEY` and Claude models need `ANTHROPIC_API_KEY`, both set in `.env`. Claude models are called without a `temperature` setting because current Claude models reject it.

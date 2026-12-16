from dataclasses import asdict

import click
from dotenv import load_dotenv

from .config import DEFAULT_MODEL, MODELS
from .evaluation_system import ReviewClassifierEvaluator
from .llm_client import LLMClient
from .prompts import DEFAULT_PROMPTS_FILE, load_prompts
from .runs import build_run, save_run

load_dotenv()


@click.command()
@click.option(
    "--model",
    default=None,
    type=click.Choice(list(MODELS.keys())),
    help=f"Model to evaluate with (default: $LLM_MODEL, else {DEFAULT_MODEL})",
)
@click.option(
    "--test-cases",
    default="test_cases_reviews.csv",
    type=click.Path(exists=True, dir_okay=False),
    help="CSV file of test cases",
)
@click.option(
    "--prompts",
    default=DEFAULT_PROMPTS_FILE,
    show_default=True,
    type=click.Path(dir_okay=False),
    help="TOML file with the prompts to compare",
)
@click.option(
    "--output",
    default=None,
    help="Write the run to this file (default: runs/<timestamp>_<model>.json)",
)
def main(model, test_cases, prompts, output):
    """Evaluate the prompts in a TOML file against a CSV of test cases."""
    try:
        prompt_texts = load_prompts(prompts)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    client = LLMClient(model)
    evaluator = ReviewClassifierEvaluator(client)
    cases = evaluator.load_test_cases(test_cases)
    click.echo(
        f"Using model: {client.model} "
        f"({len(cases)} test cases, {len(prompt_texts)} prompts from {prompts})"
    )

    summaries = []
    for prompt_name, system_prompt in prompt_texts.items():
        click.echo(f"\nEvaluating {prompt_name}...")
        summary = evaluator.evaluate_prompt(prompt_name, system_prompt, cases)
        summaries.append(summary)
        click.echo(f"  ✅ {summary['total_tests']} tests completed")

    evaluator.compare_prompts(summaries)

    for prompt_name in prompt_texts:
        evaluator.print_failures(prompt_name)

    run = build_run(
        model=client.model,
        prompts_file=prompts,
        prompts=prompt_texts,
        test_cases_file=test_cases,
        results=[asdict(r) for r in evaluator.results],
    )
    click.echo(f"\n📊 Run saved to {save_run(run, output)}")

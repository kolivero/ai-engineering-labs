import csv
import string
from dataclasses import dataclass
from datetime import datetime

LABELS = ("positive", "negative", "neutral")


# Named EvalCase (not TestCase) so pytest doesn't try to collect it as a test class.
@dataclass
class EvalCase:
    id: str
    input: str
    expected: str
    category: str
    difficulty: str


@dataclass
class EvaluationResult:
    test_id: str
    prompt_name: str
    model: str
    input: str
    output: str
    expected: str
    exact_match: float
    semantic_similarity: float
    score: float
    timestamp: str


def normalize(text: str) -> str:
    """Lowercase, trim whitespace/punctuation ("Positive." -> "positive")."""
    return text.strip().strip(string.punctuation + string.whitespace).lower()


def score_output(output: str, expected: str) -> tuple[float, float]:
    """Return (exact_match, semantic_similarity) for a model output."""
    out, exp = normalize(output), normalize(expected)

    if out == exp:
        return 1.0, 1.0
    if exp in out:
        # The right label appears, but so does another one: the answer is hedged.
        hedged = any(label != exp and label in out for label in LABELS)
        return 0.0, 0.5 if hedged else 0.9
    return 0.0, 0.0


class ReviewClassifierEvaluator:
    def __init__(self, client):
        """`client` is anything with LLMClient.complete() and a `model` attribute."""
        self.client = client
        self.results: list[EvaluationResult] = []

    def load_test_cases(self, csv_file: str) -> list[EvalCase]:
        """Load test cases from CSV."""
        with open(csv_file, newline="", encoding="utf-8") as f:
            return [EvalCase(**row) for row in csv.DictReader(f)]

    def evaluate_prompt(
        self,
        prompt_name: str,
        system_prompt: str,
        test_cases: list[EvalCase],
    ) -> dict:
        """Evaluate a single prompt."""
        if not test_cases:
            raise ValueError("No test cases to evaluate")

        results = []
        for test in test_cases:
            output, _, _ = self.client.complete(
                test.input, system=system_prompt, temperature=0.3
            )
            output = output.strip()
            exact_match, semantic_sim = score_output(output, test.expected)

            result = EvaluationResult(
                test_id=test.id,
                prompt_name=prompt_name,
                model=self.client.model,
                input=test.input,
                output=output,
                expected=test.expected,
                exact_match=exact_match,
                semantic_similarity=semantic_sim,
                score=(exact_match + semantic_sim) / 2,
                timestamp=datetime.now().isoformat(),
            )
            results.append(result)
            self.results.append(result)

        return {
            "prompt_name": prompt_name,
            "total_tests": len(results),
            "exact_match_accuracy": sum(r.exact_match > 0.5 for r in results)
            / len(results),
            "average_score": sum(r.score for r in results) / len(results),
            "results": results,
        }

    def compare_prompts(self, summaries: list[dict]):
        """Compare multiple prompts."""
        print("\n" + "=" * 70)
        print(f"PROMPT COMPARISON RESULTS ({self.client.model})")
        print("=" * 70)
        print(f"{'Prompt':<20} {'Accuracy':<15} {'Avg Score':<15} {'Status'}")
        print("-" * 70)

        medals = ["🥇 BEST", "🥈", "🥉"]
        ranked = sorted(summaries, key=lambda s: s["average_score"], reverse=True)
        for i, summary in enumerate(ranked):
            status = medals[i] if i < len(medals) else ""
            print(
                f"{summary['prompt_name']:<20} "
                f"{summary['exact_match_accuracy']:.1%}{'':<8} "
                f"{summary['average_score']:.3f}{'':<10} "
                f"{status}"
            )

        print("-" * 70)

    def print_failures(self, prompt_name: str, num: int = 3):
        """Show failing cases for a prompt."""
        failures = [
            r for r in self.results if r.prompt_name == prompt_name and r.score < 0.5
        ]

        if not failures:
            print(f"\n✅ No failures for {prompt_name}!")
            return

        print(f"\n❌ Failures for {prompt_name} ({len(failures)} total):\n")

        for i, failure in enumerate(failures[:num]):
            print(f"Test {i + 1}: {failure.test_id}")
            print(f"  Input:    {failure.input[:60]}...")
            print(f"  Expected: {failure.expected}")
            print(f"  Got:      {failure.output}")
            print(f"  Score:    {failure.score:.1%}\n")

import re
from llm_benchmarks.model.model import OpenRouterPrompt
from dataclasses import dataclass

# Regex to extract the final numerical answer from GSM8K ground truth
GSM8K_ANSWER_REGEX = r"#### (\d+\.?\d*)"


def extract_gsm8k_answer(answer_str: str) -> str | None:
    """Extracts the final numerical answer from a GSM8K ground truth string."""
    match = re.search(GSM8K_ANSWER_REGEX, answer_str)
    if match:
        return match.group(1)
    return None


@dataclass
class Gsm8kResult:
    """Data class to hold the results of a single GSM8K benchmark example."""

    question: str
    model_response: str
    extracted_model_answer: str | None
    true_answer: str | None
    is_correct: bool | None


class GSM8KSolver:
    def __init__(self, model_name: str, prompt_template: str):
        self.model = OpenRouterPrompt(prompt=prompt_template, model=model_name)
        self.prompt_template = prompt_template

    def solve(self, example: dict, verbose: bool = False) -> Gsm8kResult:
        """Runs a single GSM8K example, prints verbose output, and returns a result object."""
        question = example["question"]
        true_answer_full = example["answer"]

        true_answer_extracted = extract_gsm8k_answer(true_answer_full)

        if true_answer_extracted is None:
            if verbose:
                print(f"Warning: Could not extract ground truth answer. Skipping.")
                print(f"  Question: {question}")
                print(f"  Full Ground Truth: {true_answer_full}")
            return Gsm8kResult(
                question=question,
                model_response="",
                extracted_model_answer=None,
                true_answer=None,
                is_correct=None,
            )

        if verbose:
            print(f"\n--- Example ---")
            print(f"Question: {question}")
            print(f"Ground Truth Answer (Full): {true_answer_full}")
            print(f"Ground Truth Answer (Extracted): {true_answer_extracted}")

        # Prompt the model
        model_response = self.model.execute_prompt(content=question)

        # Extract the answer from the model's response
        match = re.search(r"The final answer is (\d+\.?\d*)\b", model_response)
        model_answer_extracted = match.group(1) if match else None

        if verbose:
            print(f"Model Response: {model_response}")
            print(f"Model's Predicted Answer (Extracted): {model_answer_extracted}")

        is_correct = model_answer_extracted == true_answer_extracted

        if verbose:
            print(f"Result: {'CORRECT' if is_correct else 'INCORRECT'}")

        return Gsm8kResult(
            question=question,
            model_response=model_response,
            extracted_model_answer=model_answer_extracted,
            true_answer=true_answer_extracted,
            is_correct=is_correct,
        )

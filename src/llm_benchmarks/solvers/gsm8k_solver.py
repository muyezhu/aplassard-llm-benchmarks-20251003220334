from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from llm_benchmarks.model.model import OpenRouterPrompt

__all__ = ["GSM8KSolver", "GSM8KResult"]

GSM8K_GROUND_TRUTH_REGEX = r"#### (\d+\.?\d*)"
GSM8K_MODEL_REGEX = r"The final answer is (\d+\.?\d*)\b"


@dataclass
class GSM8KResult:
    """Container for a single GSM8K evaluation result."""

    question: str
    ground_truth_full: str
    ground_truth_answer: Optional[str]
    model_response: str
    model_answer: Optional[str]

    @property
    def is_correct(self) -> bool:
        return (
            self.ground_truth_answer is not None
            and self.model_answer is not None
            and self.ground_truth_answer == self.model_answer
        )


class GSM8KSolver:
    def __init__(self, model_name: str, prompt_template: str):
        self.model = OpenRouterPrompt(prompt=prompt_template, model=model_name)
        self.prompt_template = prompt_template

    def solve(
        self,
        question: str,
        ground_truth_full: str,
        *,
        verbose: bool = False,
        example_number: Optional[int] = None,
        total_examples: Optional[int] = None,
    ) -> Optional[GSM8KResult]:
        ground_truth_answer = self._extract_ground_truth_answer(ground_truth_full)

        if ground_truth_answer is None:
            print("Warning: Could not extract ground truth answer. Skipping example.")
            if verbose:
                print(f"  Question: {question}")
                print(f"  Full Ground Truth: {ground_truth_full}")
            return None

        if verbose:
            if example_number is not None and total_examples is not None:
                header = f"\n--- Example {example_number}/{total_examples} ---"
            elif example_number is not None:
                header = f"\n--- Example {example_number} ---"
            else:
                header = "\n--- Example ---"
            print(header)
            print(f"Question: {question}")
            print(f"Ground Truth Answer (Full): {ground_truth_full}")
            print(f"Ground Truth Answer (Extracted): {ground_truth_answer}")

        model_response = self.model.execute_prompt(content=question)
        model_answer = self._extract_model_answer(model_response)

        result = GSM8KResult(
            question=question,
            ground_truth_full=ground_truth_full,
            ground_truth_answer=ground_truth_answer,
            model_response=model_response,
            model_answer=model_answer,
        )

        if verbose:
            print(f"Model Response: {model_response}")
            print(f"Model's Predicted Answer (Extracted): {model_answer}")
            print("Result: CORRECT" if result.is_correct else "Result: INCORRECT")

        return result

    def __call__(self, question: str, ground_truth_full: str, **kwargs) -> Optional[GSM8KResult]:
        return self.solve(question, ground_truth_full, **kwargs)

    @staticmethod
    def _extract_ground_truth_answer(answer_str: str) -> Optional[str]:
        match = re.search(GSM8K_GROUND_TRUTH_REGEX, answer_str)
        if match:
            return match.group(1)
        return None

    @staticmethod
    def _extract_model_answer(response: str) -> Optional[str]:
        match = re.search(GSM8K_MODEL_REGEX, response)
        if match:
            return match.group(1)
        return None

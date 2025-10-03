import re
from dataclasses import dataclass
from typing import Optional
from llm_benchmarks.model.model import OpenRouterPrompt
from llm_benchmarks.data import GSM8KDataset


@dataclass
class GSM8KResult:
    """Container for GSM8K benchmark result."""
    question: str
    ground_truth_full: str
    ground_truth_extracted: Optional[str]
    model_response: str
    model_answer_extracted: Optional[str]
    is_correct: bool


class GSM8KSolver:
    # Regex to extract the final numerical answer from GSM8K ground truth
    GSM8K_ANSWER_REGEX = r"#### (\d+\.?\d*)"
    
    def __init__(self, model_name: str, prompt_template: str):
        self.model = OpenRouterPrompt(prompt=prompt_template, model=model_name)
        self.prompt_template = prompt_template
        self.model_name = model_name

    def extract_ground_truth_answer(self, answer_str: str) -> Optional[str]:
        """Extract the numerical answer from GSM8K ground truth format."""
        match = re.search(self.GSM8K_ANSWER_REGEX, answer_str)
        if match:
            return match.group(1)
        return None
    
    def extract_model_answer(self, response: str) -> Optional[str]:
        """Extract the numerical answer from model's response."""
        # This regex looks for a number (integer or decimal)
        # that follows "The final answer is " and stops at a word boundary.
        match = re.search(r"The final answer is (\d+\.?\d*)\b", response)
        if match:
            return match.group(1)
        return None

    def solve(self, question: str) -> str:
        """Get model's response for a question."""
        response = self.model.execute_prompt(content=question)
        return response
    
    def evaluate_example(self, example: dict, verbose: bool = False, example_num: Optional[int] = None, total_num: Optional[int] = None) -> Optional[GSM8KResult]:
        """Evaluate a single example from the dataset."""
        question = example["question"]
        true_answer_full = example["answer"]
        
        # Extract ground truth answer
        true_answer_extracted = self.extract_ground_truth_answer(true_answer_full)
        
        if true_answer_extracted is None:
            if verbose:
                print(f"Warning: Could not extract ground truth answer for example{' ' + str(example_num) if example_num else ''}. Skipping.")
                print(f"  Question: {question}")
                print(f"  Full Ground Truth: {true_answer_full}")
            return None
        
        if verbose and example_num and total_num:
            print(f"\n--- Example {example_num}/{total_num} ---")
            print(f"Question: {question}")
            print(f"Ground Truth Answer (Full): {true_answer_full}")
            print(f"Ground Truth Answer (Extracted): {true_answer_extracted}")
        
        # Get model's response
        model_response = self.solve(question)
        model_answer = self.extract_model_answer(model_response)
        
        if verbose:
            print(f"Model Response: {model_response}")
            print(f"Model's Predicted Answer (Extracted): {model_answer}")
        
        # Check if correct
        is_correct = model_answer == true_answer_extracted
        
        if verbose:
            print(f"Result: {'CORRECT' if is_correct else 'INCORRECT'}")
        
        return GSM8KResult(
            question=question,
            ground_truth_full=true_answer_full,
            ground_truth_extracted=true_answer_extracted,
            model_response=model_response,
            model_answer_extracted=model_answer,
            is_correct=is_correct
        )
    
    def run_benchmark(self, dataset: GSM8KDataset, num_examples: int = -1, verbose: bool = False) -> list[GSM8KResult]:
        """Run the benchmark on the dataset."""
        results = []
        
        num_to_run = len(dataset) if num_examples == -1 else min(num_examples, len(dataset))
        
        if num_to_run == 0:
            print("No examples to run. The dataset might be empty or num_examples is 0.")
            return results
        
        print(f"Running benchmark on {num_to_run} examples with model: {self.model_name}...")
        
        for i in range(num_to_run):
            example = dataset[i]
            result = self.evaluate_example(
                example, 
                verbose=verbose, 
                example_num=len(results) + 1,
                total_num=num_to_run
            )
            
            if result:
                results.append(result)
            
            # Print progress periodically if not verbose
            if not verbose and (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{num_to_run} examples...")
        
        # Print summary
        if results:
            correct_count = sum(1 for r in results if r.is_correct)
            accuracy = (correct_count / len(results)) * 100
            print("\n--- Benchmark Summary ---")
            print(f"Total examples processed: {len(results)}")
            print(f"Correct answers: {correct_count}")
            print(f"Accuracy: {accuracy:.2f}%")
        else:
            print("\nNo examples were processed that had extractable ground truth answers.")
        
        return results

    def __call__(self, question: str) -> str:
        """Backward compatibility - just return the response."""
        return self.solve(question)

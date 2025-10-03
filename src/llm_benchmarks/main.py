import argparse
import os
from dotenv import load_dotenv

from .data import GSM8KDataset  # Adjusted import
from .solvers import GSM8KSolver

# Load environment variables from .env file
load_dotenv()

DEFAULT_PROMPT_TEMPLATE = """Question: {content}

Please provide a step-by-step solution and end your response with the phrase 'The final answer is X' where X is the numerical answer."""


def main():
    parser = argparse.ArgumentParser(description="Run GSM8K benchmark.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="mistralai/mistral-7b-instruct",
        help="Name of the model to use from OpenRouter.",
    )
    parser.add_argument(
        "--prompt_template",
        type=str,
        default=DEFAULT_PROMPT_TEMPLATE,
        help="Prompt template to use. Must include '{content}'.",
    )
    parser.add_argument(
        "--num_examples",
        type=int,
        default=10,
        help="Number of examples to run from the test set. Set to -1 to run all.",
    )
    parser.add_argument(
        "--data_split",
        type=str,
        default="test",
        choices=["train", "test"],
        help="Dataset split to use for benchmarking.",
    )
    parser.add_argument(
        "--data_config",
        type=str,
        default="main",
        choices=["main", "socratic"],
        help="Dataset configuration to use.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed information for each example.",
    )

    args = parser.parse_args()

    if not os.getenv("OPENROUTER_API_KEY"):
        print("Error: OPENROUTER_API_KEY environment variable not set.")
        print("Please set it in your .env file or environment.")
        return

    print(
        f"Loading GSM8K dataset (split: {args.data_split}, config: {args.data_config})..."
    )
    try:
        dataset = GSM8KDataset(split=args.data_split, config=args.data_config)
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    print(f"Initializing GSM8KSolver with model: {args.model_name}...")
    solver = GSM8KSolver(
        model_name=args.model_name, prompt_template=args.prompt_template
    )

    correct_answers = 0
    total_examples = 0

    num_to_run = (
        len(dataset)
        if args.num_examples == -1
        else min(args.num_examples, len(dataset))
    )

    if num_to_run == 0:
        print("No examples to run. The dataset might be empty or num_examples is 0.")
        return

    print(f"Running benchmark on {num_to_run} examples...")

    for i in range(num_to_run):
        example = dataset[i]
        question = example["question"]
        true_answer_full = example["answer"]

        result = solver.solve(
            question,
            true_answer_full,
            verbose=args.verbose,
            example_number=total_examples + 1,
            total_examples=num_to_run,
        )

        if result is None:
            continue

        total_examples += 1

        if result.is_correct:
            correct_answers += 1

        # Optional: Print progress periodically if not verbose
        if not args.verbose and (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{num_to_run} examples...")

    if total_examples > 0:
        accuracy = (correct_answers / total_examples) * 100
        print("\n--- Benchmark Summary ---")
        print(f"Total examples processed: {total_examples}")
        print(f"Correct answers: {correct_answers}")
        print(f"Accuracy: {accuracy:.2f}%")
    else:
        print("\nNo examples were processed that had extractable ground truth answers.")


if __name__ == "__main__":
    main()

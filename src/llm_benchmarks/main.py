import argparse
import os
from dotenv import load_dotenv

from .data import GSM8KDataset  # Adjusted import
from .solvers import GSM8KSolver  # Adjusted import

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

    # Delegate the entire benchmark execution to the solver
    results = solver.run_benchmark(
        dataset=dataset,
        num_examples=args.num_examples,
        verbose=args.verbose
    )
    
    # The solver already prints the summary, so we just return the results
    return results


if __name__ == "__main__":
    main()

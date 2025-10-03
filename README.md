# llm-benchmarks

A benchmarking tool for evaluating Large Language Models (LLMs) on various tasks.

## Features

- Benchmark LLMs on GSM8K dataset
- Support for multiple models via OpenRouter API
- Caching system to avoid redundant API calls
- Customizable prompts
- Random data shuffling for unbiased sampling

## Usage

### Basic Usage

```bash
python -m llm_benchmarks --model-name "mistralai/mistral-7b-instruct" --num-examples 10
```

### Shuffle Data

To randomly shuffle the dataset before selecting examples (useful for getting a random sample instead of always the first N examples):

```bash
python -m llm_benchmarks --num-examples 10 --shuffle
```

This will randomly select 10 examples from the dataset instead of taking the first 10.

### Command Line Options

- `--model-name`: Name of the model to use from OpenRouter (default: mistralai/mistral-7b-instruct)
- `--prompt`: Prompt template to use (default: default)
- `--num-examples`: Number of examples to run (-1 for all, default: 10)
- `--data-split`: Dataset split to use (train/test, default: test)
- `--data-config`: Dataset configuration (main/socratic, default: main)
- `--log-level`: Logging level (DEBUG/INFO/WARNING/ERROR/CRITICAL, default: INFO)
- `--no-cache`: Disable result caching
- `--shuffle`: Randomly shuffle the data before processing examples

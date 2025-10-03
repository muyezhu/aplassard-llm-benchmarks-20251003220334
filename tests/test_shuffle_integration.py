"""
Integration tests for the shuffle functionality.
"""

import pytest
from unittest import mock
import random
import sys
import os

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from llm_benchmarks.main import run_benchmarks
from llm_benchmarks.data import GSM8KDataset


class MockArgs:
    """Mock arguments for testing."""
    def __init__(self, shuffle=False, num_examples=5):
        self.shuffle = shuffle
        self.num_examples = num_examples
        self.no_cache = True
        self.model_name = "test-model"
        self.prompt = "default"
        self.data_split = "test"
        self.data_config = "main"
        self.log_level = "INFO"


class MockSolver:
    """Mock solver that tracks which examples were processed."""
    def __init__(self):
        self.processed_indices = []
        self.processed_questions = []
    
    def solve(self, question, true_answer_full):
        # Track what questions were processed
        self.processed_questions.append(question)
        
        # Create a mock result
        class MockResult:
            def __init__(self, q, a):
                self.question = q
                self.true_answer_full = a
                self.extracted_true_answer = "42"  # Mock extracted answer
                self.extracted_model_answer = "42"  # Assume always correct
                self.model_response = "Mock response"
        
        return MockResult(question, true_answer_full)


@mock.patch('llm_benchmarks.main.GSM8KDataset')
def test_shuffle_changes_order(mock_dataset_class):
    """Test that shuffle actually changes the order of examples processed."""
    
    # Create a mock dataset with predictable data
    mock_dataset = mock.MagicMock()
    mock_dataset.__len__.return_value = 10
    mock_dataset.__getitem__.side_effect = lambda idx: {
        "question": f"Question {idx}",
        "answer": f"Answer {idx}"
    }
    mock_dataset_class.return_value = mock_dataset
    
    # Create mock logger
    mock_logger = mock.MagicMock()
    
    # Test without shuffle
    args_no_shuffle = MockArgs(shuffle=False, num_examples=5)
    solver_no_shuffle = MockSolver()
    
    # Capture the questions processed without shuffle
    run_benchmarks(args_no_shuffle, mock_logger, mock_dataset, solver_no_shuffle)
    questions_no_shuffle = solver_no_shuffle.processed_questions.copy()
    
    # Test with shuffle (using a fixed seed for reproducibility)
    random.seed(42)
    args_shuffle = MockArgs(shuffle=True, num_examples=5)
    solver_shuffle = MockSolver()
    
    # Capture the questions processed with shuffle
    run_benchmarks(args_shuffle, mock_logger, mock_dataset, solver_shuffle)
    questions_shuffle = solver_shuffle.processed_questions.copy()
    
    # Verify that both processed the same number of examples
    assert len(questions_no_shuffle) == 5
    assert len(questions_shuffle) == 5
    
    # Verify that without shuffle, we get the first 5 examples in order
    expected_no_shuffle = [f"Question {i}" for i in range(5)]
    assert questions_no_shuffle == expected_no_shuffle
    
    # Verify that with shuffle, the order is different
    assert questions_shuffle != expected_no_shuffle
    
    # Verify that the shuffled questions are still from the dataset
    for q in questions_shuffle:
        assert q.startswith("Question ")
        idx = int(q.split()[1])
        assert 0 <= idx < 10


@mock.patch('llm_benchmarks.main.GSM8KDataset')
def test_shuffle_with_all_examples(mock_dataset_class):
    """Test that shuffle works correctly when num_examples == -1 (all examples)."""
    
    # Create a mock dataset
    mock_dataset = mock.MagicMock()
    mock_dataset.__len__.return_value = 10
    mock_dataset.__getitem__.side_effect = lambda idx: {
        "question": f"Question {idx}",
        "answer": f"Answer {idx}"
    }
    mock_dataset_class.return_value = mock_dataset
    
    # Create mock logger
    mock_logger = mock.MagicMock()
    
    # Test with shuffle and all examples
    random.seed(123)
    args = MockArgs(shuffle=True, num_examples=-1)
    solver = MockSolver()
    
    run_benchmarks(args, mock_logger, mock_dataset, solver)
    
    # Verify all examples were processed
    assert len(solver.processed_questions) == 10
    
    # Verify all unique questions are present
    question_indices = [int(q.split()[1]) for q in solver.processed_questions]
    assert set(question_indices) == set(range(10))
    
    # Verify they're not in the original order
    assert question_indices != list(range(10))


@mock.patch('llm_benchmarks.main.GSM8KDataset')  
def test_shuffle_logging(mock_dataset_class):
    """Test that shuffle logs appropriate message when enabled."""
    
    # Create a mock dataset
    mock_dataset = mock.MagicMock()
    mock_dataset.__len__.return_value = 10
    mock_dataset.__getitem__.side_effect = lambda idx: {
        "question": f"Question {idx}",
        "answer": f"Answer {idx}"
    }
    mock_dataset_class.return_value = mock_dataset
    
    # Create mock logger
    mock_logger = mock.MagicMock()
    
    # Test with shuffle enabled
    args = MockArgs(shuffle=True, num_examples=5)
    solver = MockSolver()
    
    run_benchmarks(args, mock_logger, mock_dataset, solver)
    
    # Check that the shuffle log message was called
    mock_logger.info.assert_any_call("Data has been shuffled randomly.")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
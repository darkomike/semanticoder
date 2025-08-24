"""
Test fixtures and utilities for SemantiCoder tests.

This module provides reusable test data and helper functions.
"""

import pytest
import torch
from pathlib import Path
import yaml
import tempfile

from semanticoder.config import ModelConfig, TrainingConfig, MutationConfig


# Sample code fixtures
@pytest.fixture
def sample_javascript_code():
    """Sample JavaScript code for testing."""
    return """
function calculateSum(a, b) {
    if (a < 0 || b < 0) {
        throw new Error('Negative numbers not allowed');
    }
    
    const result = a + b;
    
    if (result > 1000) {
        console.warn('Result is very large:', result);
    }
    
    return result;
}

function findMax(numbers) {
    if (!Array.isArray(numbers) || numbers.length === 0) {
        return null;
    }
    
    let max = numbers[0];
    for (let i = 1; i < numbers.length; i++) {
        if (numbers[i] > max) {
            max = numbers[i];
        }
    }
    
    return max;
}

class Calculator {
    constructor() {
        this.history = [];
    }
    
    add(a, b) {
        const result = calculateSum(a, b);
        this.history.push({operation: 'add', operands: [a, b], result});
        return result;
    }
    
    getHistory() {
        return this.history.slice();
    }
    
    clear() {
        this.history = [];
    }
}

module.exports = {
    calculateSum,
    findMax,
    Calculator
};
"""


@pytest.fixture
def sample_typescript_code():
    """Sample TypeScript code for testing."""
    return """
interface User {
    id: number;
    name: string;
    email: string;
    age?: number;
}

interface ApiResponse<T> {
    data: T;
    status: 'success' | 'error';
    message?: string;
}

class UserService {
    private users: User[] = [];
    
    constructor(private apiUrl: string) {}
    
    async fetchUser(id: number): Promise<ApiResponse<User>> {
        try {
            const response = await fetch(`${this.apiUrl}/users/${id}`);
            
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            
            const user: User = await response.json();
            
            if (!this.isValidUser(user)) {
                return {
                    data: null as any,
                    status: 'error',
                    message: 'Invalid user data received'
                };
            }
            
            return {
                data: user,
                status: 'success'
            };
        } catch (error) {
            return {
                data: null as any,
                status: 'error',
                message: error instanceof Error ? error.message : 'Unknown error'
            };
        }
    }
    
    private isValidUser(user: any): user is User {
        return typeof user === 'object' &&
               typeof user.id === 'number' &&
               typeof user.name === 'string' &&
               typeof user.email === 'string' &&
               user.email.includes('@');
    }
    
    addUser(user: Omit<User, 'id'>): User {
        const newUser: User = {
            ...user,
            id: Math.max(0, ...this.users.map(u => u.id)) + 1
        };
        
        this.users.push(newUser);
        return newUser;
    }
    
    updateUser(id: number, updates: Partial<User>): User | null {
        const userIndex = this.users.findIndex(u => u.id === id);
        
        if (userIndex === -1) {
            return null;
        }
        
        this.users[userIndex] = { ...this.users[userIndex], ...updates };
        return this.users[userIndex];
    }
    
    deleteUser(id: number): boolean {
        const initialLength = this.users.length;
        this.users = this.users.filter(u => u.id !== id);
        return this.users.length < initialLength;
    }
    
    getAllUsers(): User[] {
        return this.users.slice();
    }
}

export { User, ApiResponse, UserService };
"""


@pytest.fixture
def mock_ast_data():
    """Mock AST data for testing."""
    return {
        "type": "Program",
        "body": [
            {
                "type": "FunctionDeclaration",
                "id": {"type": "Identifier", "name": "testFunction"},
                "params": [
                    {"type": "Identifier", "name": "a"},
                    {"type": "Identifier", "name": "b"}
                ],
                "body": {
                    "type": "BlockStatement",
                    "body": [
                        {
                            "type": "ReturnStatement",
                            "argument": {
                                "type": "BinaryExpression",
                                "operator": "+",
                                "left": {"type": "Identifier", "name": "a"},
                                "right": {"type": "Identifier", "name": "b"}
                            }
                        }
                    ]
                }
            }
        ]
    }


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer for testing."""
    class MockTokenizer:
        def __init__(self):
            self.vocab_size = 1000
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.unk_token_id = 2
        
        def encode(self, text, max_length=512, padding=True, truncation=True):
            # Simple mock encoding
            tokens = [i % self.vocab_size for i in range(len(text.split()))]
            if padding and len(tokens) < max_length:
                tokens.extend([self.pad_token_id] * (max_length - len(tokens)))
            elif truncation and len(tokens) > max_length:
                tokens = tokens[:max_length]
            return tokens
        
        def decode(self, tokens):
            return " ".join([f"token_{token}" for token in tokens if token != self.pad_token_id])
        
        def __call__(self, text, **kwargs):
            return {
                'input_ids': torch.tensor([self.encode(text, **kwargs)]),
                'attention_mask': torch.ones(1, len(self.encode(text, **kwargs)))
            }
    
    return MockTokenizer()


@pytest.fixture
def create_test_config():
    """Create test configuration."""
    def _create_config(**overrides):
        config = ModelConfig(
            model_name="microsoft/codebert-base",
            max_length=256,  # Smaller for tests
            temperature=0.8,
            encoder_hidden_size=768,
            encoder_attention_heads=12,
            **overrides
        )
        return config
    
    return _create_config


@pytest.fixture
def create_test_training_config():
    """Create test training configuration."""
    def _create_config(**overrides):
        config = TrainingConfig(
            batch_size=2,  # Small batch for tests
            learning_rate=5e-5,
            num_epochs=1,  # Single epoch for tests
            gradient_accumulation_steps=1,
            **overrides
        )
        return config
    
    return _create_config


@pytest.fixture
def create_test_mutation_config():
    """Create test mutation configuration."""
    def _create_config(**overrides):
        config = MutationConfig(
            max_mutations_per_line=2,
            min_confidence_threshold=0.5,
            semantic_similarity_threshold=0.7,
            **overrides
        )
        return config
    
    return _create_config


@pytest.fixture
def sample_config_yaml():
    """Sample YAML configuration for testing."""
    return """
model:
  name: "microsoft/codebert-base"
  max_length: 512
  temperature: 0.7
  device: "auto"

training:
  batch_size: 8
  learning_rate: 5e-5
  num_epochs: 3
  gradient_accumulation_steps: 2
  warmup_steps: 1000

mutation:
  max_mutations_per_line: 3
  min_confidence_threshold: 0.6
  semantic_similarity_threshold: 0.8
  mutation_types:
    - "operator_replacement"
    - "literal_modification"
    - "condition_boundary"
    - "statement_deletion"

inference:
  batch_size: 16
  max_workers: 4
  timeout: 300
  cache_enabled: true

logging:
  level: "INFO"
  format: "detailed"
  log_to_file: true
  log_file: "semanticoder.log"
"""


@pytest.fixture
def temp_config_file(sample_config_yaml):
    """Create temporary configuration file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(sample_config_yaml)
        f.flush()
        return f.name


@pytest.fixture
def sample_mutation_results():
    """Sample mutation results for testing."""
    return [
        {
            "original_code": "return a + b;",
            "mutated_code": "return a - b;",
            "mutation_type": "operator_replacement",
            "mutation_position": {"line": 10, "column": 12},
            "confidence_score": 0.85,
            "semantic_similarity": 0.75,
            "language": "javascript"
        },
        {
            "original_code": "if (x > 0)",
            "mutated_code": "if (x >= 0)",
            "mutation_type": "condition_boundary",
            "mutation_position": {"line": 5, "column": 8},
            "confidence_score": 0.92,
            "semantic_similarity": 0.88,
            "language": "javascript"
        },
        {
            "original_code": "const value = 42;",
            "mutated_code": "const value = 43;",
            "mutation_type": "literal_modification",
            "mutation_position": {"line": 3, "column": 14},
            "confidence_score": 0.78,
            "semantic_similarity": 0.82,
            "language": "javascript"
        }
    ]


@pytest.fixture
def mock_evaluation_results():
    """Mock evaluation results for testing."""
    return {
        "results": [
            {
                "mutation_id": 0,
                "killed": True,
                "test_passed": False,
                "execution_time": 0.125,
                "error_message": None
            },
            {
                "mutation_id": 1,
                "killed": False,
                "test_passed": True,
                "execution_time": 0.098,
                "error_message": None
            },
            {
                "mutation_id": 2,
                "killed": True,
                "test_passed": False,
                "execution_time": 0.156,
                "error_message": "AssertionError: Expected 42, got 43"
            }
        ],
        "summary": {
            "total_mutations": 3,
            "mutations_killed": 2,
            "mutation_score": 0.67,
            "total_execution_time": 0.379,
            "average_execution_time": 0.126
        }
    }


# Helper functions
def create_temporary_source_file(content: str, suffix: str = '.js') -> Path:
    """Create a temporary source file with given content."""
    with tempfile.NamedTemporaryFile(mode='w', suffix=suffix, delete=False) as f:
        f.write(content)
        f.flush()
        return Path(f.name)


def assert_mutation_valid(mutation: dict):
    """Assert that a mutation dictionary has required fields."""
    required_fields = [
        'original_code', 'mutated_code', 'mutation_type',
        'mutation_position', 'confidence_score'
    ]
    
    for field in required_fields:
        assert field in mutation, f"Missing required field: {field}"
    
    assert mutation['original_code'] != mutation['mutated_code'], "Mutation should change the code"
    assert 0.0 <= mutation['confidence_score'] <= 1.0, "Confidence score should be between 0 and 1"


def assert_config_valid(config):
    """Assert that a configuration object has required attributes."""
    # Check that config has basic attributes
    assert hasattr(config, 'model_name')
    assert hasattr(config, 'max_length')
    assert hasattr(config, 'temperature')
    
    # Check value ranges
    assert config.max_length > 0
    assert 0.0 < config.temperature <= 2.0


def load_test_data(filename: str):
    """Load test data from file."""
    test_data_dir = Path(__file__).parent / 'data'
    file_path = test_data_dir / filename
    
    if not file_path.exists():
        return None
    
    if filename.endswith('.yaml') or filename.endswith('.yml'):
        with open(file_path, 'r') as f:
            return yaml.safe_load(f)
    elif filename.endswith('.json'):
        with open(file_path, 'r') as f:
            import json
            return json.load(f)
    else:
        with open(file_path, 'r') as f:
            return f.read()


# Performance testing utilities
class PerformanceTimer:
    """Context manager for timing operations."""
    
    def __init__(self, operation_name: str = "Operation"):
        self.operation_name = operation_name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        import time
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        import time
        self.end_time = time.time()
        self.duration = self.end_time - self.start_time
        print(f"{self.operation_name} took {self.duration:.4f} seconds")
    
    @property
    def elapsed(self):
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return None


# Memory testing utilities
def get_memory_usage():
    """Get current memory usage in MB."""
    try:
        import psutil
        import os
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024
    except ImportError:
        return None


class MemoryTracker:
    """Track memory usage during test execution."""
    
    def __init__(self):
        self.initial_memory = get_memory_usage()
        self.peak_memory = self.initial_memory
    
    def checkpoint(self, name: str = ""):
        """Record a memory checkpoint."""
        current_memory = get_memory_usage()
        if current_memory and current_memory > self.peak_memory:
            self.peak_memory = current_memory
        
        if current_memory and self.initial_memory:
            increase = current_memory - self.initial_memory
            print(f"Memory {name}: {current_memory:.1f}MB (+{increase:.1f}MB)")
    
    def get_peak_increase(self):
        """Get peak memory increase since initialization."""
        if self.peak_memory and self.initial_memory:
            return self.peak_memory - self.initial_memory
        return None

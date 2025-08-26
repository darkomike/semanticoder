# Testing Guide for SemantiCoder

This guide covers how to thoroughly test the SemantiCoder framework at different levels.

## Test Setup

### 1. Install Development Dependencies

```bash
# Install the package in development mode
pip install -e ".[dev]"

# Or install test dependencies manually
pip install pytest pytest-asyncio pytest-cov pytest-mock pytest-benchmark
pip install torch transformers numpy
```

### 2. Environment Setup

```bash
# Set up test environment variables
export SEMANTICODER_TEST_MODE=true
export SEMANTICODER_LOG_LEVEL=DEBUG

# For CI testing
export CI=true
export GITHUB_ACTIONS=true
```

## Testing Levels

### Level 1: Unit Tests (Fast - 30 seconds)

Test individual components in isolation:

```bash
# Run all unit tests
pytest tests/unit/ -v

# Test specific components
pytest tests/unit/test_models.py -v
pytest tests/unit/test_config.py -v
pytest tests/unit/test_utils.py -v

# Run with coverage
pytest tests/unit/ --cov=semanticoder --cov-report=html
```

### Level 2: Integration Tests (Medium - 2-5 minutes)

Test component interactions:

```bash
# Run integration tests
pytest tests/integration/ -v

# Test specific workflows
pytest tests/integration/test_training_pipeline.py -v
pytest tests/integration/test_inference_engine.py -v
```

### Level 3: End-to-End Tests (Slow - 5-15 minutes)

Test complete workflows:

```bash
# Run E2E tests
pytest tests/e2e/ -v

# Test CLI commands
pytest tests/e2e/test_cli.py -v

# Test with real models (requires GPU)
pytest tests/e2e/test_full_pipeline.py -v --gpu
```

### Level 4: Performance Tests

Test performance and benchmarks:

```bash
# Run performance tests
pytest tests/performance/ -v --benchmark-only

# Memory usage tests
pytest tests/performance/test_memory.py -v

# Speed benchmarks
pytest tests/performance/test_speed.py -v
```

## Quick Testing Workflows

### Development Testing (30 seconds)
```bash
# Quick smoke test during development
pytest tests/unit/test_core.py::TestSemantiCoderCore::test_initialization -v
```

### Pre-commit Testing (2 minutes)
```bash
# Essential tests before committing
pytest tests/unit/ tests/integration/test_basic_workflows.py -v
```

### Full Testing (15 minutes)
```bash
# Complete test suite
pytest tests/ -v --cov=semanticoder
```

### CI Testing (20 minutes)
```bash
# Complete CI test suite with all environments
pytest tests/ -v --cov=semanticoder --cov-report=xml --junit-xml=junit.xml
```

## Testing Without Dependencies

### Mock Testing (No External Dependencies)

```bash
# Test with all external dependencies mocked
pytest tests/unit/ -v -m "not requires_torch and not requires_node"
```

### Offline Testing (No Network)

```bash
# Test without network access
pytest tests/ -v -m "not requires_internet"
```

## Manual Testing Scenarios

### 1. Basic Functionality Test

```python
# Create test file: test_basic.py
from semanticoder import SemantiCoder

def test_basic_functionality():
    # Test initialization
    sc = SemantiCoder()
    assert sc is not None
    
    # Test configuration
    config = sc.get_config()
    assert config is not None
    
    # Test validation
    status = sc.validate_setup()
    assert status['core_available'] == True
```

### 2. CLI Testing

```bash
# Test CLI commands
semanticoder --help
semanticoder validate
semanticoder generate --help

# Test with sample file
echo "function test() { return 1 + 1; }" > sample.js
semanticoder generate sample.js --num-mutations 3 --output test_mutations.json
```

### 3. Configuration Testing

```bash
# Test with different configurations
semanticoder generate sample.js --config configs/default.yaml
semanticoder generate sample.js --config configs/training.yaml
```

## Testing Real Mutations

### 1. Create Test Files

```javascript
// tests/data/sample.js
function calculateSum(a, b) {
    if (a < 0 || b < 0) {
        throw new Error('Negative numbers not allowed');
    }
    return a + b;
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

module.exports = { calculateSum, findMax };
```

```typescript
// tests/data/sample.ts
interface User {
    id: number;
    name: string;
    email: string;
}

class UserService {
    private users: User[] = [];
    
    addUser(user: Omit<User, 'id'>): User {
        const newUser: User = {
            ...user,
            id: Math.max(0, ...this.users.map(u => u.id)) + 1
        };
        this.users.push(newUser);
        return newUser;
    }
    
    findUser(id: number): User | null {
        return this.users.find(u => u.id === id) || null;
    }
}
```

### 2. Test Mutation Generation

```bash
# Test JavaScript mutations
semanticoder generate tests/data/sample.js --num-mutations 10 --output js_mutations.json

# Test TypeScript mutations
semanticoder generate tests/data/sample.ts --num-mutations 10 --output ts_mutations.json

# View generated mutations
cat js_mutations.json | jq '.mutations[0]'
```

### 3. Test Evaluation

```bash
# Create simple test command
echo "console.log('Tests passed');" > run_tests.js

# Test mutation evaluation
semanticoder test tests/data/sample.js --test-command "node run_tests.js" --report evaluation_report.json
```

## Performance Testing

### 1. Memory Usage Test

```python
import psutil
import os
from semanticoder import SemantiCoder

def test_memory_usage():
    process = psutil.Process(os.getpid())
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    # Initialize SemantiCoder
    sc = SemantiCoder()
    
    after_init_memory = process.memory_info().rss / 1024 / 1024  # MB
    memory_increase = after_init_memory - initial_memory
    
    print(f"Memory usage: {initial_memory:.1f}MB -> {after_init_memory:.1f}MB (+{memory_increase:.1f}MB)")
    assert memory_increase < 1000  # Less than 1GB increase
```

### 2. Speed Benchmark

```python
import time
from semanticoder import SemantiCoder

def test_generation_speed():
    sc = SemantiCoder()
    code = "function test(a, b) { return a + b; }"
    
    start_time = time.time()
    mutations = sc.generate_mutations(code, num_mutations=5)
    end_time = time.time()
    
    generation_time = end_time - start_time
    print(f"Generated {len(mutations)} mutations in {generation_time:.2f} seconds")
    assert generation_time < 10  # Should complete in under 10 seconds
```

## Testing Strategies by Component

### 1. Model Testing

```python
# Test model components
pytest tests/unit/test_models.py -v -k "test_multimodal_encoder"
pytest tests/unit/test_models.py -v -k "test_mutation_generator"
```

### 2. Data Processing Testing

```python
# Test parsers
pytest tests/unit/test_data.py -v -k "test_javascript_parser"
pytest tests/unit/test_data.py -v -k "test_typescript_parser"
```

### 3. Training Testing

```python
# Test training components (requires GPU for full test)
pytest tests/integration/test_training.py -v --gpu
```

### 4. Inference Testing

```python
# Test inference engine
pytest tests/integration/test_inference.py -v
```

## Continuous Integration Testing

The framework includes GitHub Actions workflows that run:

1. **Matrix Testing**: Python 3.8, 3.9, 3.10, 3.11 on Ubuntu, macOS, Windows
2. **Dependency Testing**: With and without optional dependencies
3. **Code Quality**: Linting, formatting, type checking
4. **Security**: Dependency scanning, code analysis
5. **Performance**: Benchmarks and memory tests

```bash
# Trigger CI tests
git push origin main

# Check test results
# Visit: https://github.com/darkomike/semanticoder/actions
```

## Debugging Test Failures

### 1. Verbose Output

```bash
# Run with maximum verbosity
pytest tests/ -vvv --tb=long --capture=no
```

### 2. Debug Specific Test

```bash
# Run single test with debugging
pytest tests/unit/test_core.py::TestSemantiCoderCore::test_initialization -vvv --pdb
```

### 3. Log Analysis

```bash
# Enable debug logging
export SEMANTICODER_LOG_LEVEL=DEBUG
pytest tests/ -v --log-cli-level=DEBUG
```

## Test Data and Fixtures

The framework provides comprehensive test fixtures in `tests/fixtures.py`:

- Sample JavaScript and TypeScript code
- Mock tokenizers and models
- Configuration objects
- Expected mutation results

## Testing Checklist

Before deploying or releasing:

- [ ] All unit tests pass
- [ ] Integration tests pass
- [ ] CLI commands work
- [ ] Configuration files are valid
- [ ] Memory usage is reasonable
- [ ] Performance benchmarks meet requirements
- [ ] Code coverage > 80%
- [ ] No security vulnerabilities
- [ ] Documentation is up to date

## Troubleshooting Common Issues

### 1. Torch/CUDA Issues

```bash
# Test without GPU
export CUDA_VISIBLE_DEVICES=""
pytest tests/ -v -m "not requires_gpu"
```

### 2. Node.js Issues

```bash
# Test JavaScript parsing
node --version
npm install -g espree @babel/parser typescript
```

### 3. Memory Issues

```bash
# Test with limited memory
pytest tests/unit/ -v  # Skip integration tests
```

This comprehensive testing strategy ensures SemantiCoder works reliably across different environments and use cases.

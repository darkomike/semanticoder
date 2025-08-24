"""
SemantiCoder: A machine learning framework for semantic-aware mutation testing.

This package provides advanced mutation testing capabilities using transformer models
and semantic analysis for JavaScript and TypeScript codebases.

Features:
- Semantic-aware mutation generation using CodeT5+ transformer models
- Multi-modal code understanding (AST + text + type information)
- Hierarchical attention mechanisms for precise mutation targeting
- Reinforcement learning for mutation quality optimization
- High-performance async inference engine with batching and caching
- Comprehensive evaluation framework with test execution
- Production-ready CLI interface and CI/CD integration

Example usage:
    >>> from semanticoder import SemantiCoder
    >>> sc = SemantiCoder.from_pretrained("microsoft/codebert-base")
    >>> mutations = sc.generate_mutations("function add(a, b) { return a + b; }")
    >>> print(f"Generated {len(mutations)} mutations")
"""

__version__ = "0.1.0"
__author__ = "SemantiCoder Team"
__license__ = "MIT"

# Core functionality
from .core import SemantiCoder
from .config import ModelConfig, TrainingConfig, MutationConfig, InferenceConfig

# Model components
from .models import (
    MultiModalEncoder,
    MutationGenerator, 
    HierarchicalAttention,
    SemanticConstraintLayer
)

# Training components  
from .training import TrainingPipeline, RLTrainer

# Inference components
from .inference import InferenceEngine, MutationResult

# Data processing
from .data import (
    JavaScriptParser,
    TypeScriptParser,
    CodeParser,
    MutationDataset,
    create_mutation_dataloader,
    ParsedCode
)

# Evaluation
from .evaluation import (
    MutationEvaluator,
    TestExecutor,
    MutationTestResult,
    EvaluationSummary
)

# Utilities
from .utils import Logger, MetricsTracker

# CLI interface
from .cli import cli

__all__ = [
    # Core
    "SemantiCoder",
    
    # Configuration
    "ModelConfig",
    "TrainingConfig", 
    "MutationConfig",
    "InferenceConfig",
    
    # Models
    "MultiModalEncoder",
    "MutationGenerator",
    "HierarchicalAttention", 
    "SemanticConstraintLayer",
    
    # Training
    "TrainingPipeline",
    "RLTrainer",
    
    # Inference
    "InferenceEngine",
    "MutationResult",
    
    # Data
    "JavaScriptParser",
    "TypeScriptParser", 
    "CodeParser",
    "MutationDataset",
    "create_mutation_dataloader",
    "ParsedCode",
    
    # Evaluation
    "MutationEvaluator",
    "TestExecutor",
    "MutationTestResult",
    "EvaluationSummary",
    
    # Utilities
    "Logger",
    "MetricsTracker",
    
    # CLI
    "cli",
]

# Package metadata
def get_version():
    """Return the current version."""
    return __version__

def validate_installation():
    """Validate that SemantiCoder is properly installed."""
    import sys
    
    validation_results = {
        'python_version': sys.version_info >= (3, 8),
        'core_modules': True,
        'dependencies': {}
    }
    
    # Check core modules
    try:
        from . import core, models, config
        validation_results['core_modules'] = True
    except ImportError:
        validation_results['core_modules'] = False
    
    # Check optional dependencies
    optional_deps = ['torch', 'transformers', 'numpy']
    for dep in optional_deps:
        try:
            __import__(dep)
            validation_results['dependencies'][dep] = True
        except ImportError:
            validation_results['dependencies'][dep] = False
    
    return validation_results

__version__ = "1.0.0"
__author__ = "SemantiCoder Research Team"
__email__ = "contact@semanticoder.ai"
__license__ = "MIT"

from .core import SemantiCoder
from .models import (
    MultiModalEncoder,
    SemanticConstraintLayer,
    MutationGenerator,
    HierarchicalAttention,
)
from .training import TrainingPipeline, RLTrainer, SupervisedTrainer
from .inference import InferenceEngine, AsyncMutationGenerator
from .data import MutationDataset, JavaScriptParser, TypeScriptParser
from .utils import Config, Logger, Metrics
from .config import (
    ModelConfig,
    TrainingConfig,
    MutationConfig,
    CIConfig,
)

__all__ = [
    # Core
    "SemantiCoder",
    
    # Models
    "MultiModalEncoder",
    "SemanticConstraintLayer", 
    "MutationGenerator",
    "HierarchicalAttention",
    
    # Training
    "TrainingPipeline",
    "RLTrainer",
    "SupervisedTrainer",
    
    # Inference
    "InferenceEngine",
    "AsyncMutationGenerator",
    
    # Data
    "MutationDataset",
    "JavaScriptParser",
    "TypeScriptParser",
    
    # Utils
    "Config",
    "Logger",
    "Metrics",
    
    # Config
    "ModelConfig",
    "TrainingConfig",
    "MutationConfig",
    "CIConfig",
]

# Version info
def get_version():
    """Get the current version of SemantiCoder."""
    return __version__

def get_model_info():
    """Get information about available models."""
    return {
        "base_models": [
            "Salesforce/codet5p-220m",
            "Salesforce/codet5p-770m", 
            "Salesforce/codet5p-2b",
            "microsoft/codebert-base",
            "microsoft/graphcodebert-base",
        ],
        "pretrained_models": [
            "semanticoder/codet5p-js-mutation",
            "semanticoder/codet5p-ts-mutation",
            "semanticoder/graphcodebert-js-mutation",
        ]
    }

# Configure logging
import logging
logging.getLogger(__name__).addHandler(logging.NullHandler())

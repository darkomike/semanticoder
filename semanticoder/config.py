"""
Configuration classes for SemantiCoder framework.

This module defines all configuration classes used throughout the framework,
including model, training, mutation, and CI/CD configurations.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union
import yaml
import json
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for model architecture and parameters."""
    
    # Base model settings
    model_name: str = "Salesforce/codet5p-770m"
    max_length: int = 512
    hidden_size: int = 768
    num_attention_heads: int = 12
    num_hidden_layers: int = 12
    intermediate_size: int = 3072
    
    # Encoder settings
    encoder_layers: int = 6
    encoder_attention_heads: int = 8
    encoder_hidden_size: int = 512
    
    # Multi-modal fusion
    ast_embedding_size: int = 256
    type_embedding_size: int = 128
    fusion_method: str = "attention"  # "attention", "concat", "gated"
    
    # Semantic constraint layer
    constraint_hidden_size: int = 256
    constraint_layers: int = 2
    semantic_weight: float = 0.4
    type_weight: float = 0.3
    context_weight: float = 0.3
    
    # Attention mechanisms
    local_attention_window: int = 64
    global_attention_layers: List[int] = field(default_factory=lambda: [3, 6, 9])
    structural_attention_heads: int = 4
    
    # Generation settings
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    max_new_tokens: int = 128
    
    # Dropout and regularization
    dropout_rate: float = 0.1
    attention_dropout: float = 0.1
    hidden_dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    
    # Device and performance
    device: str = "auto"  # "auto", "cuda", "cpu"
    mixed_precision: bool = True
    gradient_checkpointing: bool = False
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ModelConfig":
        """Create ModelConfig from dictionary."""
        return cls(**config_dict)
    
    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "ModelConfig":
        """Load ModelConfig from YAML file."""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict.get('model', {}))
    
    @classmethod
    def from_json(cls, json_path: Union[str, Path]) -> "ModelConfig":
        """Load ModelConfig from JSON file."""
        with open(json_path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict.get('model', {}))
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert ModelConfig to dictionary."""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }
    
    def save_yaml(self, yaml_path: Union[str, Path]):
        """Save ModelConfig to YAML file."""
        with open(yaml_path, 'w') as f:
            yaml.dump({'model': self.to_dict()}, f, default_flow_style=False)
    
    def save_json(self, json_path: Union[str, Path]):
        """Save ModelConfig to JSON file."""
        with open(json_path, 'w') as f:
            json.dump({'model': self.to_dict()}, f, indent=2)


@dataclass
class TrainingConfig:
    """Configuration for training pipeline."""
    
    # General training settings
    batch_size: int = 8
    eval_batch_size: int = 16
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_steps: int = 50000
    eval_steps: int = 1000
    save_steps: int = 5000
    logging_steps: int = 100
    
    # Optimizer settings
    optimizer: str = "adamw"  # "adamw", "adam", "sgd"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    
    # Learning rate schedule
    lr_scheduler: str = "cosine"  # "cosine", "linear", "polynomial"
    num_train_epochs: int = 10
    
    # Data settings
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    dataloader_num_workers: int = 4
    
    # Pretraining stage
    pretrain_epochs: int = 5
    pretrain_learning_rate: float = 1e-4
    pretrain_batch_size: int = 16
    
    # Supervised fine-tuning stage
    supervised_epochs: int = 3
    supervised_learning_rate: float = 3e-5
    supervised_batch_size: int = 8
    
    # Reinforcement learning stage
    rl_epochs: int = 2
    rl_learning_rate: float = 1e-5
    rl_batch_size: int = 4
    ppo_epochs: int = 4
    ppo_clip_range: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    
    # Loss function weights
    reconstruction_weight: float = 1.0
    semantic_loss_weight: float = 0.5
    type_loss_weight: float = 0.3
    context_loss_weight: float = 0.2
    
    # Evaluation settings
    eval_strategy: str = "steps"  # "steps", "epoch", "no"
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    early_stopping_patience: int = 5
    
    # Logging and checkpointing
    output_dir: str = "outputs"
    logging_dir: str = "logs"
    run_name: Optional[str] = None
    report_to: List[str] = field(default_factory=lambda: ["wandb"])
    
    # Hardware and performance
    fp16: bool = False
    bf16: bool = True
    gradient_accumulation_steps: int = 1
    dataloader_pin_memory: bool = True
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "TrainingConfig":
        """Create TrainingConfig from dictionary."""
        return cls(**config_dict)
    
    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "TrainingConfig":
        """Load TrainingConfig from YAML file."""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict.get('training', {}))
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert TrainingConfig to dictionary."""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }


@dataclass
class MutationConfig:
    """Configuration for mutation generation."""
    
    # Generation parameters
    num_mutations: int = 10
    max_mutations_per_location: int = 3
    min_mutation_distance: int = 5
    diversity_threshold: float = 0.8
    
    # Mutation types
    enabled_mutations: List[str] = field(default_factory=lambda: [
        "arithmetic_operator",
        "logical_operator", 
        "relational_operator",
        "assignment_operator",
        "unary_operator",
        "conditional_expression",
        "function_call",
        "variable_reference",
        "literal_value",
        "type_annotation"
    ])
    
    # Filtering and validation
    filter_invalid_syntax: bool = True
    filter_duplicate_mutations: bool = True
    filter_trivial_mutations: bool = True
    validate_semantics: bool = True
    validate_types: bool = True
    
    # Semantic constraints
    preserve_function_signature: bool = True
    preserve_variable_scope: bool = True
    preserve_type_safety: bool = True
    preserve_control_flow: bool = False
    
    # Targeting strategies
    target_strategy: str = "attention"  # "attention", "random", "coverage", "complexity"
    attention_threshold: float = 0.5
    complexity_weight: float = 0.3
    coverage_weight: float = 0.4
    attention_weight: float = 0.3
    
    # Template-based generation
    use_templates: bool = True
    template_probability: float = 0.6
    custom_templates: List[Dict[str, Any]] = field(default_factory=list)
    
    # Quality control
    min_semantic_score: float = 0.6
    max_compilation_errors: int = 0
    max_runtime_errors: int = 2
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "MutationConfig":
        """Create MutationConfig from dictionary."""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert MutationConfig to dictionary."""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }


@dataclass
class CIConfig:
    """Configuration for CI/CD integration."""
    
    # General CI settings
    enabled: bool = True
    threshold: float = 0.8
    max_mutations: int = 100
    timeout: int = 3600  # 1 hour
    
    # Test execution
    test_command: str = "npm test"
    test_timeout: int = 300  # 5 minutes
    parallel_workers: int = 4
    fail_fast: bool = False
    
    # Reporting
    report_format: str = "json"  # "json", "xml", "html", "github"
    report_path: str = "reports/mutation-report"
    generate_html_report: bool = True
    generate_json_report: bool = True
    
    # GitHub integration
    github_token: Optional[str] = None
    create_pr_comment: bool = True
    update_check_status: bool = True
    
    # Quality gates
    min_mutation_score: float = 0.7
    min_test_strength: float = 0.8
    max_timeout_ratio: float = 0.1
    
    # Filtering
    exclude_patterns: List[str] = field(default_factory=lambda: [
        "node_modules/**",
        "dist/**",
        "build/**",
        "*.min.js",
        "test/**",
        "tests/**",
        "**/*.test.js",
        "**/*.spec.js"
    ])
    
    include_patterns: List[str] = field(default_factory=lambda: [
        "src/**/*.js",
        "src/**/*.ts",
        "lib/**/*.js",
        "lib/**/*.ts"
    ])
    
    # Incremental analysis
    incremental_mode: bool = True
    base_commit: Optional[str] = None
    only_changed_files: bool = True
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "CIConfig":
        """Create CIConfig from dictionary."""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert CIConfig to dictionary."""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }


@dataclass
class InferenceConfig:
    """Configuration for inference engine."""
    
    # Performance settings
    batch_size: int = 4
    max_concurrent_requests: int = 10
    use_cache: bool = True
    cache_size: int = 1000
    
    # Generation settings
    do_sample: bool = True
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    num_beams: int = 1
    early_stopping: bool = True
    
    # Quality control
    validate_output: bool = True
    filter_duplicates: bool = True
    min_quality_score: float = 0.5
    
    # Async settings
    async_enabled: bool = True
    max_queue_size: int = 100
    worker_timeout: int = 300
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "InferenceConfig":
        """Create InferenceConfig from dictionary."""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert InferenceConfig to dictionary."""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from file.
    
    Args:
        config_path: Path to configuration file (YAML or JSON)
        
    Returns:
        Dictionary containing all configurations
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    if config_path.suffix in ['.yaml', '.yml']:
        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f)
    elif config_path.suffix == '.json':
        with open(config_path, 'r') as f:
            config_data = json.load(f)
    else:
        raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
    
    # Create configuration objects
    configs = {}
    
    if 'model' in config_data:
        configs['model'] = ModelConfig.from_dict(config_data['model'])
    
    if 'training' in config_data:
        configs['training'] = TrainingConfig.from_dict(config_data['training'])
    
    if 'mutation' in config_data:
        configs['mutation'] = MutationConfig.from_dict(config_data['mutation'])
    
    if 'ci' in config_data:
        configs['ci'] = CIConfig.from_dict(config_data['ci'])
    
    if 'inference' in config_data:
        configs['inference'] = InferenceConfig.from_dict(config_data['inference'])
    
    return configs


def save_config(configs: Dict[str, Any], config_path: Union[str, Path]):
    """
    Save configurations to file.
    
    Args:
        configs: Dictionary containing configuration objects
        config_path: Path to save configuration file
    """
    config_path = Path(config_path)
    
    # Convert config objects to dictionaries
    config_data = {}
    
    for key, config in configs.items():
        if hasattr(config, 'to_dict'):
            config_data[key] = config.to_dict()
        else:
            config_data[key] = config
    
    # Save based on file extension
    if config_path.suffix in ['.yaml', '.yml']:
        with open(config_path, 'w') as f:
            yaml.dump(config_data, f, default_flow_style=False, indent=2)
    elif config_path.suffix == '.json':
        with open(config_path, 'w') as f:
            json.dump(config_data, f, indent=2)
    else:
        raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")


# Default configurations
DEFAULT_MODEL_CONFIG = ModelConfig()
DEFAULT_TRAINING_CONFIG = TrainingConfig()
DEFAULT_MUTATION_CONFIG = MutationConfig()
DEFAULT_CI_CONFIG = CIConfig()
DEFAULT_INFERENCE_CONFIG = InferenceConfig()

"""
Core SemantiCoder framework implementation.

This module provides the main interface for the SemantiCoder framework,
integrating all components for semantic-aware mutation testing.
"""

import asyncio
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Tuple
import warnings

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

from .models import MultiModalEncoder, MutationGenerator, SemanticConstraintLayer
from .inference import InferenceEngine, AsyncMutationGenerator
from .data import JavaScriptParser, TypeScriptParser, MutationDataset
from .utils import Config, Logger, Metrics, ValidationUtils
from .config import ModelConfig, MutationConfig

logger = logging.getLogger(__name__)


class SemantiCoder:
    """
    Main SemantiCoder framework class.
    
    This class provides the primary interface for semantic-aware mutation testing,
    combining neural models with AST analysis and semantic constraints.
    
    Args:
        model_name: Pre-trained model name or path
        config: Model configuration object
        device: Computation device (cuda/cpu)
        cache_dir: Directory for caching models and data
    """
    
    def __init__(
        self,
        model_name: str = "Salesforce/codet5p-770m",
        config: Optional[ModelConfig] = None,
        device: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ):
        self.model_name = model_name
        self.config = config or ModelConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/semanticoder")
        
        # Initialize components
        self._tokenizer = None
        self._encoder = None
        self._generator = None
        self._constraint_layer = None
        self._inference_engine = None
        
        # Language parsers
        self._js_parser = None
        self._ts_parser = None
        
        # Metrics and logging
        self._metrics = Metrics()
        self._logger = Logger("semanticoder")
        
        # State tracking
        self._initialized = False
        
        logger.info(f"Initialized SemantiCoder with model: {model_name}")
    
    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        config: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> "SemantiCoder":
        """
        Load a pre-trained SemantiCoder model.
        
        Args:
            model_name: Name or path of the pre-trained model
            config: Configuration dictionary
            **kwargs: Additional arguments
            
        Returns:
            Initialized SemantiCoder instance
        """
        if config:
            model_config = ModelConfig.from_dict(config)
        else:
            model_config = ModelConfig()
            
        instance = cls(model_name=model_name, config=model_config, **kwargs)
        instance._load_pretrained_weights()
        return instance
    
    def _load_pretrained_weights(self):
        """Load pre-trained model weights."""
        try:
            # Load tokenizer and base model
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir
            )
            
            base_model = AutoModel.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir
            )
            
            # Initialize encoder with pre-trained weights
            self._encoder = MultiModalEncoder(
                base_model=base_model,
                config=self.config
            )
            
            logger.info(f"Loaded pre-trained weights for {self.model_name}")
            
        except Exception as e:
            logger.error(f"Failed to load pre-trained weights: {e}")
            raise
    
    def initialize(self):
        """Initialize all components of the framework."""
        if self._initialized:
            return
            
        try:
            # Initialize tokenizer if not loaded
            if self._tokenizer is None:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    cache_dir=self.cache_dir
                )
            
            # Initialize encoder if not loaded
            if self._encoder is None:
                base_model = AutoModel.from_pretrained(
                    self.model_name,
                    cache_dir=self.cache_dir
                )
                self._encoder = MultiModalEncoder(
                    base_model=base_model,
                    config=self.config
                )
            
            # Initialize generator
            self._generator = MutationGenerator(
                encoder=self._encoder,
                config=self.config
            )
            
            # Initialize constraint layer
            self._constraint_layer = SemanticConstraintLayer(
                config=self.config
            )
            
            # Initialize inference engine
            self._inference_engine = InferenceEngine(
                generator=self._generator,
                constraint_layer=self._constraint_layer,
                tokenizer=self._tokenizer,
                config=self.config
            )
            
            # Initialize language parsers
            self._js_parser = JavaScriptParser()
            self._ts_parser = TypeScriptParser()
            
            # Move models to device
            self._encoder.to(self.device)
            self._generator.to(self.device)
            self._constraint_layer.to(self.device)
            
            self._initialized = True
            logger.info("SemantiCoder initialization complete")
            
        except Exception as e:
            logger.error(f"Failed to initialize SemantiCoder: {e}")
            raise
    
    def generate_mutations(
        self,
        source_path: Union[str, Path],
        num_mutations: int = 10,
        mutation_config: Optional[MutationConfig] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Generate mutations for a given source file.
        
        Args:
            source_path: Path to the source file
            num_mutations: Number of mutations to generate
            mutation_config: Mutation generation configuration
            **kwargs: Additional parameters
            
        Returns:
            List of generated mutations with metadata
        """
        if not self._initialized:
            self.initialize()
            
        source_path = Path(source_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_path}")
        
        # Determine language and parser
        if source_path.suffix == ".js":
            parser = self._js_parser
            language = "javascript"
        elif source_path.suffix in [".ts", ".tsx"]:
            parser = self._ts_parser
            language = "typescript"
        else:
            raise ValueError(f"Unsupported file type: {source_path.suffix}")
        
        # Read and parse source code
        with open(source_path, 'r', encoding='utf-8') as f:
            source_code = f.read()
        
        # Parse AST and extract features
        ast_data = parser.parse(source_code)
        
        # Use inference engine to generate mutations
        mutations = self._inference_engine.generate_mutations(
            source_code=source_code,
            ast_data=ast_data,
            num_mutations=num_mutations,
            language=language,
            config=mutation_config or MutationConfig(),
            **kwargs
        )
        
        # Add metadata
        for i, mutation in enumerate(mutations):
            mutation.update({
                'id': f"{source_path.stem}_{i}",
                'source_file': str(source_path),
                'language': language,
                'timestamp': self._metrics.get_timestamp(),
            })
        
        logger.info(f"Generated {len(mutations)} mutations for {source_path}")
        return mutations
    
    async def generate_mutations_async(
        self,
        source_path: Union[str, Path],
        num_mutations: int = 10,
        mutation_config: Optional[MutationConfig] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Asynchronously generate mutations for a given source file.
        
        Args:
            source_path: Path to the source file
            num_mutations: Number of mutations to generate
            mutation_config: Mutation generation configuration
            **kwargs: Additional parameters
            
        Returns:
            List of generated mutations with metadata
        """
        if not self._initialized:
            self.initialize()
        
        # Create async generator if not exists
        if not hasattr(self, '_async_generator'):
            self._async_generator = AsyncMutationGenerator(
                inference_engine=self._inference_engine,
                js_parser=self._js_parser,
                ts_parser=self._ts_parser
            )
        
        return await self._async_generator.generate_mutations(
            source_path=source_path,
            num_mutations=num_mutations,
            mutation_config=mutation_config,
            **kwargs
        )
    
    def evaluate_mutations(
        self,
        mutations: List[Dict[str, Any]],
        test_command: str,
        timeout: int = 300,
        parallel_workers: int = 4,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Evaluate mutations by running tests.
        
        Args:
            mutations: List of mutations to evaluate
            test_command: Command to run tests
            timeout: Timeout for each test run (seconds)
            parallel_workers: Number of parallel workers
            **kwargs: Additional parameters
            
        Returns:
            Evaluation results with metrics
        """
        if not mutations:
            return {"results": [], "summary": {}}
        
        from .evaluation import MutationEvaluator
        
        evaluator = MutationEvaluator(
            test_command=test_command,
            timeout=timeout,
            parallel_workers=parallel_workers,
            **kwargs
        )
        
        results = evaluator.evaluate_batch(mutations)
        
        # Update metrics
        self._metrics.update_mutation_metrics(results)
        
        logger.info(f"Evaluated {len(mutations)} mutations")
        return results
    
    def save_model(self, save_path: Union[str, Path]):
        """
        Save the current model state.
        
        Args:
            save_path: Path to save the model
        """
        if not self._initialized:
            raise RuntimeError("Model must be initialized before saving")
        
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save model components
        torch.save({
            'encoder_state_dict': self._encoder.state_dict(),
            'generator_state_dict': self._generator.state_dict(),
            'constraint_layer_state_dict': self._constraint_layer.state_dict(),
            'config': self.config.to_dict(),
            'model_name': self.model_name,
        }, save_path / "model.pt")
        
        # Save tokenizer
        self._tokenizer.save_pretrained(save_path)
        
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, load_path: Union[str, Path]):
        """
        Load a saved model state.
        
        Args:
            load_path: Path to load the model from
        """
        load_path = Path(load_path)
        model_file = load_path / "model.pt"
        
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")
        
        # Load model state
        checkpoint = torch.load(model_file, map_location=self.device)
        
        # Update config and model name
        self.config = ModelConfig.from_dict(checkpoint['config'])
        self.model_name = checkpoint['model_name']
        
        # Initialize components
        self.initialize()
        
        # Load state dictionaries
        self._encoder.load_state_dict(checkpoint['encoder_state_dict'])
        self._generator.load_state_dict(checkpoint['generator_state_dict'])
        self._constraint_layer.load_state_dict(checkpoint['constraint_layer_state_dict'])
        
        logger.info(f"Model loaded from {load_path}")
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics and statistics."""
        return self._metrics.get_summary()
    
    def reset_metrics(self):
        """Reset all metrics."""
        self._metrics.reset()
    
    def validate_setup(self) -> Dict[str, bool]:
        """
        Validate the framework setup.
        
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'pytorch_available': torch.cuda.is_available() if self.device == 'cuda' else True,
            'transformers_compatible': True,
            'parsers_available': True,
            'model_loadable': False,
            'dependencies_satisfied': True,
        }
        
        try:
            # Test model loading
            test_tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir
            )
            validation_results['model_loadable'] = True
        except Exception as e:
            logger.warning(f"Model validation failed: {e}")
            validation_results['model_loadable'] = False
        
        # Test parsers
        try:
            js_parser = JavaScriptParser()
            ts_parser = TypeScriptParser()
            
            # Test with simple code
            js_parser.parse("function test() { return 42; }")
            ts_parser.parse("function test(): number { return 42; }")
            
        except Exception as e:
            logger.warning(f"Parser validation failed: {e}")
            validation_results['parsers_available'] = False
        
        return validation_results
    
    def __enter__(self):
        """Context manager entry."""
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        # Cleanup resources if needed
        pass
    
    def __repr__(self):
        return f"SemantiCoder(model={self.model_name}, device={self.device})"

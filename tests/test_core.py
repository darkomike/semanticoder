"""
Test suite for SemantiCoder framework.

This module contains comprehensive tests for all components of SemantiCoder.
"""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path
import tempfile
import json

# Add the tests directory to the Python path
sys.path.insert(0, str(Path(__file__).parent))

# Test fixtures and utilities
from fixtures import (
    sample_javascript_code,
    sample_typescript_code,
    mock_ast_data,
    mock_tokenizer,
    create_test_config
)

# Import SemantiCoder components
from semanticoder import SemantiCoder
from semanticoder.config import ModelConfig, MutationConfig
from semanticoder.models import MultiModalEncoder, MutationGenerator
from semanticoder.utils import Logger


class TestSemantiCoderCore:
    """Test the core SemantiCoder functionality."""
    
    def test_initialization(self, create_test_config):
        """Test SemantiCoder initialization."""
        config = create_test_config()
        sc = SemantiCoder(config=config)
        
        assert sc.config == config
        assert sc.device in ["cuda", "cpu"]
        assert not sc._initialized
    
    def test_from_pretrained(self):
        """Test loading from pretrained model."""
        # Use a small model for testing
        sc = SemantiCoder.from_pretrained("microsoft/codebert-base")
        assert sc.model_name == "microsoft/codebert-base"
    
    def test_initialization_components(self, create_test_config):
        """Test that all components are properly initialized."""
        config = create_test_config()
        sc = SemantiCoder(config=config)
        sc.initialize()
        
        assert sc._initialized
        assert sc._tokenizer is not None
        assert sc._encoder is not None
        assert sc._generator is not None
        assert sc._constraint_layer is not None
        assert sc._inference_engine is not None
    
    def test_generate_mutations_javascript(self, sample_javascript_code):
        """Test mutation generation for JavaScript code."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.js', delete=False) as f:
            f.write(sample_javascript_code)
            f.flush()
            
            config = ModelConfig()
            sc = SemantiCoder(config=config)
            
            mutations = sc.generate_mutations(
                source_path=f.name,
                num_mutations=5
            )
            
            assert len(mutations) <= 5
            assert all('mutated_code' in mut for mut in mutations)
            assert all('confidence_score' in mut for mut in mutations)
    
    def test_generate_mutations_typescript(self, sample_typescript_code):
        """Test mutation generation for TypeScript code."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.ts', delete=False) as f:
            f.write(sample_typescript_code)
            f.flush()
            
            config = ModelConfig()
            sc = SemantiCoder(config=config)
            
            mutations = sc.generate_mutations(
                source_path=f.name,
                num_mutations=3
            )
            
            assert len(mutations) <= 3
            assert all(mut['language'] == 'typescript' for mut in mutations)
    
    @pytest.mark.asyncio
    async def test_async_mutation_generation(self, sample_javascript_code):
        """Test asynchronous mutation generation."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.js', delete=False) as f:
            f.write(sample_javascript_code)
            f.flush()
            
            config = ModelConfig()
            sc = SemantiCoder(config=config)
            
            mutations = await sc.generate_mutations_async(
                source_path=f.name,
                num_mutations=5
            )
            
            assert len(mutations) <= 5
            assert all('mutated_code' in mut for mut in mutations)
    
    def test_validation(self):
        """Test setup validation."""
        sc = SemantiCoder()
        validation_results = sc.validate_setup()
        
        assert isinstance(validation_results, dict)
        assert 'pytorch_available' in validation_results
        assert 'transformers_compatible' in validation_results
        assert 'parsers_available' in validation_results
    
    def test_metrics_tracking(self):
        """Test metrics collection."""
        sc = SemantiCoder()
        
        # Initial metrics should be empty
        metrics = sc.get_metrics()
        assert isinstance(metrics, dict)
        
        # Reset metrics
        sc.reset_metrics()
        metrics_after_reset = sc.get_metrics()
        assert isinstance(metrics_after_reset, dict)


class TestModels:
    """Test neural model components."""
    
    def test_multimodal_encoder(self, create_test_config, mock_tokenizer):
        """Test MultiModalEncoder."""
        config = create_test_config()
        
        # Create a mock base model
        base_model = torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(
                d_model=config.encoder_hidden_size,
                nhead=config.encoder_attention_heads,
                batch_first=True
            ),
            num_layers=2
        )
        
        encoder = MultiModalEncoder(base_model=base_model, config=config)
        
        # Test forward pass
        batch_size, seq_len = 2, 50
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)
        
        outputs = encoder(input_ids, attention_mask)
        
        assert 'last_hidden_state' in outputs
        assert outputs['last_hidden_state'].shape == (batch_size, seq_len, config.encoder_hidden_size)
    
    def test_mutation_generator(self, create_test_config):
        """Test MutationGenerator."""
        config = create_test_config()
        
        # Create mock encoder
        base_model = torch.nn.Linear(config.encoder_hidden_size, config.encoder_hidden_size)
        encoder = MultiModalEncoder(base_model=base_model, config=config)
        
        generator = MutationGenerator(encoder=encoder, config=config)
        
        # Test forward pass
        batch_size, seq_len = 2, 50
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)
        
        outputs = generator(input_ids, attention_mask, num_mutations=3)
        
        assert 'generated_tokens' in outputs
        assert 'target_positions' in outputs
        assert 'confidence_scores' in outputs


class TestUtils:
    """Test utility functions."""
    
    def test_logger(self):
        """Test logging functionality."""
        logger = Logger("test_logger")
        
        # Test basic logging
        logger.info("Test message")
        logger.debug("Debug message")
        logger.warning("Warning message")
        
        # Test context setting
        logger.set_context(test_id="123", module="test")
        logger.info("Message with context")
        
        # Test metrics logging
        metrics = {"accuracy": 0.95, "loss": 0.05}
        logger.log_metrics(metrics, prefix="test")
    
    def test_config_loading(self):
        """Test configuration loading and validation."""
        config = ModelConfig()
        
        # Test default values
        assert config.model_name == "Salesforce/codet5p-770m"
        assert config.max_length == 512
        assert config.temperature == 0.7
        
        # Test serialization
        config_dict = config.to_dict()
        assert isinstance(config_dict, dict)
        
        # Test deserialization
        config_from_dict = ModelConfig.from_dict(config_dict)
        assert config_from_dict.model_name == config.model_name


class TestIntegration:
    """Integration tests for complete workflows."""
    
    def test_end_to_end_mutation_generation(self, sample_javascript_code):
        """Test complete mutation generation workflow."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create source file
            source_file = Path(temp_dir) / "test.js"
            source_file.write_text(sample_javascript_code)
            
            # Initialize SemantiCoder
            config = ModelConfig()
            mutation_config = MutationConfig()
            
            sc = SemantiCoder(config=config)
            
            # Generate mutations
            mutations = sc.generate_mutations(
                source_path=source_file,
                num_mutations=5,
                mutation_config=mutation_config
            )
            
            # Validate results
            assert len(mutations) <= 5
            assert all(isinstance(mut, dict) for mut in mutations)
            assert all('original_code' in mut for mut in mutations)
            assert all('mutated_code' in mut for mut in mutations)
            assert all('mutation_position' in mut for mut in mutations)
            assert all('confidence_score' in mut for mut in mutations)
            
            # Check that mutations are different from original
            for mutation in mutations:
                assert mutation['original_code'] != mutation['mutated_code']
    
    def test_mutation_evaluation_workflow(self, sample_javascript_code):
        """Test mutation evaluation workflow."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create source file
            source_file = Path(temp_dir) / "test.js"
            source_file.write_text(sample_javascript_code)
            
            # Generate mutations
            sc = SemantiCoder()
            mutations = sc.generate_mutations(source_file, num_mutations=3)
            
            # Mock test command for evaluation
            test_command = "echo 'Test passed'"
            
            # Evaluate mutations
            results = sc.evaluate_mutations(
                mutations=mutations,
                test_command=test_command,
                timeout=30,
                parallel_workers=1
            )
            
            # Validate evaluation results
            assert 'results' in results
            assert 'summary' in results
            assert isinstance(results['results'], list)
            assert isinstance(results['summary'], dict)
    
    def test_save_and_load_model(self):
        """Test model saving and loading."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Initialize and save model
            config = ModelConfig()
            sc1 = SemantiCoder(config=config)
            sc1.initialize()
            
            model_path = Path(temp_dir) / "test_model"
            sc1.save_model(model_path)
            
            # Load model
            sc2 = SemantiCoder()
            sc2.load_model(model_path)
            
            # Verify loaded model
            assert sc2.config.model_name == sc1.config.model_name
            assert sc2._initialized


class TestCLI:
    """Test command-line interface."""
    
    def test_cli_validation(self):
        """Test CLI validation command."""
        # This would require running the actual CLI
        # For now, just test that the module imports correctly
        from semanticoder.cli import cli
        assert cli is not None
    
    def test_config_validation(self):
        """Test configuration file validation."""
        # Test loading default config
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        if config_path.exists():
            from semanticoder.config import load_config
            configs = load_config(config_path)
            assert 'model' in configs
            assert 'training' in configs
            assert 'mutation' in configs


@pytest.mark.performance
class TestPerformance:
    """Performance tests for SemantiCoder."""
    
    def test_mutation_generation_speed(self, sample_javascript_code):
        """Test mutation generation performance."""
        import time
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.js') as f:
            f.write(sample_javascript_code)
            f.flush()
            
            sc = SemantiCoder()
            
            start_time = time.time()
            mutations = sc.generate_mutations(f.name, num_mutations=10)
            end_time = time.time()
            
            generation_time = end_time - start_time
            
            # Should generate mutations in reasonable time
            assert generation_time < 30  # 30 seconds max
            assert len(mutations) <= 10
            
            # Log performance metrics
            print(f"Generated {len(mutations)} mutations in {generation_time:.2f} seconds")
            print(f"Average time per mutation: {generation_time/len(mutations):.2f} seconds")
    
    def test_memory_usage(self):
        """Test memory usage during operation."""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Initialize SemantiCoder
        sc = SemantiCoder()
        sc.initialize()
        
        after_init_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Memory increase should be reasonable
        memory_increase = after_init_memory - initial_memory
        assert memory_increase < 2000  # Less than 2GB increase
        
        print(f"Memory usage: {initial_memory:.1f}MB -> {after_init_memory:.1f}MB (+{memory_increase:.1f}MB)")


if __name__ == "__main__":
    pytest.main([__file__])

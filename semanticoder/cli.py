"""
Command-line interface for SemantiCoder framework.

This module provides CLI commands for training, generating mutations,
evaluating results, and CI/CD integration.
"""

import click
import sys
import os
import json
import yaml
from pathlib import Path
from typing import Optional, Dict, Any, List
import asyncio
import time

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

def get_version():
    """Get SemantiCoder version."""
    return "1.0.0"

from .core import SemantiCoder
from .config import (
    ModelConfig, TrainingConfig, MutationConfig, CIConfig,
    load_config, save_config
)
from semanticoder.training import TrainingPipeline
from semanticoder.utils import Logger
from semanticoder.data import MutationDataset
from semanticoder.evaluation import MutationEvaluator


# Global CLI context
@click.group()
@click.version_option(version=get_version())
@click.option('--config', '-c', type=click.Path(exists=True), help='Configuration file path')
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.option('--quiet', '-q', is_flag=True, help='Quiet mode (errors only)')
@click.option('--log-file', type=click.Path(), help='Log file path')
@click.pass_context
def cli(ctx, config, verbose, quiet, log_file):
    """SemantiCoder: Semantic-aware mutation testing framework."""
    # Setup logging
    if quiet:
        log_level = "ERROR"
    elif verbose:
        log_level = "DEBUG"
    else:
        log_level = "INFO"
    
    logger = Logger(__name__, level=log_level)
    
    # Load configuration
    if config:
        configs = load_config(config)
    else:
        configs = {
            'model': ModelConfig(),
            'training': TrainingConfig(),
            'mutation': MutationConfig(),
            'ci': CIConfig()
        }
    
    # Store in context
    ctx.ensure_object(dict)
    ctx.obj['logger'] = logger
    ctx.obj['configs'] = configs
    ctx.obj['config_file'] = config


@cli.command()
@click.option('--input', '-i', 'input_path', required=True, type=click.Path(exists=True),
              help='Input file or directory to generate mutations for')
@click.option('--output', '-o', 'output_path', type=click.Path(), 
              help='Output directory for mutations')
@click.option('--num-mutations', '-n', default=10, type=int,
              help='Number of mutations to generate')
@click.option('--model', '-m', help='Model name or path')
@click.option('--language', '-l', type=click.Choice(['javascript', 'typescript', 'auto']),
              default='auto', help='Programming language')
@click.option('--parallel', '-p', is_flag=True, help='Enable parallel processing')
@click.option('--async-mode', is_flag=True, help='Use async generation')
@click.pass_context
def generate(ctx, input_path, output_path, num_mutations, model, language, parallel, async_mode):
    """Generate mutations for source files."""
    logger = ctx.obj['logger']
    configs = ctx.obj['configs']
    
    logger.info(f"Starting mutation generation for {input_path}")
    
    try:
        # Initialize SemantiCoder
        model_name = model or configs['model'].model_name
        sc = SemantiCoder.from_pretrained(model_name, config=configs['model'].to_dict())
        
        # Setup output directory
        if not output_path:
            output_path = Path(input_path).parent / "mutations"
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        input_path = Path(input_path)
        
        if input_path.is_file():
            files_to_process = [input_path]
        else:
            # Find all JavaScript/TypeScript files
            patterns = ['*.js', '*.ts', '*.tsx', '*.jsx']
            files_to_process = []
            for pattern in patterns:
                files_to_process.extend(input_path.rglob(pattern))
        
        logger.info(f"Found {len(files_to_process)} files to process")
        
        all_mutations = []
        total_files = len(files_to_process)
        
        for i, file_path in enumerate(files_to_process, 1):
            logger.info(f"Processing file {i}/{total_files}: {file_path}")
            
            try:
                if async_mode:
                    mutations = asyncio.run(sc.generate_mutations_async(
                        source_path=file_path,
                        num_mutations=num_mutations,
                        mutation_config=configs['mutation']
                    ))
                else:
                    mutations = sc.generate_mutations(
                        source_path=file_path,
                        num_mutations=num_mutations,
                        mutation_config=configs['mutation']
                    )
                
                # Save mutations to file
                output_file = output_path / f"{file_path.stem}_mutations.json"
                with open(output_file, 'w') as f:
                    json.dump(mutations, f, indent=2, default=str)
                
                all_mutations.extend(mutations)
                logger.info(f"Generated {len(mutations)} mutations for {file_path}")
                
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {e}")
                continue
        
        # Save summary
        summary = {
            'total_files': total_files,
            'total_mutations': len(all_mutations),
            'config': configs['mutation'].to_dict(),
            'model': model_name,
            'timestamp': time.time()
        }
        
        summary_file = output_path / "mutation_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        logger.info(f"Generated {len(all_mutations)} total mutations")
        logger.info(f"Results saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Mutation generation failed: {e}")
        sys.exit(1)


@cli.command()
@click.option('--config', '-c', required=True, type=click.Path(exists=True),
              help='Training configuration file')
@click.option('--data-dir', '-d', required=True, type=click.Path(exists=True),
              help='Training data directory')
@click.option('--output-dir', '-o', type=click.Path(),
              help='Output directory for trained model')
@click.option('--resume', type=click.Path(exists=True),
              help='Resume training from checkpoint')
@click.option('--validate-only', is_flag=True, help='Only run validation')
@click.pass_context
def train(ctx, config, data_dir, output_dir, resume, validate_only):
    """Train a SemantiCoder model."""
    logger = ctx.obj['logger']
    
    logger.info("Starting training pipeline")
    
    try:
        # Load training configuration
        configs = load_config(config)
        training_config = configs.get('training', TrainingConfig())
        model_config = configs.get('model', ModelConfig())
        
        # Setup output directory
        if not output_dir:
            output_dir = training_config.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Initialize training pipeline
        pipeline = TrainingPipeline(
            model_config=model_config,
            training_config=training_config,
            output_dir=output_dir
        )
        
        # Load dataset
        logger.info(f"Loading dataset from {data_dir}")
        dataset = MutationDataset.from_directory(data_dir)
        
        if validate_only:
            # Run validation only
            results = pipeline.validate(dataset.validation_data)
            logger.info(f"Validation results: {results}")
        else:
            # Full training pipeline
            if resume:
                logger.info(f"Resuming training from {resume}")
                pipeline.load_checkpoint(resume)
            
            # Stage 1: Pretraining
            logger.info("Starting pretraining stage")
            pipeline.pretrain(dataset.pretraining_data)
            
            # Stage 2: Supervised fine-tuning
            logger.info("Starting supervised fine-tuning stage")
            pipeline.supervised_finetune(dataset.supervised_data)
            
            # Stage 3: Reinforcement learning
            logger.info("Starting reinforcement learning stage")
            pipeline.rl_finetune(dataset.rl_data)
            
            # Save final model
            final_model_path = Path(output_dir) / "final_model"
            pipeline.save_model(final_model_path)
            logger.info(f"Training completed. Model saved to {final_model_path}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)


@cli.command()
@click.option('--mutations', '-m', required=True, type=click.Path(exists=True),
              help='Mutations file or directory')
@click.option('--test-command', '-t', required=True,
              help='Test command to execute')
@click.option('--timeout', default=300, type=int,
              help='Timeout for each test run (seconds)')
@click.option('--parallel-workers', '-w', default=4, type=int,
              help='Number of parallel workers')
@click.option('--output', '-o', type=click.Path(),
              help='Output file for results')
@click.option('--report-format', type=click.Choice(['json', 'xml', 'html']),
              default='json', help='Report format')
@click.pass_context
def evaluate(ctx, mutations, test_command, timeout, parallel_workers, output, report_format):
    """Evaluate mutations by running tests."""
    logger = ctx.obj['logger']
    
    logger.info(f"Starting mutation evaluation with command: {test_command}")
    
    try:
        # Load mutations
        mutations_data = []
        mutations_path = Path(mutations)
        
        if mutations_path.is_file():
            with open(mutations_path, 'r') as f:
                mutations_data = json.load(f)
        else:
            # Load all mutation files in directory
            for mutation_file in mutations_path.glob("*_mutations.json"):
                with open(mutation_file, 'r') as f:
                    mutations_data.extend(json.load(f))
        
        logger.info(f"Loaded {len(mutations_data)} mutations")
        
        # Initialize evaluator
        evaluator = MutationEvaluator(
            test_command=test_command,
            timeout=timeout,
            parallel_workers=parallel_workers
        )
        
        # Run evaluation
        logger.info("Running mutation evaluation")
        results = evaluator.evaluate_batch(mutations_data)
        
        # Generate report
        if not output:
            output = f"mutation_evaluation.{report_format}"
        
        if report_format == 'json':
            with open(output, 'w') as f:
                json.dump(results, f, indent=2, default=str)
        elif report_format == 'xml':
            evaluator.generate_xml_report(results, output)
        elif report_format == 'html':
            evaluator.generate_html_report(results, output)
        
        # Print summary
        summary = results.get('summary', {})
        logger.info(f"Evaluation completed:")
        logger.info(f"  Total mutations: {summary.get('total_mutations', 0)}")
        logger.info(f"  Killed mutations: {summary.get('killed_mutations', 0)}")
        logger.info(f"  Mutation score: {summary.get('mutation_score', 0):.2%}")
        logger.info(f"Results saved to {output}")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)


@cli.command()
@click.option('--input', '-i', type=click.Path(exists=True),
              help='Input directory to analyze')
@click.option('--config', '-c', type=click.Path(exists=True),
              help='CI configuration file')
@click.option('--threshold', default=0.8, type=float,
              help='Quality threshold for mutations')
@click.option('--max-mutations', default=100, type=int,
              help='Maximum number of mutations')
@click.option('--report-format', type=click.Choice(['json', 'xml', 'html', 'github']),
              default='json', help='Report format')
@click.option('--fail-below-threshold', is_flag=True,
              help='Fail if mutation score is below threshold')
@click.pass_context
def ci(ctx, input, config, threshold, max_mutations, report_format, fail_below_threshold):
    """Run SemantiCoder in CI/CD mode."""
    logger = ctx.obj['logger']
    
    logger.info("Starting CI/CD mutation testing")
    
    try:
        # Load CI configuration
        if config:
            ci_config = load_config(config).get('ci', CIConfig())
        else:
            ci_config = CIConfig()
            ci_config.threshold = threshold
            ci_config.max_mutations = max_mutations
            ci_config.report_format = report_format
        
        # Auto-detect input directory if not provided
        if not input:
            input = Path.cwd()
            # Look for common source directories
            for src_dir in ['src', 'lib', 'app']:
                if (Path.cwd() / src_dir).exists():
                    input = Path.cwd() / src_dir
                    break
        
        input = Path(input)
        logger.info(f"Analyzing code in {input}")
        
        # Initialize SemantiCoder
        sc = SemantiCoder.from_pretrained(
            ctx.obj['configs']['model'].model_name,
            config=ctx.obj['configs']['model'].to_dict()
        )
        
        # Find files to analyze
        files_to_analyze = []
        for pattern in ci_config.include_patterns:
            files_to_analyze.extend(input.glob(pattern))
        
        # Filter out excluded files
        filtered_files = []
        for file_path in files_to_analyze:
            excluded = False
            for exclude_pattern in ci_config.exclude_patterns:
                if file_path.match(exclude_pattern):
                    excluded = True
                    break
            if not excluded:
                filtered_files.append(file_path)
        
        logger.info(f"Found {len(filtered_files)} files to analyze")
        
        # Generate mutations
        all_mutations = []
        mutations_per_file = max(1, ci_config.max_mutations // len(filtered_files))
        
        for file_path in filtered_files:
            try:
                mutations = sc.generate_mutations(
                    source_path=file_path,
                    num_mutations=mutations_per_file,
                    mutation_config=ctx.obj['configs']['mutation']
                )
                all_mutations.extend(mutations)
            except Exception as e:
                logger.warning(f"Failed to generate mutations for {file_path}: {e}")
        
        logger.info(f"Generated {len(all_mutations)} mutations")
        
        # Evaluate mutations
        if ci_config.test_command:
            evaluator = MutationEvaluator(
                test_command=ci_config.test_command,
                timeout=ci_config.test_timeout,
                parallel_workers=ci_config.parallel_workers
            )
            
            results = evaluator.evaluate_batch(all_mutations)
            mutation_score = results.get('summary', {}).get('mutation_score', 0)
            
            logger.info(f"Mutation score: {mutation_score:.2%}")
            
            # Generate report
            report_path = f"reports/mutation-report.{ci_config.report_format}"
            Path("reports").mkdir(exist_ok=True)
            
            if ci_config.report_format == 'json':
                with open(report_path, 'w') as f:
                    json.dump(results, f, indent=2, default=str)
            elif ci_config.report_format == 'github':
                _generate_github_comment(results, report_path)
            
            # Check threshold
            if fail_below_threshold and mutation_score < ci_config.min_mutation_score:
                logger.error(f"Mutation score {mutation_score:.2%} below threshold {ci_config.min_mutation_score:.2%}")
                sys.exit(1)
            
            logger.info(f"CI analysis completed. Report saved to {report_path}")
        else:
            logger.warning("No test command specified, skipping evaluation")
        
    except Exception as e:
        logger.error(f"CI analysis failed: {e}")
        sys.exit(1)


@cli.command()
@click.option('--model', '-m', help='Model to validate')
@click.option('--check-dependencies', is_flag=True, help='Check all dependencies')
@click.option('--check-parsers', is_flag=True, help='Check language parsers')
@click.option('--check-gpu', is_flag=True, help='Check GPU availability')
@click.pass_context
def validate(ctx, model, check_dependencies, check_parsers, check_gpu):
    """Validate SemantiCoder installation and setup."""
    logger = ctx.obj['logger']
    
    logger.info("Validating SemantiCoder setup")
    
    try:
        # Basic validation
        model_name = model or ctx.obj['configs']['model'].model_name
        sc = SemantiCoder(model_name=model_name)
        
        validation_results = sc.validate_setup()
        
        # Print results
        click.echo("\n=== SemantiCoder Validation Results ===")
        for check, result in validation_results.items():
            status = "✓" if result else "✗"
            color = "green" if result else "red"
            click.echo(f"{status} {check.replace('_', ' ').title()}", color=color)
        
        # Additional checks
        if check_dependencies:
            click.echo("\n=== Dependency Check ===")
            _check_dependencies()
        
        if check_parsers:
            click.echo("\n=== Parser Check ===")
            _check_parsers()
        
        if check_gpu:
            click.echo("\n=== GPU Check ===")
            _check_gpu()
        
        # Overall status
        all_passed = all(validation_results.values())
        if all_passed:
            click.echo("\n✓ All validations passed!", color="green")
        else:
            click.echo("\n✗ Some validations failed!", color="red")
            sys.exit(1)
        
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        sys.exit(1)


def _generate_github_comment(results: Dict[str, Any], output_path: str):
    """Generate GitHub comment format report."""
    summary = results.get('summary', {})
    
    comment = f"""
## 🧬 SemantiCoder Mutation Testing Report

### Summary
- **Total Mutations**: {summary.get('total_mutations', 0)}
- **Killed Mutations**: {summary.get('killed_mutations', 0)}
- **Survived Mutations**: {summary.get('survived_mutations', 0)}
- **Mutation Score**: {summary.get('mutation_score', 0):.1%}

### Quality Assessment
{'✅ Excellent' if summary.get('mutation_score', 0) > 0.8 else '⚠️ Needs Improvement' if summary.get('mutation_score', 0) > 0.6 else '❌ Poor'}

### Details
The mutation testing analysis found {summary.get('killed_mutations', 0)} out of {summary.get('total_mutations', 0)} mutations were detected by your test suite.

<details>
<summary>View Full Results</summary>

```json
{json.dumps(results, indent=2, default=str)}
```
</details>
"""
    
    with open(output_path, 'w') as f:
        f.write(comment)


def _check_dependencies():
    """Check if all dependencies are available."""
    dependencies = [
        'torch', 'transformers', 'numpy', 'scipy', 'sklearn',
        'datasets', 'accelerate', 'wandb', 'yaml', 'click',
        'rich', 'aiofiles', 'pydantic', 'tree_sitter'
    ]
    
    for dep in dependencies:
        try:
            __import__(dep)
            click.echo(f"✓ {dep}", color="green")
        except ImportError:
            click.echo(f"✗ {dep}", color="red")


def _check_parsers():
    """Check if language parsers are working."""
    try:
        from semanticoder.data import JavaScriptParser, TypeScriptParser
        
        js_parser = JavaScriptParser()
        js_parser.parse("function test() { return 42; }")
        click.echo("✓ JavaScript parser", color="green")
        
        ts_parser = TypeScriptParser()
        ts_parser.parse("function test(): number { return 42; }")
        click.echo("✓ TypeScript parser", color="green")
        
    except Exception as e:
        click.echo(f"✗ Parser error: {e}", color="red")


def _check_gpu():
    """Check GPU availability."""
    try:
        import torch
        
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            current_gpu = torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(current_gpu)
            click.echo(f"✓ CUDA available: {gpu_count} GPU(s)", color="green")
            click.echo(f"  Current GPU: {gpu_name}", color="green")
        else:
            click.echo("⚠️ CUDA not available, using CPU", color="yellow")
            
    except Exception as e:
        click.echo(f"✗ GPU check failed: {e}", color="red")


def main():
    """Main CLI entry point."""
    cli()


if __name__ == '__main__':
    main()

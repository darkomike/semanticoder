"""
Evaluation components for SemantiCoder mutation testing.

This module provides comprehensive evaluation capabilities including
mutation scoring, test execution, and quality metrics.
"""

import os
import json
import time
import subprocess
import tempfile
import shutil
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import statistics

from ..inference import MutationResult, InferenceEngine
from ..utils import Logger, MetricsTracker


logger = Logger(__name__)


@dataclass
class MutationTestResult:
    """Result of executing tests against a mutation."""
    mutation_id: int
    mutation_result: MutationResult
    test_passed: bool
    mutation_killed: bool
    execution_time: float
    exit_code: int
    stdout: str
    stderr: str
    error_message: Optional[str] = None
    coverage_data: Optional[Dict[str, Any]] = None


@dataclass
class EvaluationSummary:
    """Summary of mutation testing evaluation."""
    total_mutations: int
    mutations_killed: int
    mutations_survived: int
    mutation_score: float
    total_execution_time: float
    average_execution_time: float
    test_suite_quality: float
    coverage_percentage: float
    error_rate: float
    timeout_rate: float


class TestExecutor:
    """Executes test suites against mutated code."""
    
    def __init__(
        self,
        test_command: str,
        timeout: int = 60,
        working_directory: Optional[str] = None
    ):
        """
        Initialize test executor.
        
        Args:
            test_command: Command to run tests
            timeout: Test execution timeout in seconds
            working_directory: Working directory for test execution
        """
        self.test_command = test_command
        self.timeout = timeout
        self.working_directory = Path(working_directory) if working_directory else Path.cwd()
        
        logger.info(f"Test executor initialized: {test_command}")
    
    def execute_test(
        self,
        mutation_result: MutationResult,
        mutation_id: int,
        source_file_path: str
    ) -> MutationTestResult:
        """
        Execute tests against a single mutation.
        
        Args:
            mutation_result: Mutation to test
            mutation_id: Unique mutation identifier
            source_file_path: Path to original source file
            
        Returns:
            Test execution result
        """
        start_time = time.time()
        
        # Create temporary file with mutated code
        source_path = Path(source_file_path)
        temp_dir = None
        temp_file = None
        
        try:
            # Create temporary directory
            temp_dir = tempfile.mkdtemp(prefix="semanticoder_mutation_")
            temp_file = Path(temp_dir) / source_path.name
            
            # Write mutated code
            temp_file.write_text(mutation_result.mutated_code)
            
            # Copy any additional files needed for testing
            self._copy_test_dependencies(source_path.parent, temp_dir)
            
            # Execute tests
            result = subprocess.run(
                self.test_command.split(),
                cwd=temp_dir,
                capture_output=True,
                text=True,
                timeout=self.timeout
            )
            
            execution_time = time.time() - start_time
            
            # Determine if mutation was killed
            test_passed = result.returncode == 0
            mutation_killed = not test_passed  # If tests fail, mutation is killed
            
            return MutationTestResult(
                mutation_id=mutation_id,
                mutation_result=mutation_result,
                test_passed=test_passed,
                mutation_killed=mutation_killed,
                execution_time=execution_time,
                exit_code=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
                error_message=None if test_passed else "Test execution failed"
            )
            
        except subprocess.TimeoutExpired:
            execution_time = time.time() - start_time
            return MutationTestResult(
                mutation_id=mutation_id,
                mutation_result=mutation_result,
                test_passed=False,
                mutation_killed=False,  # Timeout doesn't count as killed
                execution_time=execution_time,
                exit_code=-1,
                stdout="",
                stderr="",
                error_message="Test execution timeout"
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            return MutationTestResult(
                mutation_id=mutation_id,
                mutation_result=mutation_result,
                test_passed=False,
                mutation_killed=False,
                execution_time=execution_time,
                exit_code=-1,
                stdout="",
                stderr="",
                error_message=f"Execution error: {str(e)}"
            )
            
        finally:
            # Clean up temporary files
            if temp_dir and Path(temp_dir).exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
    
    def _copy_test_dependencies(self, source_dir: Path, temp_dir: str):
        """Copy test dependencies to temporary directory."""
        temp_path = Path(temp_dir)
        
        # Common test files and directories to copy
        common_files = [
            'package.json',
            'tsconfig.json',
            'jest.config.js',
            'jest.config.json',
            '.babelrc',
            'babel.config.js',
            'webpack.config.js'
        ]
        
        common_dirs = [
            'node_modules',
            'test',
            'tests',
            '__tests__',
            'spec',
            'src'
        ]
        
        # Copy common configuration files
        for file_name in common_files:
            source_file = source_dir / file_name
            if source_file.exists():
                shutil.copy2(source_file, temp_path / file_name)
        
        # Copy common directories (but not node_modules - too large)
        for dir_name in common_dirs:
            if dir_name == 'node_modules':
                continue
            
            source_dir_path = source_dir / dir_name
            if source_dir_path.exists() and source_dir_path.is_dir():
                shutil.copytree(
                    source_dir_path,
                    temp_path / dir_name,
                    ignore=shutil.ignore_patterns('*.pyc', '__pycache__', 'node_modules')
                )


class MutationEvaluator:
    """Evaluates mutation testing results and computes quality metrics."""
    
    def __init__(
        self,
        inference_engine: InferenceEngine,
        test_executor: TestExecutor,
        parallel_workers: int = 4
    ):
        """
        Initialize mutation evaluator.
        
        Args:
            inference_engine: Engine for generating mutations
            test_executor: Executor for running tests
            parallel_workers: Number of parallel test executions
        """
        self.inference_engine = inference_engine
        self.test_executor = test_executor
        self.parallel_workers = parallel_workers
        
        self.metrics = MetricsTracker()
        
        logger.info(f"Mutation evaluator initialized with {parallel_workers} workers")
    
    def evaluate_mutations(
        self,
        source_file_path: str,
        num_mutations: int = 50,
        language: Optional[str] = None
    ) -> Tuple[List[MutationTestResult], EvaluationSummary]:
        """
        Evaluate mutations for a source file.
        
        Args:
            source_file_path: Path to source file to mutate
            num_mutations: Number of mutations to generate
            language: Programming language hint
            
        Returns:
            Tuple of (test results, evaluation summary)
        """
        start_time = time.time()
        
        # Read source code
        source_path = Path(source_file_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_file_path}")
        
        source_code = source_path.read_text()
        
        # Generate mutations
        logger.info(f"Generating {num_mutations} mutations for {source_file_path}")
        mutations = self.inference_engine.generate_mutations(
            source_code=source_code,
            num_mutations=num_mutations,
            language=language
        )
        
        if not mutations:
            logger.warning("No mutations generated")
            return [], self._create_empty_summary()
        
        logger.info(f"Generated {len(mutations)} mutations, executing tests...")
        
        # Execute tests in parallel
        test_results = self._execute_tests_parallel(mutations, source_file_path)
        
        # Compute evaluation summary
        evaluation_summary = self._compute_evaluation_summary(
            test_results, time.time() - start_time
        )
        
        # Update metrics
        self.metrics.record('evaluation_time', time.time() - start_time)
        self.metrics.record('mutations_evaluated', len(test_results))
        self.metrics.record('mutation_score', evaluation_summary.mutation_score)
        
        logger.info(f"Evaluation complete: {evaluation_summary.mutation_score:.2%} mutation score")
        
        return test_results, evaluation_summary
    
    def _execute_tests_parallel(
        self,
        mutations: List[MutationResult],
        source_file_path: str
    ) -> List[MutationTestResult]:
        """Execute tests for mutations in parallel."""
        test_results = []
        
        with ThreadPoolExecutor(max_workers=self.parallel_workers) as executor:
            # Submit all test executions
            futures = []
            for i, mutation in enumerate(mutations):
                future = executor.submit(
                    self.test_executor.execute_test,
                    mutation,
                    i,
                    source_file_path
                )
                futures.append(future)
            
            # Collect results as they complete
            for future in as_completed(futures):
                try:
                    result = future.result()
                    test_results.append(result)
                    
                    # Log progress
                    if len(test_results) % 10 == 0:
                        logger.info(f"Completed {len(test_results)}/{len(mutations)} test executions")
                        
                except Exception as e:
                    logger.error(f"Test execution failed: {str(e)}")
        
        # Sort results by mutation ID
        test_results.sort(key=lambda x: x.mutation_id)
        
        return test_results
    
    def _compute_evaluation_summary(
        self,
        test_results: List[MutationTestResult],
        total_time: float
    ) -> EvaluationSummary:
        """Compute evaluation summary from test results."""
        if not test_results:
            return self._create_empty_summary()
        
        total_mutations = len(test_results)
        mutations_killed = sum(1 for r in test_results if r.mutation_killed)
        mutations_survived = total_mutations - mutations_killed
        
        mutation_score = mutations_killed / total_mutations if total_mutations > 0 else 0.0
        
        execution_times = [r.execution_time for r in test_results]
        total_execution_time = sum(execution_times)
        average_execution_time = statistics.mean(execution_times) if execution_times else 0.0
        
        # Calculate error and timeout rates
        errors = sum(1 for r in test_results if r.error_message is not None)
        timeouts = sum(1 for r in test_results if "timeout" in (r.error_message or "").lower())
        
        error_rate = errors / total_mutations if total_mutations > 0 else 0.0
        timeout_rate = timeouts / total_mutations if total_mutations > 0 else 0.0
        
        # Estimate test suite quality based on mutation killing ability
        test_suite_quality = self._estimate_test_suite_quality(test_results)
        
        # Placeholder for coverage (would need integration with coverage tools)
        coverage_percentage = 0.0
        
        return EvaluationSummary(
            total_mutations=total_mutations,
            mutations_killed=mutations_killed,
            mutations_survived=mutations_survived,
            mutation_score=mutation_score,
            total_execution_time=total_execution_time,
            average_execution_time=average_execution_time,
            test_suite_quality=test_suite_quality,
            coverage_percentage=coverage_percentage,
            error_rate=error_rate,
            timeout_rate=timeout_rate
        )
    
    def _estimate_test_suite_quality(self, test_results: List[MutationTestResult]) -> float:
        """Estimate test suite quality based on mutation results."""
        if not test_results:
            return 0.0
        
        # Factors that indicate good test suite quality:
        # 1. High mutation kill rate
        # 2. Low error rate
        # 3. Consistent execution times
        # 4. High confidence mutations being killed
        
        kill_rate = sum(1 for r in test_results if r.mutation_killed) / len(test_results)
        error_rate = sum(1 for r in test_results if r.error_message) / len(test_results)
        
        # Weight by mutation confidence
        confidence_weighted_kills = sum(
            r.mutation_result.confidence_score for r in test_results if r.mutation_killed
        )
        total_confidence = sum(r.mutation_result.confidence_score for r in test_results)
        
        confidence_kill_rate = confidence_weighted_kills / total_confidence if total_confidence > 0 else 0.0
        
        # Combine factors
        quality_score = (
            0.4 * kill_rate +
            0.3 * confidence_kill_rate +
            0.2 * (1.0 - error_rate) +
            0.1 * min(1.0, kill_rate / 0.7)  # Bonus for high kill rates
        )
        
        return min(1.0, max(0.0, quality_score))
    
    def _create_empty_summary(self) -> EvaluationSummary:
        """Create empty evaluation summary."""
        return EvaluationSummary(
            total_mutations=0,
            mutations_killed=0,
            mutations_survived=0,
            mutation_score=0.0,
            total_execution_time=0.0,
            average_execution_time=0.0,
            test_suite_quality=0.0,
            coverage_percentage=0.0,
            error_rate=0.0,
            timeout_rate=0.0
        )
    
    def evaluate_batch(
        self,
        source_files: List[str],
        num_mutations_per_file: int = 20
    ) -> Dict[str, Tuple[List[MutationTestResult], EvaluationSummary]]:
        """
        Evaluate mutations for multiple source files.
        
        Args:
            source_files: List of source file paths
            num_mutations_per_file: Number of mutations per file
            
        Returns:
            Dictionary mapping file paths to evaluation results
        """
        results = {}
        
        for i, source_file in enumerate(source_files):
            logger.info(f"Evaluating {source_file} ({i+1}/{len(source_files)})")
            
            try:
                test_results, summary = self.evaluate_mutations(
                    source_file_path=source_file,
                    num_mutations=num_mutations_per_file
                )
                results[source_file] = (test_results, summary)
                
            except Exception as e:
                logger.error(f"Failed to evaluate {source_file}: {str(e)}")
                results[source_file] = ([], self._create_empty_summary())
        
        return results
    
    def generate_report(
        self,
        test_results: List[MutationTestResult],
        summary: EvaluationSummary,
        output_file: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate detailed evaluation report.
        
        Args:
            test_results: Test execution results
            summary: Evaluation summary
            output_file: Optional file to save report
            
        Returns:
            Report dictionary
        """
        # Group results by mutation type
        results_by_type = {}
        for result in test_results:
            mutation_type = result.mutation_result.mutation_type
            if mutation_type not in results_by_type:
                results_by_type[mutation_type] = []
            results_by_type[mutation_type].append(result)
        
        # Compute statistics by mutation type
        type_statistics = {}
        for mutation_type, type_results in results_by_type.items():
            killed = sum(1 for r in type_results if r.mutation_killed)
            total = len(type_results)
            
            type_statistics[mutation_type] = {
                'total_mutations': total,
                'killed': killed,
                'survived': total - killed,
                'kill_rate': killed / total if total > 0 else 0.0,
                'average_confidence': statistics.mean([
                    r.mutation_result.confidence_score for r in type_results
                ]) if type_results else 0.0,
                'average_execution_time': statistics.mean([
                    r.execution_time for r in type_results
                ]) if type_results else 0.0
            }
        
        # Find most effective mutations
        killed_mutations = [r for r in test_results if r.mutation_killed]
        killed_mutations.sort(key=lambda x: x.mutation_result.confidence_score, reverse=True)
        
        survived_mutations = [r for r in test_results if not r.mutation_killed and not r.error_message]
        survived_mutations.sort(key=lambda x: x.mutation_result.confidence_score, reverse=True)
        
        report = {
            'summary': asdict(summary),
            'statistics_by_type': type_statistics,
            'most_effective_mutations': [
                {
                    'mutation_id': r.mutation_id,
                    'mutation_type': r.mutation_result.mutation_type,
                    'confidence_score': r.mutation_result.confidence_score,
                    'execution_time': r.execution_time,
                    'mutated_code_preview': r.mutation_result.mutated_code[:100] + "..." if len(r.mutation_result.mutated_code) > 100 else r.mutation_result.mutated_code
                }
                for r in killed_mutations[:10]
            ],
            'escaped_mutations': [
                {
                    'mutation_id': r.mutation_id,
                    'mutation_type': r.mutation_result.mutation_type,
                    'confidence_score': r.mutation_result.confidence_score,
                    'execution_time': r.execution_time,
                    'mutated_code_preview': r.mutation_result.mutated_code[:100] + "..." if len(r.mutation_result.mutated_code) > 100 else r.mutation_result.mutated_code
                }
                for r in survived_mutations[:10]
            ],
            'execution_errors': [
                {
                    'mutation_id': r.mutation_id,
                    'error_message': r.error_message,
                    'exit_code': r.exit_code,
                    'stderr': r.stderr[:200] + "..." if len(r.stderr) > 200 else r.stderr
                }
                for r in test_results if r.error_message
            ],
            'metadata': {
                'total_test_results': len(test_results),
                'report_generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                'mutation_types_found': list(type_statistics.keys())
            }
        }
        
        # Save report if output file specified
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
            
            logger.info(f"Report saved to {output_path}")
        
        return report


def create_mutation_evaluator(
    model_path: str,
    test_command: str,
    inference_config: Optional[Dict[str, Any]] = None,
    test_timeout: int = 60,
    parallel_workers: int = 4
) -> MutationEvaluator:
    """
    Create a complete mutation evaluator.
    
    Args:
        model_path: Path to trained model
        test_command: Command to execute tests
        inference_config: Inference configuration
        test_timeout: Test execution timeout
        parallel_workers: Number of parallel workers
        
    Returns:
        Configured mutation evaluator
    """
    from ..inference import create_inference_engine
    from ..config import InferenceConfig
    
    # Create inference configuration
    if inference_config is None:
        inference_config = {}
    
    config = InferenceConfig(**inference_config)
    
    # Create inference engine
    inference_engine = create_inference_engine(model_path, config)
    
    # Create test executor
    test_executor = TestExecutor(
        test_command=test_command,
        timeout=test_timeout
    )
    
    # Create evaluator
    evaluator = MutationEvaluator(
        inference_engine=inference_engine,
        test_executor=test_executor,
        parallel_workers=parallel_workers
    )
    
    logger.info("Mutation evaluator created successfully")
    return evaluator

"""
Inference engine for SemantiCoder mutation generation.

This module provides optimized inference capabilities with batching,
caching, and async processing for production use.
"""

import asyncio
import time
import json
import hashlib
from typing import Dict, List, Any, Optional, Union, Tuple, Callable
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import threading
import queue

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ..config import ModelConfig, InferenceConfig
from ..models import MultiModalEncoder, MutationGenerator
from ..data import CodeParser, ParsedCode
from ..utils import Logger, MetricsTracker


logger = Logger(__name__)


@dataclass
class MutationResult:
    """Container for mutation generation results."""
    original_code: str
    mutated_code: str
    mutation_type: str
    mutation_position: Dict[str, int]
    confidence_score: float
    semantic_similarity: float
    generation_time: float
    language: str
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class InferenceMetrics:
    """Container for inference performance metrics."""
    total_requests: int
    successful_generations: int
    failed_generations: int
    average_generation_time: float
    cache_hit_rate: float
    total_tokens_processed: int
    throughput_per_second: float


class InferenceCache:
    """LRU cache for inference results."""
    
    def __init__(self, max_size: int = 1000):
        """Initialize cache with maximum size."""
        self.max_size = max_size
        self.cache = {}
        self.access_order = []
        self.lock = threading.RLock()
    
    def _make_key(self, source_code: str, num_mutations: int, config_hash: str) -> str:
        """Create cache key from inputs."""
        content = f"{source_code}:{num_mutations}:{config_hash}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(
        self,
        source_code: str,
        num_mutations: int,
        config_hash: str
    ) -> Optional[List[MutationResult]]:
        """Get cached results."""
        key = self._make_key(source_code, num_mutations, config_hash)
        
        with self.lock:
            if key in self.cache:
                # Update access order
                self.access_order.remove(key)
                self.access_order.append(key)
                return self.cache[key]
        
        return None
    
    def put(
        self,
        source_code: str,
        num_mutations: int,
        config_hash: str,
        results: List[MutationResult]
    ):
        """Store results in cache."""
        key = self._make_key(source_code, num_mutations, config_hash)
        
        with self.lock:
            # Remove oldest items if at capacity
            while len(self.cache) >= self.max_size:
                oldest_key = self.access_order.pop(0)
                del self.cache[oldest_key]
            
            # Add new item
            self.cache[key] = results
            if key not in self.access_order:
                self.access_order.append(key)
    
    def clear(self):
        """Clear all cached results."""
        with self.lock:
            self.cache.clear()
            self.access_order.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self.lock:
            return {
                'size': len(self.cache),
                'max_size': self.max_size,
                'utilization': len(self.cache) / self.max_size
            }


class BatchProcessor:
    """Batch processor for efficient inference."""
    
    def __init__(
        self,
        model: MutationGenerator,
        tokenizer: Any,
        config: InferenceConfig,
        device: torch.device
    ):
        """Initialize batch processor."""
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        
        self.batch_queue = queue.Queue(maxsize=config.max_batch_size * 2)
        self.result_queues = {}
        self.processing_thread = None
        self.is_running = False
    
    def start(self):
        """Start batch processing thread."""
        if self.is_running:
            return
        
        self.is_running = True
        self.processing_thread = threading.Thread(target=self._process_batches)
        self.processing_thread.start()
        logger.info("Batch processor started")
    
    def stop(self):
        """Stop batch processing thread."""
        self.is_running = False
        if self.processing_thread:
            self.processing_thread.join()
        logger.info("Batch processor stopped")
    
    def add_request(
        self,
        request_id: str,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_mutations: int
    ) -> queue.Queue:
        """Add request to batch queue."""
        result_queue = queue.Queue()
        self.result_queues[request_id] = result_queue
        
        self.batch_queue.put({
            'request_id': request_id,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'num_mutations': num_mutations
        })
        
        return result_queue
    
    def _process_batches(self):
        """Process batches in background thread."""
        batch_items = []
        
        while self.is_running:
            try:
                # Collect items for batch
                while len(batch_items) < self.config.max_batch_size:
                    try:
                        item = self.batch_queue.get(timeout=0.1)
                        batch_items.append(item)
                    except queue.Empty:
                        break
                
                if not batch_items:
                    continue
                
                # Process batch
                self._process_batch(batch_items)
                batch_items = []
                
            except Exception as e:
                logger.error(f"Batch processing error: {str(e)}")
                # Return errors to result queues
                for item in batch_items:
                    if item['request_id'] in self.result_queues:
                        self.result_queues[item['request_id']].put(('error', str(e)))
                batch_items = []
    
    def _process_batch(self, batch_items: List[Dict[str, Any]]):
        """Process a batch of requests."""
        try:
            # Prepare batch tensors
            batch_input_ids = torch.stack([item['input_ids'] for item in batch_items])
            batch_attention_mask = torch.stack([item['attention_mask'] for item in batch_items])
            max_mutations = max(item['num_mutations'] for item in batch_items)
            
            # Move to device
            batch_input_ids = batch_input_ids.to(self.device)
            batch_attention_mask = batch_attention_mask.to(self.device)
            
            # Generate mutations
            with torch.no_grad():
                outputs = self.model(
                    input_ids=batch_input_ids,
                    attention_mask=batch_attention_mask,
                    num_mutations=max_mutations
                )
            
            # Distribute results
            for i, item in enumerate(batch_items):
                request_id = item['request_id']
                if request_id in self.result_queues:
                    # Extract results for this item
                    item_outputs = {
                        key: value[i] if isinstance(value, torch.Tensor) and value.dim() > 0 else value
                        for key, value in outputs.items()
                    }
                    self.result_queues[request_id].put(('success', item_outputs))
        
        except Exception as e:
            logger.error(f"Batch inference error: {str(e)}")
            # Return errors to all requests in batch
            for item in batch_items:
                request_id = item['request_id']
                if request_id in self.result_queues:
                    self.result_queues[request_id].put(('error', str(e)))


class InferenceEngine:
    """High-performance inference engine for mutation generation."""
    
    def __init__(
        self,
        model: MutationGenerator,
        tokenizer: Any,
        config: InferenceConfig,
        device: Optional[torch.device] = None
    ):
        """
        Initialize inference engine.
        
        Args:
            model: Trained mutation generator model
            tokenizer: Tokenizer for text processing
            config: Inference configuration
            device: Device for computation
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Move model to device and set to eval mode
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize components
        self.parser = CodeParser()
        self.cache = InferenceCache(max_size=config.cache_size) if config.cache_enabled else None
        self.metrics = MetricsTracker()
        
        # Batch processing
        self.batch_processor = None
        if config.batch_size > 1:
            self.batch_processor = BatchProcessor(
                model=self.model,
                tokenizer=self.tokenizer,
                config=config,
                device=self.device
            )
            self.batch_processor.start()
        
        # Thread pool for async processing
        self.thread_pool = ThreadPoolExecutor(max_workers=config.max_workers)
        
        # Configuration hash for caching
        self.config_hash = self._compute_config_hash()
        
        logger.info(f"Inference engine initialized on device: {self.device}")
    
    def _compute_config_hash(self) -> str:
        """Compute hash of configuration for cache invalidation."""
        config_str = json.dumps(self.config.__dict__, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    def generate_mutations(
        self,
        source_code: str,
        num_mutations: int = 5,
        language: Optional[str] = None,
        mutation_config: Optional[Dict[str, Any]] = None
    ) -> List[MutationResult]:
        """
        Generate mutations for source code.
        
        Args:
            source_code: Source code to mutate
            num_mutations: Number of mutations to generate
            language: Programming language hint
            mutation_config: Additional mutation configuration
            
        Returns:
            List of mutation results
        """
        start_time = time.time()
        
        # Check cache first
        if self.cache:
            cached_results = self.cache.get(source_code, num_mutations, self.config_hash)
            if cached_results:
                self.metrics.increment('cache_hits')
                return cached_results
            self.metrics.increment('cache_misses')
        
        try:
            # Parse source code
            parsed_code = self.parser.parse(source_code, language=language)
            
            if parsed_code.syntax_errors:
                logger.warning(f"Syntax errors in source code: {parsed_code.syntax_errors}")
            
            # Tokenize input
            encoding = self.tokenizer(
                source_code,
                max_length=self.config.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            # Generate mutations
            if self.batch_processor:
                # Use batch processing
                request_id = f"req_{int(time.time() * 1000000)}"
                result_queue = self.batch_processor.add_request(
                    request_id, input_ids.squeeze(0), attention_mask.squeeze(0), num_mutations
                )
                
                # Wait for result
                try:
                    status, result = result_queue.get(timeout=self.config.timeout)
                    if status == 'error':
                        raise RuntimeError(result)
                    outputs = result
                except queue.Empty:
                    raise TimeoutError("Inference timeout")
            else:
                # Direct inference
                with torch.no_grad():
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        num_mutations=num_mutations
                    )
            
            # Process outputs into mutation results
            results = self._process_outputs(
                outputs=outputs,
                original_code=source_code,
                parsed_code=parsed_code,
                generation_time=time.time() - start_time
            )
            
            # Cache results
            if self.cache:
                self.cache.put(source_code, num_mutations, self.config_hash, results)
            
            # Update metrics
            self.metrics.increment('successful_generations')
            self.metrics.record('generation_time', time.time() - start_time)
            self.metrics.record('tokens_processed', input_ids.numel())
            
            return results
            
        except Exception as e:
            logger.error(f"Mutation generation failed: {str(e)}")
            self.metrics.increment('failed_generations')
            raise
    
    async def generate_mutations_async(
        self,
        source_code: str,
        num_mutations: int = 5,
        language: Optional[str] = None,
        mutation_config: Optional[Dict[str, Any]] = None
    ) -> List[MutationResult]:
        """
        Generate mutations asynchronously.
        
        Args:
            source_code: Source code to mutate
            num_mutations: Number of mutations to generate
            language: Programming language hint
            mutation_config: Additional mutation configuration
            
        Returns:
            List of mutation results
        """
        loop = asyncio.get_event_loop()
        
        return await loop.run_in_executor(
            self.thread_pool,
            self.generate_mutations,
            source_code,
            num_mutations,
            language,
            mutation_config
        )
    
    def generate_mutations_batch(
        self,
        source_codes: List[str],
        num_mutations: int = 5,
        language: Optional[str] = None
    ) -> List[List[MutationResult]]:
        """
        Generate mutations for multiple source codes.
        
        Args:
            source_codes: List of source codes to mutate
            num_mutations: Number of mutations per source
            language: Programming language hint
            
        Returns:
            List of mutation results for each source code
        """
        if not source_codes:
            return []
        
        # Process in parallel
        futures = []
        for source_code in source_codes:
            future = self.thread_pool.submit(
                self.generate_mutations,
                source_code,
                num_mutations,
                language
            )
            futures.append(future)
        
        # Collect results
        results = []
        for future in futures:
            try:
                result = future.result(timeout=self.config.timeout)
                results.append(result)
            except Exception as e:
                logger.error(f"Batch generation failed: {str(e)}")
                results.append([])
        
        return results
    
    def _process_outputs(
        self,
        outputs: Dict[str, torch.Tensor],
        original_code: str,
        parsed_code: ParsedCode,
        generation_time: float
    ) -> List[MutationResult]:
        """Process model outputs into mutation results."""
        results = []
        
        # Extract generated tokens and positions
        generated_tokens = outputs.get('generated_tokens')
        target_positions = outputs.get('target_positions')
        confidence_scores = outputs.get('confidence_scores')
        
        if generated_tokens is None:
            logger.warning("No generated tokens in model output")
            return []
        
        # Convert tensors to CPU if needed
        if isinstance(generated_tokens, torch.Tensor):
            generated_tokens = generated_tokens.cpu()
        if isinstance(target_positions, torch.Tensor):
            target_positions = target_positions.cpu()
        if isinstance(confidence_scores, torch.Tensor):
            confidence_scores = confidence_scores.cpu().numpy()
        
        # Process each mutation
        num_mutations = generated_tokens.size(0) if isinstance(generated_tokens, torch.Tensor) else len(generated_tokens)
        
        for i in range(num_mutations):
            try:
                # Decode mutated code
                if isinstance(generated_tokens, torch.Tensor):
                    mutation_tokens = generated_tokens[i]
                else:
                    mutation_tokens = generated_tokens[i]
                
                mutated_code = self.tokenizer.decode(
                    mutation_tokens,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True
                )
                
                # Get mutation position
                if target_positions is not None:
                    if isinstance(target_positions, torch.Tensor):
                        position = target_positions[i].item()
                    else:
                        position = target_positions[i]
                    
                    # Convert token position to line/column (approximation)
                    lines_before = original_code[:position].count('\n')
                    line_start = original_code.rfind('\n', 0, position) + 1
                    column = position - line_start
                    
                    mutation_position = {
                        'line': lines_before + 1,
                        'column': column,
                        'token_position': position
                    }
                else:
                    mutation_position = {'line': 1, 'column': 0, 'token_position': 0}
                
                # Get confidence score
                confidence = confidence_scores[i] if confidence_scores is not None else 0.5
                
                # Compute semantic similarity (simplified)
                semantic_similarity = self._compute_semantic_similarity(
                    original_code, mutated_code
                )
                
                # Determine mutation type (simplified)
                mutation_type = self._classify_mutation_type(original_code, mutated_code)
                
                result = MutationResult(
                    original_code=original_code,
                    mutated_code=mutated_code,
                    mutation_type=mutation_type,
                    mutation_position=mutation_position,
                    confidence_score=float(confidence),
                    semantic_similarity=semantic_similarity,
                    generation_time=generation_time,
                    language=parsed_code.language,
                    metadata={
                        'has_syntax_errors': len(parsed_code.syntax_errors) > 0,
                        'ast_tokens': len(parsed_code.tokens)
                    }
                )
                
                results.append(result)
                
            except Exception as e:
                logger.error(f"Failed to process mutation {i}: {str(e)}")
                continue
        
        return results
    
    def _compute_semantic_similarity(self, original: str, mutated: str) -> float:
        """Compute semantic similarity between original and mutated code."""
        # Simple similarity based on edit distance
        import difflib
        
        ratio = difflib.SequenceMatcher(None, original, mutated).ratio()
        return ratio
    
    def _classify_mutation_type(self, original: str, mutated: str) -> str:
        """Classify the type of mutation applied."""
        # Simple classification based on common patterns
        if len(mutated) > len(original):
            return "insertion"
        elif len(mutated) < len(original):
            return "deletion"
        else:
            # Check for operator changes
            operators = ['+', '-', '*', '/', '==', '!=', '<', '>', '<=', '>=', '&&', '||']
            for op in operators:
                if op in original and op not in mutated:
                    return "operator_replacement"
                elif op not in original and op in mutated:
                    return "operator_replacement"
            
            return "substitution"
    
    def get_metrics(self) -> InferenceMetrics:
        """Get inference performance metrics."""
        stats = self.metrics.get_summary()
        cache_stats = self.cache.get_stats() if self.cache else {}
        
        total_requests = stats.get('successful_generations', 0) + stats.get('failed_generations', 0)
        cache_hits = stats.get('cache_hits', 0)
        cache_misses = stats.get('cache_misses', 0)
        total_cache_requests = cache_hits + cache_misses
        
        return InferenceMetrics(
            total_requests=total_requests,
            successful_generations=stats.get('successful_generations', 0),
            failed_generations=stats.get('failed_generations', 0),
            average_generation_time=stats.get('generation_time', {}).get('mean', 0.0),
            cache_hit_rate=cache_hits / max(total_cache_requests, 1),
            total_tokens_processed=stats.get('tokens_processed', {}).get('sum', 0),
            throughput_per_second=total_requests / max(stats.get('generation_time', {}).get('sum', 1), 1)
        )
    
    def reset_metrics(self):
        """Reset all metrics."""
        self.metrics.reset()
        if self.cache:
            self.cache.clear()
    
    def shutdown(self):
        """Shutdown the inference engine."""
        if self.batch_processor:
            self.batch_processor.stop()
        
        self.thread_pool.shutdown(wait=True)
        logger.info("Inference engine shutdown complete")


def create_inference_engine(
    model_path: str,
    config: InferenceConfig,
    device: Optional[torch.device] = None
) -> InferenceEngine:
    """
    Create inference engine from saved model.
    
    Args:
        model_path: Path to saved model directory
        config: Inference configuration
        device: Computation device
        
    Returns:
        Configured inference engine
    """
    model_dir = Path(model_path)
    
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    
    # Load configurations
    with open(model_dir / "model_config.json", 'r') as f:
        model_config_dict = json.load(f)
    
    from ..config import ModelConfig
    model_config = ModelConfig(**model_config_dict)
    
    # Load tokenizer
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
    except Exception as e:
        logger.error(f"Failed to load tokenizer: {str(e)}")
        raise
    
    # Load model
    try:
        from transformers import AutoModel
        base_model = AutoModel.from_pretrained(model_config.model_name)
        encoder = MultiModalEncoder(base_model, model_config)
        model = MutationGenerator(encoder, model_config)
        
        # Load trained weights
        model_weights_path = model_dir / "model.pt"
        if model_weights_path.exists():
            model.load_state_dict(torch.load(model_weights_path, map_location=device))
        
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise
    
    # Create inference engine
    engine = InferenceEngine(
        model=model,
        tokenizer=tokenizer,
        config=config,
        device=device
    )
    
    logger.info(f"Inference engine created from model: {model_dir}")
    return engine

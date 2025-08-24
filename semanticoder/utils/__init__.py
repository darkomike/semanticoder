"""
Utility functions and helper classes for SemantiCoder.

This module provides logging, metrics tracking, configuration management,
and other utility functions used throughout the framework.
"""

import os
import sys
import logging
import json
import time
import threading
from typing import Dict, List, Any, Optional, Union, Callable
from pathlib import Path
from collections import defaultdict, deque
import statistics
from datetime import datetime
import traceback


class Logger:
    """Enhanced logger with context management and structured logging."""
    
    def __init__(
        self,
        name: str,
        level: str = "INFO",
        format_type: str = "detailed",
        log_to_file: bool = False,
        log_file: Optional[str] = None
    ):
        """
        Initialize logger.
        
        Args:
            name: Logger name
            level: Logging level
            format_type: Format type ('simple', 'detailed', 'json')
            log_to_file: Whether to log to file
            log_file: Optional log file path
        """
        self.name = name
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))
        
        # Context storage
        self._context = threading.local()
        
        # Setup formatters
        if format_type == "json":
            formatter = JsonFormatter()
        elif format_type == "detailed":
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s'
            )
        else:
            formatter = logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s'
            )
        
        # Setup handlers
        if not self.logger.handlers:
            # Console handler
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)
            
            # File handler
            if log_to_file:
                log_path = Path(log_file) if log_file else Path("semanticoder.log")
                log_path.parent.mkdir(parents=True, exist_ok=True)
                
                file_handler = logging.FileHandler(log_path)
                file_handler.setFormatter(formatter)
                self.logger.addHandler(file_handler)
    
    def set_context(self, **kwargs):
        """Set context variables for logging."""
        if not hasattr(self._context, 'data'):
            self._context.data = {}
        self._context.data.update(kwargs)
    
    def clear_context(self):
        """Clear all context variables."""
        if hasattr(self._context, 'data'):
            self._context.data.clear()
    
    def get_context(self) -> Dict[str, Any]:
        """Get current context variables."""
        if hasattr(self._context, 'data'):
            return self._context.data.copy()
        return {}
    
    def _format_message(self, message: str) -> str:
        """Format message with context."""
        if hasattr(self._context, 'data') and self._context.data:
            context_str = " | ".join(f"{k}={v}" for k, v in self._context.data.items())
            return f"{message} | {context_str}"
        return message
    
    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self.set_context(**kwargs)
        self.logger.debug(self._format_message(message))
    
    def info(self, message: str, **kwargs):
        """Log info message."""
        self.set_context(**kwargs)
        self.logger.info(self._format_message(message))
    
    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self.set_context(**kwargs)
        self.logger.warning(self._format_message(message))
    
    def error(self, message: str, **kwargs):
        """Log error message."""
        self.set_context(**kwargs)
        self.logger.error(self._format_message(message))
    
    def critical(self, message: str, **kwargs):
        """Log critical message."""
        self.set_context(**kwargs)
        self.logger.critical(self._format_message(message))
    
    def exception(self, message: str, **kwargs):
        """Log exception with traceback."""
        self.set_context(**kwargs)
        self.logger.exception(self._format_message(message))
    
    def log_metrics(self, metrics: Dict[str, Any], prefix: str = ""):
        """Log metrics dictionary."""
        prefix_str = f"{prefix}/" if prefix else ""
        for key, value in metrics.items():
            self.info(f"METRIC: {prefix_str}{key}={value}")
    
    def log_performance(self, operation: str, duration: float, **kwargs):
        """Log performance metrics."""
        self.set_context(operation=operation, duration=duration, **kwargs)
        self.info(f"PERFORMANCE: {operation} took {duration:.4f}s")


class JsonFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def format(self, record):
        """Format log record as JSON."""
        log_entry = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        if record.exc_info:
            log_entry['exception'] = traceback.format_exception(*record.exc_info)
        
        return json.dumps(log_entry)


class MetricsTracker:
    """Thread-safe metrics tracking with statistical aggregation."""
    
    def __init__(self, max_history: int = 10000):
        """
        Initialize metrics tracker.
        
        Args:
            max_history: Maximum number of values to keep in history
        """
        self.max_history = max_history
        self._metrics = defaultdict(list)
        self._counters = defaultdict(int)
        self._timers = defaultdict(list)
        self._lock = threading.RLock()
        
    def record(self, metric_name: str, value: Union[int, float]):
        """Record a metric value."""
        with self._lock:
            self._metrics[metric_name].append(value)
            # Keep only recent values
            if len(self._metrics[metric_name]) > self.max_history:
                self._metrics[metric_name] = self._metrics[metric_name][-self.max_history:]
    
    def increment(self, counter_name: str, value: int = 1):
        """Increment a counter."""
        with self._lock:
            self._counters[counter_name] += value
    
    def time_operation(self, operation_name: str):
        """Context manager for timing operations."""
        return TimerContext(self, operation_name)
    
    def record_timer(self, timer_name: str, duration: float):
        """Record timer duration."""
        with self._lock:
            self._timers[timer_name].append(duration)
            if len(self._timers[timer_name]) > self.max_history:
                self._timers[timer_name] = self._timers[timer_name][-self.max_history:]
    
    def get_metric_stats(self, metric_name: str) -> Dict[str, float]:
        """Get statistics for a metric."""
        with self._lock:
            values = self._metrics.get(metric_name, [])
            if not values:
                return {}
            
            return {
                'count': len(values),
                'sum': sum(values),
                'mean': statistics.mean(values),
                'median': statistics.median(values),
                'min': min(values),
                'max': max(values),
                'stdev': statistics.stdev(values) if len(values) > 1 else 0.0
            }
    
    def get_counter_value(self, counter_name: str) -> int:
        """Get current counter value."""
        with self._lock:
            return self._counters.get(counter_name, 0)
    
    def get_timer_stats(self, timer_name: str) -> Dict[str, float]:
        """Get statistics for a timer."""
        with self._lock:
            durations = self._timers.get(timer_name, [])
            if not durations:
                return {}
            
            return {
                'count': len(durations),
                'total_time': sum(durations),
                'mean_time': statistics.mean(durations),
                'median_time': statistics.median(durations),
                'min_time': min(durations),
                'max_time': max(durations),
                'stdev_time': statistics.stdev(durations) if len(durations) > 1 else 0.0
            }
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all metrics."""
        with self._lock:
            summary = {
                'metrics': {},
                'counters': dict(self._counters),
                'timers': {}
            }
            
            for metric_name in self._metrics:
                summary['metrics'][metric_name] = self.get_metric_stats(metric_name)
            
            for timer_name in self._timers:
                summary['timers'][timer_name] = self.get_timer_stats(timer_name)
            
            return summary
    
    def reset(self):
        """Reset all metrics."""
        with self._lock:
            self._metrics.clear()
            self._counters.clear()
            self._timers.clear()


class TimerContext:
    """Context manager for timing operations."""
    
    def __init__(self, tracker: MetricsTracker, operation_name: str):
        """Initialize timer context."""
        self.tracker = tracker
        self.operation_name = operation_name
        self.start_time = None
    
    def __enter__(self):
        """Start timing."""
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop timing and record duration."""
        if self.start_time:
            duration = time.time() - self.start_time
            self.tracker.record_timer(self.operation_name, duration)


__all__ = [
    "Logger",
    "MetricsTracker", 
    "TimerContext",
    "JsonFormatter",
]

"""
Logging utilities for SemantiCoder framework.

Provides structured logging with different levels and output formats.
"""

import logging
import sys
import os
from pathlib import Path
from typing import Optional, Dict, Any, Union
import json
import time
from datetime import datetime


class Logger:
    """
    Enhanced logger for SemantiCoder with structured logging support.
    
    Args:
        name: Logger name
        level: Logging level
        log_file: Optional log file path
        structured: Whether to use structured logging
    """
    
    def __init__(
        self,
        name: str = "semanticoder",
        level: Union[str, int] = logging.INFO,
        log_file: Optional[Union[str, Path]] = None,
        structured: bool = True
    ):
        self.name = name
        self.structured = structured
        self.logger = logging.getLogger(name)
        
        # Set level
        if isinstance(level, str):
            level = getattr(logging, level.upper())
        self.logger.setLevel(level)
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        
        if structured:
            console_formatter = StructuredFormatter()
        else:
            console_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # File handler
        if log_file:
            log_file = Path(log_file)
            log_file.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(level)
            
            if structured:
                file_formatter = StructuredFormatter(include_colors=False)
            else:
                file_formatter = logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                )
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
        
        self.start_time = time.time()
        self.context = {}
    
    def set_context(self, **kwargs):
        """Set logging context that will be included in all log messages."""
        self.context.update(kwargs)
    
    def clear_context(self):
        """Clear logging context."""
        self.context.clear()
    
    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self._log(logging.DEBUG, message, **kwargs)
    
    def info(self, message: str, **kwargs):
        """Log info message."""
        self._log(logging.INFO, message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self._log(logging.WARNING, message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message."""
        self._log(logging.ERROR, message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message."""
        self._log(logging.CRITICAL, message, **kwargs)
    
    def log_performance(self, operation: str, duration: float, **kwargs):
        """Log performance metrics."""
        self.info(
            f"Performance: {operation}",
            duration=duration,
            operation=operation,
            **kwargs
        )
    
    def log_metrics(self, metrics: Dict[str, Any], prefix: str = ""):
        """Log metrics dictionary."""
        for key, value in metrics.items():
            metric_name = f"{prefix}.{key}" if prefix else key
            self.info(f"Metric: {metric_name} = {value}", metric=metric_name, value=value)
    
    def log_exception(self, exception: Exception, message: str = "Exception occurred"):
        """Log exception with traceback."""
        self.error(
            message,
            exception_type=type(exception).__name__,
            exception_message=str(exception),
            exc_info=True
        )
    
    def _log(self, level: int, message: str, **kwargs):
        """Internal logging method."""
        # Combine context with kwargs
        log_data = {**self.context, **kwargs}
        
        if self.structured:
            # For structured logging, pass extra data
            self.logger.log(level, message, extra={'data': log_data})
        else:
            # For standard logging, format as string
            if log_data:
                formatted_data = " | ".join(f"{k}={v}" for k, v in log_data.items())
                message = f"{message} | {formatted_data}"
            self.logger.log(level, message)


class StructuredFormatter(logging.Formatter):
    """
    Structured formatter that outputs JSON-like logs.
    """
    
    def __init__(self, include_colors: bool = True):
        super().__init__()
        self.include_colors = include_colors
        
        # Color codes
        self.colors = {
            'DEBUG': '\033[36m',     # Cyan
            'INFO': '\033[32m',      # Green
            'WARNING': '\033[33m',   # Yellow
            'ERROR': '\033[31m',     # Red
            'CRITICAL': '\033[35m',  # Magenta
            'RESET': '\033[0m'       # Reset
        }
    
    def format(self, record):
        """Format log record as structured JSON."""
        # Base log data
        log_data = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        # Add extra data if available
        if hasattr(record, 'data') and record.data:
            log_data.update(record.data)
        
        # Add exception info if available
        if record.exc_info:
            log_data['exception'] = self.formatException(record.exc_info)
        
        # Format as JSON
        formatted = json.dumps(log_data, default=str, separators=(',', ':'))
        
        # Add colors for console output
        if self.include_colors and sys.stdout.isatty():
            color = self.colors.get(record.levelname, '')
            reset = self.colors['RESET']
            formatted = f"{color}{formatted}{reset}"
        
        return formatted


class PerformanceLogger:
    """
    Context manager for logging performance metrics.
    
    Usage:
        with PerformanceLogger(logger, "operation_name"):
            # perform operation
            pass
    """
    
    def __init__(self, logger: Logger, operation: str, **kwargs):
        self.logger = logger
        self.operation = operation
        self.kwargs = kwargs
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        self.logger.debug(f"Starting {self.operation}", **self.kwargs)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.time() - self.start_time
        
        if exc_type is None:
            self.logger.log_performance(self.operation, duration, **self.kwargs)
        else:
            self.logger.error(
                f"Failed {self.operation}",
                duration=duration,
                exception_type=exc_type.__name__,
                **self.kwargs
            )
        
        return False  # Don't suppress exceptions


class MetricsLogger:
    """
    Specialized logger for metrics and monitoring data.
    """
    
    def __init__(self, logger: Logger):
        self.logger = logger
        self.metrics_buffer = []
        self.buffer_size = 100
    
    def log_metric(
        self,
        name: str,
        value: Union[int, float],
        unit: str = "",
        tags: Optional[Dict[str, str]] = None
    ):
        """Log a single metric."""
        metric_data = {
            'metric_name': name,
            'metric_value': value,
            'metric_unit': unit,
            'timestamp': time.time()
        }
        
        if tags:
            metric_data['tags'] = tags
        
        self.metrics_buffer.append(metric_data)
        
        # Flush buffer if full
        if len(self.metrics_buffer) >= self.buffer_size:
            self.flush()
    
    def log_counter(self, name: str, value: int = 1, tags: Optional[Dict[str, str]] = None):
        """Log a counter metric."""
        self.log_metric(name, value, "count", tags)
    
    def log_gauge(self, name: str, value: float, tags: Optional[Dict[str, str]] = None):
        """Log a gauge metric."""
        self.log_metric(name, value, "gauge", tags)
    
    def log_histogram(self, name: str, value: float, tags: Optional[Dict[str, str]] = None):
        """Log a histogram metric."""
        self.log_metric(name, value, "histogram", tags)
    
    def flush(self):
        """Flush metrics buffer to logger."""
        if self.metrics_buffer:
            for metric in self.metrics_buffer:
                self.logger.info("Metric", **metric)
            self.metrics_buffer.clear()
    
    def __del__(self):
        """Ensure metrics are flushed on destruction."""
        self.flush()


# Default logger instance
default_logger = Logger()


def get_logger(name: str = "semanticoder") -> Logger:
    """Get a logger instance."""
    return Logger(name)


def setup_logging(
    level: Union[str, int] = "INFO",
    log_file: Optional[str] = None,
    structured: bool = True
) -> Logger:
    """
    Setup logging for the application.
    
    Args:
        level: Logging level
        log_file: Optional log file path
        structured: Whether to use structured logging
        
    Returns:
        Configured logger instance
    """
    return Logger(
        name="semanticoder",
        level=level,
        log_file=log_file,
        structured=structured
    )

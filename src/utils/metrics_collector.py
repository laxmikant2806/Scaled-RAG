"""
Metrics Collector Module - Production-Grade Observability

This module provides comprehensive metrics collection:
- Latency tracking per component
- Token usage and cost estimation
- Hallucination rate tracking
- Prometheus-compatible metrics

Design Principles:
- Low overhead collection
- Thread-safe operations
- Aggregation support
- Export to multiple formats
"""

from __future__ import annotations

import statistics
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Generator,
    List,
    Optional,
    Tuple,
    Union,
)

import yaml

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class MetricType(Enum):
    """Types of metrics."""
    COUNTER = auto()      # Monotonically increasing value
    GAUGE = auto()        # Value that can go up or down
    HISTOGRAM = auto()    # Distribution of values


@dataclass
class LatencyMetric:
    """Latency metric with percentile tracking."""
    name: str
    values: List[float] = field(default_factory=list)
    
    def record(self, value: float) -> None:
        """Record a latency value."""
        self.values.append(value)
    
    @property
    def count(self) -> int:
        return len(self.values)
    
    @property
    def mean(self) -> float:
        if not self.values:
            return 0.0
        return statistics.mean(self.values)
    
    @property
    def median(self) -> float:
        if not self.values:
            return 0.0
        return statistics.median(self.values)
    
    @property
    def p95(self) -> float:
        if len(self.values) < 20:
            return self.max
        sorted_values = sorted(self.values)
        idx = int(len(sorted_values) * 0.95)
        return sorted_values[idx]
    
    @property
    def p99(self) -> float:
        if len(self.values) < 100:
            return self.max
        sorted_values = sorted(self.values)
        idx = int(len(sorted_values) * 0.99)
        return sorted_values[idx]
    
    @property
    def min(self) -> float:
        return min(self.values) if self.values else 0.0
    
    @property
    def max(self) -> float:
        return max(self.values) if self.values else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "count": self.count,
            "mean": round(self.mean, 4),
            "median": round(self.median, 4),
            "p95": round(self.p95, 4),
            "p99": round(self.p99, 4),
            "min": round(self.min, 4),
            "max": round(self.max, 4)
        }


@dataclass
class Counter:
    """Simple counter metric."""
    name: str
    value: int = 0
    
    def increment(self, amount: int = 1) -> None:
        self.value += amount
    
    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "value": self.value}


@dataclass
class Gauge:
    """Gauge metric that can increase or decrease."""
    name: str
    value: float = 0.0
    
    def set(self, value: float) -> None:
        self.value = value
    
    def increment(self, amount: float = 1.0) -> None:
        self.value += amount
    
    def decrement(self, amount: float = 1.0) -> None:
        self.value -= amount
    
    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "value": self.value}


class MetricsCollector:
    """
    Production metrics collector with component-level tracking.
    
    Features:
    - Latency tracking per component
    - Counter and gauge metrics
    - Cost estimation
    - Thread-safe operations
    - Prometheus export format
    
    Usage:
        metrics = MetricsCollector()
        
        # Track latency
        with metrics.track_latency("retrieval"):
            results = retriever.search(query)
        
        # Increment counters
        metrics.increment("queries_total")
        metrics.increment("tokens_used", amount=150)
        
        # Get report
        print(metrics.get_report())
    """
    
    _instance: ClassVar[Optional["MetricsCollector"]] = None
    _lock: ClassVar[threading.Lock] = threading.Lock()
    
    def __new__(cls, config_path: str = "config/config.yaml") -> "MetricsCollector":
        """Thread-safe singleton."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._initialize(config_path)
                    cls._instance = instance
        return cls._instance
    
    def _initialize(self, config_path: str) -> None:
        """Initialize metrics collector."""
        self._load_config(config_path)
        
        self._latencies: Dict[str, LatencyMetric] = {}
        self._counters: Dict[str, Counter] = {}
        self._gauges: Dict[str, Gauge] = {}
        self._op_lock = threading.RLock()
        
        # Cost tracking config
        self._cost_per_1k_tokens = self.config.get("monitoring", {}).get(
            "cost_per_1k_tokens", 0.01  # Default $0.01 per 1K tokens
        )
        
        # Initialize default metrics
        self._init_default_metrics()
        
        logger.info("MetricsCollector initialized")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            self.config = {}
    
    def _init_default_metrics(self) -> None:
        """Initialize default counters and gauges."""
        default_counters = [
            "queries_total",
            "retrieval_requests",
            "generation_requests",
            "cache_hits",
            "cache_misses",
            "hallucinations_detected",
            "guardrail_violations",
            "tokens_input",
            "tokens_output"
        ]
        
        for name in default_counters:
            self._counters[name] = Counter(name=name)
        
        default_gauges = [
            "active_requests",
            "estimated_cost_usd"
        ]
        
        for name in default_gauges:
            self._gauges[name] = Gauge(name=name)
    
    @contextmanager
    def track_latency(self, component: str) -> Generator[None, None, None]:
        """
        Context manager to track latency of an operation.
        
        Args:
            component: Name of component/operation
            
        Usage:
            with metrics.track_latency("retrieval"):
                results = retriever.search(query)
        """
        start = time.time()
        try:
            yield
        finally:
            latency = time.time() - start
            self.record_latency(component, latency)
    
    def record_latency(self, component: str, latency: float) -> None:
        """Record a latency measurement."""
        with self._op_lock:
            if component not in self._latencies:
                self._latencies[component] = LatencyMetric(name=component)
            self._latencies[component].record(latency)
    
    def increment(self, counter: str, amount: int = 1) -> None:
        """Increment a counter."""
        with self._op_lock:
            if counter not in self._counters:
                self._counters[counter] = Counter(name=counter)
            self._counters[counter].increment(amount)
    
    def set_gauge(self, gauge: str, value: float) -> None:
        """Set a gauge value."""
        with self._op_lock:
            if gauge not in self._gauges:
                self._gauges[gauge] = Gauge(name=gauge)
            self._gauges[gauge].set(value)
    
    def increment_gauge(self, gauge: str, amount: float = 1.0) -> None:
        """Increment a gauge."""
        with self._op_lock:
            if gauge not in self._gauges:
                self._gauges[gauge] = Gauge(name=gauge)
            self._gauges[gauge].increment(amount)
    
    def decrement_gauge(self, gauge: str, amount: float = 1.0) -> None:
        """Decrement a gauge."""
        with self._op_lock:
            if gauge not in self._gauges:
                self._gauges[gauge] = Gauge(name=gauge)
            self._gauges[gauge].decrement(amount)
    
    def record_tokens(self, input_tokens: int, output_tokens: int) -> None:
        """Record token usage and update cost estimate."""
        self.increment("tokens_input", input_tokens)
        self.increment("tokens_output", output_tokens)
        
        # Update cost estimate
        total_tokens = input_tokens + output_tokens
        cost = (total_tokens / 1000) * self._cost_per_1k_tokens
        self.increment_gauge("estimated_cost_usd", cost)
    
    def record_hallucination(self) -> None:
        """Record a detected hallucination."""
        self.increment("hallucinations_detected")
    
    def record_guardrail_violation(self) -> None:
        """Record a guardrail violation."""
        self.increment("guardrail_violations")
    
    def get_latency_stats(self, component: str) -> Optional[Dict[str, Any]]:
        """Get latency statistics for a component."""
        with self._op_lock:
            if component in self._latencies:
                return self._latencies[component].to_dict()
        return None
    
    def get_counter(self, counter: str) -> int:
        """Get counter value."""
        with self._op_lock:
            if counter in self._counters:
                return self._counters[counter].value
        return 0
    
    def get_gauge(self, gauge: str) -> float:
        """Get gauge value."""
        with self._op_lock:
            if gauge in self._gauges:
                return self._gauges[gauge].value
        return 0.0
    
    def get_report(self) -> Dict[str, Any]:
        """Get comprehensive metrics report."""
        with self._op_lock:
            report = {
                "latencies": {},
                "counters": {},
                "gauges": {},
                "computed": {}
            }
            
            # Latencies
            for name, metric in self._latencies.items():
                report["latencies"][name] = metric.to_dict()
            
            # Counters
            for name, counter in self._counters.items():
                report["counters"][name] = counter.value
            
            # Gauges
            for name, gauge in self._gauges.items():
                report["gauges"][name] = gauge.value
            
            # Computed metrics
            total_queries = self._counters.get("queries_total", Counter("")).value
            hallucinations = self._counters.get("hallucinations_detected", Counter("")).value
            cache_hits = self._counters.get("cache_hits", Counter("")).value
            cache_misses = self._counters.get("cache_misses", Counter("")).value
            
            if total_queries > 0:
                report["computed"]["hallucination_rate"] = hallucinations / total_queries
            
            cache_total = cache_hits + cache_misses
            if cache_total > 0:
                report["computed"]["cache_hit_rate"] = cache_hits / cache_total
            
            return report
    
    def to_prometheus(self) -> str:
        """Export metrics in Prometheus format."""
        with self._op_lock:
            lines = []
            
            # Counters
            for name, counter in self._counters.items():
                lines.append(f"# TYPE {name} counter")
                lines.append(f"{name} {counter.value}")
            
            # Gauges
            for name, gauge in self._gauges.items():
                lines.append(f"# TYPE {name} gauge")
                lines.append(f"{name} {gauge.value}")
            
            # Latency histograms
            for name, metric in self._latencies.items():
                lines.append(f"# TYPE {name}_seconds summary")
                lines.append(f'{name}_seconds_count {metric.count}')
                lines.append(f'{name}_seconds{{quantile="0.5"}} {metric.median}')
                lines.append(f'{name}_seconds{{quantile="0.95"}} {metric.p95}')
                lines.append(f'{name}_seconds{{quantile="0.99"}} {metric.p99}')
            
            return "\n".join(lines)
    
    def reset(self) -> None:
        """Reset all metrics."""
        with self._op_lock:
            self._latencies.clear()
            self._counters.clear()
            self._gauges.clear()
            self._init_default_metrics()


# Global instance accessor
def get_metrics() -> MetricsCollector:
    """Get global metrics collector."""
    return MetricsCollector()


# Decorator for automatic latency tracking
def track_latency(component: str):
    """Decorator to track function latency."""
    def decorator(func: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            with get_metrics().track_latency(component):
                return func(*args, **kwargs)
        return wrapper
    return decorator

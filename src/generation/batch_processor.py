"""
Batch Processor Module - Production-Grade Batch Inference

This module provides high-throughput batch processing:
- Concurrent query processing
- Rate limiting
- Progress tracking
- Error resilience

Design Principles:
- Async-first for high concurrency
- Backpressure handling
- Configurable parallelism
- Comprehensive error handling
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    TypeVar,
    Union,
)

import yaml

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

T = TypeVar("T")


class BatchStatus(Enum):
    """Status of a batch item."""
    PENDING = auto()
    PROCESSING = auto()
    COMPLETED = auto()
    FAILED = auto()


@dataclass
class BatchItem:
    """
    A single item in a batch.
    
    Attributes:
        id: Unique identifier
        input_data: Input data for processing
        result: Processing result
        error: Error message if failed
        status: Current status
        processing_time: Time taken to process
    """
    id: str
    input_data: Any
    result: Optional[Any] = None
    error: Optional[str] = None
    status: BatchStatus = BatchStatus.PENDING
    processing_time: Optional[float] = None
    
    @property
    def is_success(self) -> bool:
        return self.status == BatchStatus.COMPLETED and self.error is None


@dataclass
class BatchResult:
    """
    Result of batch processing.
    
    Attributes:
        items: Processed items
        total_time: Total processing time
        success_count: Number of successful items
        failure_count: Number of failed items
        throughput: Items per second
    """
    items: List[BatchItem] = field(default_factory=list)
    total_time: float = 0.0
    
    @property
    def success_count(self) -> int:
        return sum(1 for item in self.items if item.is_success)
    
    @property
    def failure_count(self) -> int:
        return sum(1 for item in self.items if not item.is_success)
    
    @property
    def throughput(self) -> float:
        if self.total_time == 0:
            return 0.0
        return len(self.items) / self.total_time
    
    @property
    def success_rate(self) -> float:
        if not self.items:
            return 0.0
        return self.success_count / len(self.items)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_items": len(self.items),
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "success_rate": self.success_rate,
            "total_time": self.total_time,
            "throughput": self.throughput
        }


class RateLimiter:
    """
    Token bucket rate limiter.
    
    Controls the rate of operations to prevent overwhelming APIs.
    """
    
    def __init__(
        self,
        rate: float = 10.0,  # Operations per second
        burst: int = 20  # Maximum burst size
    ):
        """
        Initialize rate limiter.
        
        Args:
            rate: Target rate (ops/sec)
            burst: Maximum burst size
        """
        self.rate = rate
        self.burst = burst
        self.tokens = float(burst)
        self.last_update = time.time()
        self._lock = asyncio.Lock()
    
    async def acquire(self) -> None:
        """Acquire permission to proceed (async)."""
        async with self._lock:
            now = time.time()
            elapsed = now - self.last_update
            self.last_update = now
            
            # Add tokens based on elapsed time
            self.tokens = min(self.burst, self.tokens + elapsed * self.rate)
            
            if self.tokens < 1:
                # Wait for token
                wait_time = (1 - self.tokens) / self.rate
                await asyncio.sleep(wait_time)
                self.tokens = 0
            else:
                self.tokens -= 1
    
    def acquire_sync(self) -> None:
        """Acquire permission to proceed (sync)."""
        now = time.time()
        elapsed = now - self.last_update
        self.last_update = now
        
        self.tokens = min(self.burst, self.tokens + elapsed * self.rate)
        
        if self.tokens < 1:
            wait_time = (1 - self.tokens) / self.rate
            time.sleep(wait_time)
            self.tokens = 0
        else:
            self.tokens -= 1


class BatchProcessor:
    """
    Production batch processor for high-throughput inference.
    
    Features:
    - Async concurrent processing
    - Rate limiting
    - Progress tracking
    - Error resilience
    - Configurable parallelism
    
    Usage:
        processor = BatchProcessor(
            process_fn=rag_pipeline.run,
            max_concurrency=10
        )
        
        queries = ["query1", "query2", ...]
        result = await processor.process_async(queries)
        print(f"Throughput: {result.throughput:.2f} req/sec")
    """
    
    def __init__(
        self,
        process_fn: Callable[[Any], Any],
        config_path: str = "config/config.yaml",
        max_concurrency: int = 10,
        rate_limit: Optional[float] = None,
        retry_count: int = 2,
        timeout: Optional[float] = 30.0
    ):
        """
        Initialize batch processor.
        
        Args:
            process_fn: Function to process each item
            config_path: Path to configuration
            max_concurrency: Maximum concurrent operations
            rate_limit: Rate limit (ops/sec), None for unlimited
            retry_count: Number of retries on failure
            timeout: Per-item timeout in seconds
        """
        self._load_config(config_path)
        
        self.process_fn = process_fn
        self.max_concurrency = max_concurrency
        self.retry_count = retry_count
        self.timeout = timeout
        
        # Rate limiter
        self.rate_limiter = RateLimiter(rate=rate_limit) if rate_limit else None
        
        # Thread pool for sync operations
        self._executor = ThreadPoolExecutor(max_workers=max_concurrency)
        
        logger.info(f"BatchProcessor initialized (concurrency={max_concurrency})")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            self.config = {}
    
    async def process_async(
        self,
        items: List[Any],
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> BatchResult:
        """
        Process items asynchronously with concurrency control.
        
        Args:
            items: List of items to process
            progress_callback: Optional callback(completed, total)
            
        Returns:
            BatchResult with all processed items
        """
        start_time = time.time()
        
        # Create batch items
        batch_items = [
            BatchItem(id=str(i), input_data=item)
            for i, item in enumerate(items)
        ]
        
        # Semaphore for concurrency control
        semaphore = asyncio.Semaphore(self.max_concurrency)
        completed = 0
        
        async def process_with_semaphore(batch_item: BatchItem) -> None:
            nonlocal completed
            
            async with semaphore:
                # Rate limiting
                if self.rate_limiter:
                    await self.rate_limiter.acquire()
                
                # Process with retry
                batch_item.status = BatchStatus.PROCESSING
                item_start = time.time()
                
                for attempt in range(self.retry_count + 1):
                    try:
                        # Run in executor for blocking operations
                        loop = asyncio.get_event_loop()
                        
                        if self.timeout:
                            result = await asyncio.wait_for(
                                loop.run_in_executor(
                                    self._executor,
                                    self.process_fn,
                                    batch_item.input_data
                                ),
                                timeout=self.timeout
                            )
                        else:
                            result = await loop.run_in_executor(
                                self._executor,
                                self.process_fn,
                                batch_item.input_data
                            )
                        
                        batch_item.result = result
                        batch_item.status = BatchStatus.COMPLETED
                        break
                        
                    except asyncio.TimeoutError:
                        batch_item.error = f"Timeout after {self.timeout}s"
                        batch_item.status = BatchStatus.FAILED
                        
                    except Exception as e:
                        if attempt < self.retry_count:
                            await asyncio.sleep(0.5 * (attempt + 1))  # Backoff
                        else:
                            batch_item.error = str(e)
                            batch_item.status = BatchStatus.FAILED
                
                batch_item.processing_time = time.time() - item_start
                
                completed += 1
                if progress_callback:
                    progress_callback(completed, len(items))
        
        # Process all items
        await asyncio.gather(
            *[process_with_semaphore(item) for item in batch_items],
            return_exceptions=True
        )
        
        return BatchResult(
            items=batch_items,
            total_time=time.time() - start_time
        )
    
    def process_sync(
        self,
        items: List[Any],
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> BatchResult:
        """
        Process items synchronously with thread pool.
        
        Args:
            items: List of items to process
            progress_callback: Optional callback(completed, total)
            
        Returns:
            BatchResult with all processed items
        """
        start_time = time.time()
        
        # Create batch items
        batch_items = [
            BatchItem(id=str(i), input_data=item)
            for i, item in enumerate(items)
        ]
        
        completed = 0
        
        def process_item(batch_item: BatchItem) -> BatchItem:
            nonlocal completed
            
            # Rate limiting
            if self.rate_limiter:
                self.rate_limiter.acquire_sync()
            
            batch_item.status = BatchStatus.PROCESSING
            item_start = time.time()
            
            for attempt in range(self.retry_count + 1):
                try:
                    result = self.process_fn(batch_item.input_data)
                    batch_item.result = result
                    batch_item.status = BatchStatus.COMPLETED
                    break
                    
                except Exception as e:
                    if attempt < self.retry_count:
                        time.sleep(0.5 * (attempt + 1))
                    else:
                        batch_item.error = str(e)
                        batch_item.status = BatchStatus.FAILED
            
            batch_item.processing_time = time.time() - item_start
            
            completed += 1
            if progress_callback:
                progress_callback(completed, len(items))
            
            return batch_item
        
        # Process with thread pool
        futures = [
            self._executor.submit(process_item, item)
            for item in batch_items
        ]
        
        # Wait for completion
        for future in futures:
            future.result()
        
        return BatchResult(
            items=batch_items,
            total_time=time.time() - start_time
        )
    
    def process(
        self,
        items: List[Any],
        async_mode: bool = True,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> BatchResult:
        """
        Process items (auto-selects sync/async).
        
        Args:
            items: List of items to process
            async_mode: Use async processing
            progress_callback: Optional callback
            
        Returns:
            BatchResult
        """
        if async_mode:
            return asyncio.run(self.process_async(items, progress_callback))
        else:
            return self.process_sync(items, progress_callback)


class RAGBatchProcessor:
    """
    Specialized batch processor for RAG queries.
    
    Wraps BatchProcessor with RAG-specific features.
    """
    
    def __init__(
        self,
        config_path: str = "config/config.yaml",
        max_concurrency: int = 10,
        rate_limit: Optional[float] = 50.0  # Default 50 req/sec
    ):
        """Initialize RAG batch processor."""
        self.config_path = config_path
        self.max_concurrency = max_concurrency
        self.rate_limit = rate_limit
        
        # Lazy init for RAG pipeline
        self._pipeline = None
    
    @property
    def pipeline(self):
        """Lazy load RAG pipeline."""
        if self._pipeline is None:
            from src.pipeline.rag_pipeline import RAGPipeline
            self._pipeline = RAGPipeline(self.config_path)
        return self._pipeline
    
    async def process_queries(
        self,
        queries: List[str],
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> BatchResult:
        """
        Process multiple RAG queries.
        
        Args:
            queries: List of queries
            progress_callback: Optional progress callback
            
        Returns:
            BatchResult with answers
        """
        processor = BatchProcessor(
            process_fn=self.pipeline.run,
            config_path=self.config_path,
            max_concurrency=self.max_concurrency,
            rate_limit=self.rate_limit
        )
        
        return await processor.process_async(queries, progress_callback)
    
    def process_queries_sync(
        self,
        queries: List[str],
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> BatchResult:
        """Sync version of process_queries."""
        processor = BatchProcessor(
            process_fn=self.pipeline.run,
            config_path=self.config_path,
            max_concurrency=self.max_concurrency,
            rate_limit=self.rate_limit
        )
        
        return processor.process_sync(queries, progress_callback)


# Convenience function
def process_batch(
    items: List[Any],
    process_fn: Callable[[Any], Any],
    max_concurrency: int = 10
) -> BatchResult:
    """Process a batch of items with a function."""
    processor = BatchProcessor(
        process_fn=process_fn,
        max_concurrency=max_concurrency
    )
    return processor.process(items, async_mode=False)

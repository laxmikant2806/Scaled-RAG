"""
Enhanced RAG Pipeline - Production-Grade with All Integrations

This module provides the main RAG pipeline integrating:
- Advanced retrieval (hybrid, multi-hop)
- Hallucination detection and correction
- Guardrails
- Caching
- Metrics
- Streaming
"""

from __future__ import annotations

import time
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

import yaml
from langchain_core.documents import Document

from src.generation.streaming import StreamingGenerator, StreamChunk
from src.guardrails.guards import Guardrails, ValidationResult
from src.hallucination.correction import CorrectionHandler
from src.retrieval.pipeline import RetrievalPipeline
from src.utils.logger import setup_logger
from src.utils.metrics_collector import get_metrics
from src.utils.redis_cache import get_cache_manager

logger = setup_logger(__name__)


class RAGPipeline:
    """
    Production RAG pipeline with full feature set.
    
    Features:
    - Hybrid search (dense + BM25 + RRF)
    - Multi-hop retrieval for complex queries
    - Hallucination detection and CRAG correction
    - Input/output guardrails
    - Response caching
    - Token streaming
    - Comprehensive metrics
    
    Usage:
        pipeline = RAGPipeline()
        
        # Standard query
        result = pipeline.run("What is deep learning?")
        print(result["answer"])
        
        # Streaming query
        for chunk in pipeline.stream("What is deep learning?"):
            print(chunk, end="", flush=True)
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize RAG pipeline."""
        self._load_config(config_path)
        self.config_path = config_path
        
        # Initialize components
        self.retrieval_pipeline = RetrievalPipeline(config_path)
        self.correction_handler = CorrectionHandler(config_path)
        self.guards = Guardrails(config_path)
        self.streaming_generator = StreamingGenerator(config_path)
        
        # Caching
        self.cache = get_cache_manager(config_path)
        self.enable_cache = self.config.get("retrieval", {}).get("cache_enabled", True)
        
        logger.info("RAGPipeline initialized with all components")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            self.config = {}
    
    def run(
        self,
        query: str,
        use_cache: bool = True,
        skip_guardrails: bool = False
    ) -> Dict[str, Any]:
        """
        Execute full RAG pipeline.
        
        Flow:
        Guard -> Retrieve -> Rerank -> Generate + Correct -> Guard -> Output
        
        Args:
            query: User query
            use_cache: Whether to use caching
            skip_guardrails: Skip guardrail checks (for testing)
            
        Returns:
            Dict with answer, citations, latency, and metadata
        """
        metrics = get_metrics()
        metrics.increment("queries_total")
        metrics.increment_gauge("active_requests")
        
        start_time = time.time()
        logger.info(f"Pipeline started for query: {query[:50]}...")
        
        try:
            # 1. Input Guardrails
            if not skip_guardrails:
                with metrics.track_latency("input_guardrails"):
                    input_validation = self.guards.validate_input(query)
                    
                    if input_validation.should_block:
                        metrics.increment("guardrail_violations")
                        return self._blocked_response(
                            "I cannot answer this question due to safety guidelines.",
                            input_validation,
                            start_time
                        )
            
            # 2. Check Cache
            if self.enable_cache and use_cache:
                cache_key = f"rag:{hash(query)}"
                cached = self.cache.get(cache_key)
                if cached is not None:
                    metrics.increment("cache_hits")
                    cached["latency"] = time.time() - start_time
                    cached["cached"] = True
                    return cached
                metrics.increment("cache_misses")
            
            # 3. Retrieval (includes query processing, hybrid search, reranking)
            with metrics.track_latency("retrieval"):
                retrieved_docs = self.retrieval_pipeline.retrieve(query, use_cache=False)
            
            if not retrieved_docs:
                return self._no_results_response(start_time)
            
            # 4. Generation with Self-Correction (CRAG)
            with metrics.track_latency("generation"):
                answer = self.correction_handler.generate_with_correction(query, retrieved_docs)
            
            # Track if hallucination was detected/corrected
            if "could not find" in answer.lower() or "trouble generating" in answer.lower():
                metrics.record_hallucination()
            
            # 5. Output Guardrails
            if not skip_guardrails:
                with metrics.track_latency("output_guardrails"):
                    output_validation = self.guards.validate_output(answer)
                    
                    if output_validation.should_block:
                        metrics.increment("guardrail_violations")
                        return self._blocked_response(
                            "The generated answer was withheld due to safety policies.",
                            output_validation,
                            start_time
                        )
                    
                    # Use sanitized output if PII was redacted
                    if output_validation.sanitized_content != answer:
                        answer = output_validation.sanitized_content
            
            latency = time.time() - start_time
            logger.info(f"Pipeline finished in {latency:.2f}s")
            
            result = {
                "answer": answer,
                "citations": [doc.metadata for doc in retrieved_docs],
                "latency": latency,
                "document_count": len(retrieved_docs),
                "cached": False
            }
            
            # Cache result
            if self.enable_cache and use_cache:
                self.cache.set(cache_key, result, ttl=3600)
            
            return result
            
        finally:
            metrics.decrement_gauge("active_requests")
    
    def stream(
        self,
        query: str,
        skip_guardrails: bool = False
    ) -> Iterator[str]:
        """
        Stream RAG response token by token.
        
        Args:
            query: User query
            skip_guardrails: Skip guardrail checks
            
        Yields:
            Response tokens
        """
        metrics = get_metrics()
        metrics.increment("queries_total")
        
        # 1. Input Guardrails
        if not skip_guardrails:
            input_validation = self.guards.validate_input(query)
            if input_validation.should_block:
                metrics.increment("guardrail_violations")
                yield "I cannot answer this question due to safety guidelines."
                return
        
        # 2. Retrieval
        with metrics.track_latency("retrieval"):
            retrieved_docs = self.retrieval_pipeline.retrieve(query)
        
        if not retrieved_docs:
            yield "I could not find any relevant information to answer your question."
            return
        
        # 3. Stream generation
        with metrics.track_latency("streaming"):
            for chunk in self.streaming_generator.stream(query, retrieved_docs):
                if chunk.chunk_type == "token":
                    yield chunk.content
                elif chunk.chunk_type == "error":
                    yield f"\n\n[Error: {chunk.content}]"
    
    async def stream_async(
        self,
        query: str,
        skip_guardrails: bool = False
    ) -> AsyncIterator[str]:
        """
        Async stream RAG response.
        
        Args:
            query: User query
            skip_guardrails: Skip guardrail checks
            
        Yields:
            Response tokens
        """
        metrics = get_metrics()
        metrics.increment("queries_total")
        
        # 1. Input Guardrails
        if not skip_guardrails:
            input_validation = self.guards.validate_input(query)
            if input_validation.should_block:
                yield "I cannot answer this question due to safety guidelines."
                return
        
        # 2. Retrieval
        retrieved_docs = self.retrieval_pipeline.retrieve(query)
        
        if not retrieved_docs:
            yield "I could not find any relevant information to answer your question."
            return
        
        # 3. Async stream generation
        async for chunk in self.streaming_generator.stream_async(query, retrieved_docs):
            if chunk.chunk_type == "token":
                yield chunk.content
    
    def _blocked_response(
        self,
        message: str,
        validation: ValidationResult,
        start_time: float
    ) -> Dict[str, Any]:
        """Create blocked response."""
        return {
            "answer": message,
            "citations": [],
            "latency": time.time() - start_time,
            "blocked": True,
            "violations": [v.message for v in validation.violations]
        }
    
    def _no_results_response(self, start_time: float) -> Dict[str, Any]:
        """Create no results response."""
        return {
            "answer": "I could not find any relevant information to answer your question.",
            "citations": [],
            "latency": time.time() - start_time,
            "document_count": 0
        }
    
    def get_metrics_report(self) -> Dict[str, Any]:
        """Get current metrics report."""
        return get_metrics().get_report()


# Convenience function
def create_rag_pipeline(config_path: str = "config/config.yaml") -> RAGPipeline:
    """Create a RAG pipeline instance."""
    return RAGPipeline(config_path)

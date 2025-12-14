"""
Enhanced Retrieval Pipeline - Production-Grade with All Integrations

This module integrates all retrieval components:
- Query processing with classification and entity extraction
- Hybrid search (dense + sparse + RRF)
- Multi-hop retrieval for complex queries
- Caching layer
- Metrics collection
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import yaml
from langchain_core.documents import Document

from src.indexing.embedder import Embedder
from src.retrieval.hybrid_search import HybridSearcher
from src.retrieval.multi_hop import MultiHopRetriever
from src.retrieval.query_processor import ProcessedQuery, QueryProcessor
from src.retrieval.reranker import Reranker
from src.retrieval.search import Searcher, SearchMode
from src.utils.logger import setup_logger
from src.utils.metrics_collector import get_metrics
from src.utils.redis_cache import get_cache_manager

logger = setup_logger(__name__)


class RetrievalPipeline:
    """
    Production retrieval pipeline with full feature set.
    
    Features:
    - Query processing with classification and entity extraction
    - Hybrid search (dense + BM25 + RRF fusion)
    - Multi-hop retrieval for complex queries
    - Caching for repeated queries
    - Comprehensive metrics
    
    Usage:
        pipeline = RetrievalPipeline()
        docs = pipeline.retrieve("What is the difference between BERT and GPT?")
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize retrieval pipeline."""
        self._load_config(config_path)
        self.config_path = config_path
        
        # Initialize components
        self.query_processor = QueryProcessor(config_path)
        self.embedder = Embedder(config_path)
        self.searcher = Searcher(config_path)
        self.reranker = Reranker(config_path)
        
        # Optional components
        self._multi_hop_retriever: Optional[MultiHopRetriever] = None
        
        # Caching
        self.cache = get_cache_manager(config_path)
        
        # Configuration
        retrieval_config = self.config.get("retrieval", {})
        self.top_k = retrieval_config.get("top_k", 10)
        self.enable_hybrid = retrieval_config.get("hybrid_enabled", True)
        self.enable_multi_hop = retrieval_config.get("multi_hop_enabled", True)
        self.enable_cache = retrieval_config.get("cache_enabled", True)
        
        logger.info(f"RetrievalPipeline initialized (hybrid={self.enable_hybrid}, multi_hop={self.enable_multi_hop})")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            self.config = {}
    
    @property
    def multi_hop_retriever(self) -> MultiHopRetriever:
        """Lazy initialization of multi-hop retriever."""
        if self._multi_hop_retriever is None:
            self._multi_hop_retriever = MultiHopRetriever(
                config_path=self.config_path,
                search_fn=self._single_hop_search,
                embed_fn=self.embedder.embed_query,
                max_hops=3,
                docs_per_hop=5
            )
        return self._multi_hop_retriever
    
    def retrieve(self, query: str, use_cache: bool = True) -> List[Document]:
        """
        End-to-end retrieval flow.
        
        Query -> Process -> [Cache Check] -> Embed -> Search -> Rerank -> [Cache Store]
        
        Args:
            query: User query
            use_cache: Whether to use caching
            
        Returns:
            List of retrieved and reranked documents
        """
        metrics = get_metrics()
        metrics.increment("retrieval_requests")
        
        with metrics.track_latency("retrieval_total"):
            # 1. Process Query
            with metrics.track_latency("query_processing"):
                processed = self.query_processor.process(query)
            
            logger.info(f"Query type: {processed.query_type.name}, "
                       f"complexity: {processed.complexity_score}")
            
            # 2. Check Cache
            if self.enable_cache and use_cache:
                cache_key = f"retrieval:{processed.query_hash}"
                cached = self.cache.get(cache_key)
                if cached is not None:
                    metrics.increment("cache_hits")
                    logger.info("Cache hit for query")
                    return cached
                metrics.increment("cache_misses")
            
            # 3. Determine retrieval strategy based on query complexity
            if self.enable_multi_hop and processed.requires_multi_hop:
                docs = self._multi_hop_retrieve(processed)
            else:
                docs = self._single_hop_retrieve(processed)
            
            # 4. Rerank
            with metrics.track_latency("reranking"):
                reranked = self.reranker.rerank(processed.normalized_query, docs)
            
            # 5. Cache result
            if self.enable_cache and use_cache:
                self.cache.set(cache_key, reranked, ttl=3600)
            
            logger.info(f"Retrieved {len(reranked)} documents")
            return reranked
    
    def _single_hop_retrieve(self, processed: ProcessedQuery) -> List[Document]:
        """Single-hop retrieval (standard path)."""
        metrics = get_metrics()
        
        # Embed query
        with metrics.track_latency("embedding"):
            query_vector = self.embedder.embed_query(processed.normalized_query)
        
        # Determine search mode
        if self.enable_hybrid:
            with metrics.track_latency("hybrid_search"):
                docs = self.searcher.search_hybrid(
                    query=processed.normalized_query,
                    query_vector=query_vector,
                    limit=processed.suggested_top_k,
                    keywords=list(processed.keywords)
                )
        else:
            with metrics.track_latency("dense_search"):
                docs = self.searcher.search(query_vector, limit=processed.suggested_top_k)
        
        return docs
    
    def _single_hop_search(
        self, 
        query: str, 
        query_vector: Optional[List[float]] = None
    ) -> List[Document]:
        """Search function for multi-hop retriever."""
        if query_vector is None:
            query_vector = self.embedder.embed_query(query)
        
        if self.enable_hybrid:
            return self.searcher.search_hybrid(
                query=query,
                query_vector=query_vector,
                limit=self.top_k
            )
        else:
            return self.searcher.search(query_vector, limit=self.top_k)
    
    def _multi_hop_retrieve(self, processed: ProcessedQuery) -> List[Document]:
        """Multi-hop retrieval for complex queries."""
        metrics = get_metrics()
        
        with metrics.track_latency("multi_hop_retrieval"):
            # Embed initial query
            query_vector = self.embedder.embed_query(processed.normalized_query)
            
            # Perform multi-hop
            result = self.multi_hop_retriever.retrieve(
                query=processed.normalized_query,
                query_vector=query_vector
            )
            
            logger.info(f"Multi-hop: {result.total_hops} hops, "
                       f"{len(result.final_documents)} docs")
            
            return result.final_documents
    
    def index_for_sparse_search(self, documents: List[Document]) -> None:
        """
        Index documents for sparse search.
        
        Should be called after vector indexing to enable hybrid search.
        """
        self.searcher.index_for_sparse(documents)
    
    def clear_cache(self) -> None:
        """Clear retrieval cache."""
        self.cache.clear()
        self.query_processor.clear_cache()


# Convenience function
def create_retrieval_pipeline(config_path: str = "config/config.yaml") -> RetrievalPipeline:
    """Create a retrieval pipeline instance."""
    return RetrievalPipeline(config_path)

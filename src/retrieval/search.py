"""
Enhanced Search Module - Production-Grade Unified Search Interface

This module provides a unified search interface supporting:
- Dense (vector) search
- Sparse (BM25) search
- Hybrid (RRF fusion) search

Integrates with Qdrant for vectors and BM25 for keywords.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Union

import yaml
from langchain_core.documents import Document

from src.indexing.vector_store import VectorStore
from src.retrieval.hybrid_search import HybridSearcher, HybridSearchResult
from src.retrieval.sparse_retriever import SparseRetriever
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class SearchMode(Enum):
    """Search mode selection."""
    DENSE = auto()      # Vector search only
    SPARSE = auto()     # BM25 search only
    HYBRID = auto()     # Combined RRF fusion


@dataclass
class SearchConfig:
    """Configuration for search operations."""
    mode: SearchMode = SearchMode.HYBRID
    top_k: int = 10
    hybrid_alpha: float = 0.5  # 0=dense, 1=sparse
    score_threshold: float = 0.0
    rerank_enabled: bool = True


class Searcher:
    """
    Production searcher with multi-mode support.
    
    Features:
    - Unified interface for dense, sparse, and hybrid search
    - Configurable search modes
    - Score aggregation and normalization
    - Integration with reranker
    
    Usage:
        searcher = Searcher()
        
        # Dense search
        results = searcher.search(query_vector, mode=SearchMode.DENSE)
        
        # Hybrid search
        results = searcher.search_hybrid(query, query_vector, limit=10)
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize searcher.
        
        Args:
            config_path: Path to configuration file
        """
        self._load_config(config_path)
        self.config_path = config_path
        
        # Initialize components
        self.vector_store = VectorStore(config_path)
        self.sparse_retriever = SparseRetriever(config_path)
        self.hybrid_searcher = HybridSearcher(
            config_path, 
            sparse_retriever=self.sparse_retriever
        )
        
        # Default config
        retrieval_config = self.config.get("retrieval", {})
        self.default_config = SearchConfig(
            mode=SearchMode.HYBRID if retrieval_config.get("hybrid_enabled", True) else SearchMode.DENSE,
            top_k=retrieval_config.get("top_k", 10),
            hybrid_alpha=retrieval_config.get("hybrid_alpha", 0.5),
            score_threshold=retrieval_config.get("score_threshold", 0.0)
        )
        
        logger.info(f"Searcher initialized (mode={self.default_config.mode.name})")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            self.config = {}
    
    def search(
        self,
        query_vector: List[float],
        limit: int = 10,
        mode: Optional[SearchMode] = None
    ) -> List[Document]:
        """
        Perform dense (vector) search.
        
        Args:
            query_vector: Query embedding vector
            limit: Number of results
            mode: Search mode (ignored, kept for backwards compatibility)
            
        Returns:
            List of Document objects
        """
        results = self.vector_store.search(query_vector, limit=limit)
        
        documents = []
        for point in results:
            if hasattr(point, 'payload') and point.payload:
                content = point.payload.get("page_content", "")
                metadata = point.payload.copy()
                if "page_content" in metadata:
                    del metadata["page_content"]
                
                metadata["score"] = point.score
                metadata["search_mode"] = "dense"
                
                doc = Document(page_content=content, metadata=metadata)
                documents.append(doc)
            else:
                logger.warning(f"Point {point.id} has no payload.")
        
        logger.info(f"Dense search retrieved {len(documents)} documents.")
        return documents
    
    def search_sparse(
        self,
        query: str,
        limit: int = 10,
        keywords: Optional[List[str]] = None
    ) -> List[Document]:
        """
        Perform sparse (BM25) search.
        
        Args:
            query: Text query
            limit: Number of results
            keywords: Optional keywords for boosting
            
        Returns:
            List of Document objects
        """
        if keywords:
            results = self.sparse_retriever.retrieve_with_keywords(
                query, keywords, top_k=limit
            )
        else:
            results = self.sparse_retriever.retrieve(query, top_k=limit)
        
        documents = []
        for result in results:
            doc = Document(
                page_content=result.content,
                metadata={
                    **result.metadata,
                    "score": result.score,
                    "rank": result.rank,
                    "search_mode": "sparse"
                }
            )
            documents.append(doc)
        
        logger.info(f"Sparse search retrieved {len(documents)} documents.")
        return documents
    
    def search_hybrid(
        self,
        query: str,
        query_vector: List[float],
        limit: int = 10,
        alpha: Optional[float] = None,
        keywords: Optional[List[str]] = None
    ) -> List[Document]:
        """
        Perform hybrid search combining dense and sparse.
        
        Args:
            query: Text query (for sparse search)
            query_vector: Query embedding (for dense search)
            limit: Number of results
            alpha: Fusion weight (0=dense, 1=sparse)
            keywords: Optional keywords for sparse boosting
            
        Returns:
            List of Document objects
        """
        # Get dense results first
        dense_results = self.search(query_vector, limit=limit * 2)
        
        # Perform hybrid fusion
        hybrid_results = self.hybrid_searcher.search(
            query=query,
            dense_results=dense_results,
            top_k=limit,
            alpha=alpha
        )
        
        # Convert to documents with enriched metadata
        documents = []
        for result in hybrid_results:
            doc = result.document
            doc.metadata.update({
                "combined_score": result.combined_score,
                "rrf_score": result.rrf_score,
                "dense_score": result.dense_score,
                "sparse_score": result.sparse_score,
                "dense_rank": result.dense_rank,
                "sparse_rank": result.sparse_rank,
                "search_mode": "hybrid"
            })
            documents.append(doc)
        
        logger.info(f"Hybrid search retrieved {len(documents)} documents.")
        return documents
    
    def search_auto(
        self,
        query: str,
        query_vector: List[float],
        limit: int = 10,
        config: Optional[SearchConfig] = None
    ) -> List[Document]:
        """
        Automatic search based on configuration.
        
        Args:
            query: Text query
            query_vector: Query embedding
            limit: Number of results
            config: Optional search configuration
            
        Returns:
            List of Document objects
        """
        cfg = config or self.default_config
        
        if cfg.mode == SearchMode.DENSE:
            return self.search(query_vector, limit=limit)
        elif cfg.mode == SearchMode.SPARSE:
            return self.search_sparse(query, limit=limit)
        else:  # HYBRID
            return self.search_hybrid(
                query, query_vector, 
                limit=limit, 
                alpha=cfg.hybrid_alpha
            )
    
    def index_for_sparse(self, documents: List[Document]) -> None:
        """
        Index documents for sparse search.
        
        Should be called after indexing vectors to enable hybrid search.
        
        Args:
            documents: Documents to index
        """
        self.sparse_retriever.index_documents(documents)
        logger.info(f"Indexed {len(documents)} documents for sparse search")


# Backwards compatibility
def create_searcher(config_path: str = "config/config.yaml") -> Searcher:
    """Create a searcher instance."""
    return Searcher(config_path)

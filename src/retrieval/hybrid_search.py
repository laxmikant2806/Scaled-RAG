"""
Hybrid Search Module - Production-Grade Dense + Sparse Fusion

This module implements Reciprocal Rank Fusion (RRF) for combining
dense (vector) and sparse (BM25) retrieval results.

Design Principles:
- Configurable fusion weights
- Score normalization
- Deduplication with smart merging
- Async support for parallel retrieval
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Set,
    Tuple,
    Union,
)

import numpy as np
import yaml
from langchain_core.documents import Document

from src.retrieval.sparse_retriever import SparseRetriever, SparseSearchResult
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class HybridSearchResult:
    """
    Result from hybrid search.
    
    Attributes:
        document: The retrieved document
        combined_score: Final fused score
        dense_score: Score from dense retrieval (if available)
        sparse_score: Score from sparse retrieval (if available)
        dense_rank: Rank in dense results
        sparse_rank: Rank in sparse results
        rrf_score: RRF contribution
    """
    document: Document
    combined_score: float
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    rrf_score: float = 0.0


class RRFFusion:
    """
    Reciprocal Rank Fusion implementation.
    
    RRF is a simple, effective, and parameter-free fusion method that
    combines rankings from multiple sources. The formula is:
    
    RRF(d) = Σ 1 / (k + r(d))
    
    where k is a constant (typically 60) and r(d) is the rank of document d.
    
    Reference: Cormack et al., "Reciprocal Rank Fusion outperforms 
    Condorcet and individual Rank Learning Methods" (2009)
    """
    
    def __init__(self, k: int = 60):
        """
        Initialize RRF fusion.
        
        Args:
            k: RRF constant (higher = less emphasis on top ranks)
        """
        self.k = k
    
    def compute_rrf_score(self, rank: int) -> float:
        """
        Compute RRF score for a single rank.
        
        Args:
            rank: 1-indexed rank
            
        Returns:
            RRF score contribution
        """
        if rank <= 0:
            return 0.0
        return 1.0 / (self.k + rank)
    
    def fuse(
        self,
        rankings: List[List[Tuple[str, float]]],  # [(doc_id, score), ...]
        weights: Optional[List[float]] = None
    ) -> List[Tuple[str, float]]:
        """
        Fuse multiple rankings using RRF.
        
        Args:
            rankings: List of rankings, each is [(doc_id, score), ...]
            weights: Optional weights for each ranking
            
        Returns:
            Fused ranking as [(doc_id, rrf_score), ...]
        """
        if not rankings:
            return []
        
        # Default equal weights
        if weights is None:
            weights = [1.0] * len(rankings)
        
        # Normalize weights
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]
        
        # Compute RRF scores
        doc_scores: Dict[str, float] = {}
        
        for ranking, weight in zip(rankings, weights):
            for rank, (doc_id, _) in enumerate(ranking, 1):
                rrf = self.compute_rrf_score(rank) * weight
                doc_scores[doc_id] = doc_scores.get(doc_id, 0.0) + rrf
        
        # Sort by fused score
        fused = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        return fused


class ScoreNormalizer:
    """
    Score normalization utilities.
    
    Normalizes scores from different retrievers to comparable ranges.
    """
    
    @staticmethod
    def min_max_normalize(scores: List[float]) -> List[float]:
        """Min-max normalization to [0, 1]."""
        if not scores:
            return []
        
        min_s = min(scores)
        max_s = max(scores)
        
        if max_s == min_s:
            return [1.0] * len(scores)
        
        return [(s - min_s) / (max_s - min_s) for s in scores]
    
    @staticmethod
    def z_score_normalize(scores: List[float]) -> List[float]:
        """Z-score normalization."""
        if not scores:
            return []
        
        mean = np.mean(scores)
        std = np.std(scores)
        
        if std == 0:
            return [0.0] * len(scores)
        
        return [(s - mean) / std for s in scores]
    
    @staticmethod
    def sigmoid_normalize(scores: List[float], temperature: float = 1.0) -> List[float]:
        """Sigmoid normalization."""
        if not scores:
            return []
        
        return [1.0 / (1.0 + np.exp(-s / temperature)) for s in scores]


class HybridSearcher:
    """
    Production hybrid searcher combining dense and sparse retrieval.
    
    Features:
    - RRF fusion with configurable weights
    - Score normalization
    - Parallel retrieval (async support)
    - Deduplication and result merging
    
    Usage:
        searcher = HybridSearcher()
        results = searcher.search(query, query_vector, top_k=10)
    """
    
    def __init__(
        self,
        config_path: str = "config/config.yaml",
        sparse_retriever: Optional[SparseRetriever] = None
    ):
        """
        Initialize hybrid searcher.
        
        Args:
            config_path: Path to configuration
            sparse_retriever: Optional pre-initialized sparse retriever
        """
        self._load_config(config_path)
        
        # Initialize components
        self.sparse_retriever = sparse_retriever or SparseRetriever(config_path)
        
        # RRF fusion
        rrf_k = self.config.get("retrieval", {}).get("rrf_k", 60)
        self.rrf = RRFFusion(k=rrf_k)
        
        # Weights from config
        retrieval_config = self.config.get("retrieval", {})
        self.hybrid_alpha = retrieval_config.get("hybrid_alpha", 0.5)
        # alpha = 0.5 means equal weight
        # alpha closer to 1.0 = more weight on sparse (BM25)
        # alpha closer to 0.0 = more weight on dense
        
        self.normalizer = ScoreNormalizer()
        
        # Thread pool for parallel retrieval
        self._executor = ThreadPoolExecutor(max_workers=2)
        
        logger.info(f"HybridSearcher initialized (alpha={self.hybrid_alpha})")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            self.config = {}
    
    def search(
        self,
        query: str,
        dense_results: List[Document],
        top_k: int = 10,
        alpha: Optional[float] = None,
        normalize_scores: bool = True
    ) -> List[HybridSearchResult]:
        """
        Perform hybrid search combining dense and sparse results.
        
        Args:
            query: Search query (for sparse retrieval)
            dense_results: Pre-computed dense search results
            top_k: Number of results to return
            alpha: Override for fusion weight (0=dense only, 1=sparse only)
            normalize_scores: Whether to normalize scores before fusion
            
        Returns:
            List of HybridSearchResult sorted by combined score
        """
        alpha = alpha if alpha is not None else self.hybrid_alpha
        
        # Get sparse results
        # Fetch more than top_k to allow for RRF re-ranking
        sparse_k = min(top_k * 3, 50)
        sparse_results = self.sparse_retriever.retrieve(query, top_k=sparse_k)
        
        logger.info(f"Dense: {len(dense_results)}, Sparse: {len(sparse_results)}")
        
        # Build ID -> result maps
        dense_map: Dict[str, Tuple[Document, float, int]] = {}
        for rank, doc in enumerate(dense_results, 1):
            doc_id = self._get_doc_id(doc)
            score = doc.metadata.get("score", 0.0)
            dense_map[doc_id] = (doc, score, rank)
        
        sparse_map: Dict[str, Tuple[SparseSearchResult, int]] = {}
        for result in sparse_results:
            sparse_map[result.doc_id] = (result, result.rank)
        
        # Extract scores for normalization
        dense_scores = [t[1] for t in dense_map.values()]
        sparse_scores = [r.score for r in sparse_results]
        
        # Normalize if requested
        if normalize_scores and dense_scores and sparse_scores:
            norm_dense = self.normalizer.min_max_normalize(dense_scores)
            norm_sparse = self.normalizer.min_max_normalize(sparse_scores)
            
            # Update maps with normalized scores
            for i, doc_id in enumerate(dense_map.keys()):
                doc, _, rank = dense_map[doc_id]
                dense_map[doc_id] = (doc, norm_dense[i], rank)
            
            for i, result in enumerate(sparse_results):
                sparse_map[result.doc_id] = (
                    SparseSearchResult(
                        doc_id=result.doc_id,
                        score=norm_sparse[i],
                        content=result.content,
                        metadata=result.metadata,
                        rank=result.rank
                    ),
                    result.rank
                )
        
        # Prepare rankings for RRF
        dense_ranking = [
            (doc_id, data[1]) 
            for doc_id, data in dense_map.items()
        ]
        # Sort by score descending
        dense_ranking.sort(key=lambda x: x[1], reverse=True)
        
        sparse_ranking = [
            (r.doc_id, r.score) 
            for r in sparse_results
        ]
        
        # RRF fusion with weights based on alpha
        # alpha = 0 -> dense only, alpha = 1 -> sparse only
        dense_weight = 1.0 - alpha
        sparse_weight = alpha
        
        fused = self.rrf.fuse(
            [dense_ranking, sparse_ranking],
            weights=[dense_weight, sparse_weight]
        )
        
        # Build final results
        results: List[HybridSearchResult] = []
        all_docs = set(dense_map.keys()) | set(sparse_map.keys())
        
        for doc_id, rrf_score in fused[:top_k]:
            # Get document from either source
            doc = None
            dense_score = None
            sparse_score = None
            dense_rank = None
            sparse_rank = None
            
            if doc_id in dense_map:
                doc, dense_score, dense_rank = dense_map[doc_id]
            
            if doc_id in sparse_map:
                sparse_result, sparse_rank = sparse_map[doc_id]
                sparse_score = sparse_result.score
                
                if doc is None:
                    # Create Document from sparse result
                    doc = Document(
                        page_content=sparse_result.content,
                        metadata=sparse_result.metadata
                    )
            
            if doc is None:
                continue
            
            # Compute combined score
            # Weighted average of normalized scores
            combined = 0.0
            if dense_score is not None:
                combined += dense_score * dense_weight
            if sparse_score is not None:
                combined += sparse_score * sparse_weight
            
            results.append(HybridSearchResult(
                document=doc,
                combined_score=combined,
                dense_score=dense_score,
                sparse_score=sparse_score,
                dense_rank=dense_rank,
                sparse_rank=sparse_rank,
                rrf_score=rrf_score
            ))
        
        # Sort by combined score
        results.sort(key=lambda x: x.rrf_score, reverse=True)
        
        logger.info(f"Hybrid search returned {len(results)} results")
        return results
    
    def _get_doc_id(self, doc: Document) -> str:
        """
        Get unique ID for document.
        
        Uses metadata ID if available, otherwise hashes content.
        """
        if "id" in doc.metadata:
            return str(doc.metadata["id"])
        
        # Hash content as fallback
        import hashlib
        content_hash = hashlib.md5(doc.page_content.encode()).hexdigest()[:12]
        return f"doc_{content_hash}"
    
    def search_parallel(
        self,
        query: str,
        query_vector: List[float],
        dense_searcher: Callable[[List[float], int], List[Document]],
        top_k: int = 10,
        alpha: Optional[float] = None
    ) -> List[HybridSearchResult]:
        """
        Perform hybrid search with parallel dense and sparse retrieval.
        
        Args:
            query: Search query
            query_vector: Query embedding
            dense_searcher: Function to perform dense search
            top_k: Number of results
            alpha: Fusion weight
            
        Returns:
            List of HybridSearchResult
        """
        # Parallel execution
        dense_future = self._executor.submit(dense_searcher, query_vector, top_k * 2)
        sparse_future = self._executor.submit(
            self.sparse_retriever.retrieve, query, top_k * 2
        )
        
        # Wait for both
        dense_results = dense_future.result()
        sparse_results = sparse_future.result()
        
        # Convert sparse to documents for unified processing
        # Then use regular search method
        return self.search(
            query=query,
            dense_results=dense_results,
            top_k=top_k,
            alpha=alpha
        )
    
    async def search_async(
        self,
        query: str,
        dense_results: List[Document],
        top_k: int = 10
    ) -> List[HybridSearchResult]:
        """
        Async version of hybrid search.
        
        Args:
            query: Search query
            dense_results: Pre-computed dense results
            top_k: Number of results
            
        Returns:
            List of HybridSearchResult
        """
        loop = asyncio.get_event_loop()
        
        # Run sparse retrieval in thread pool
        sparse_results = await loop.run_in_executor(
            self._executor,
            lambda: self.sparse_retriever.retrieve(query, top_k * 2)
        )
        
        # Perform fusion
        return self.search(query, dense_results, top_k)


# Convenience function
def create_hybrid_searcher(config_path: str = "config/config.yaml") -> HybridSearcher:
    """Create a hybrid searcher instance."""
    return HybridSearcher(config_path=config_path)

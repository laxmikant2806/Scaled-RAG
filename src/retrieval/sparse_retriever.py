"""
Sparse Retriever Module - Production-Grade BM25 Search

This module provides BM25 sparse retrieval for hybrid search.
Implements efficient indexing, persistence, and scored retrieval.

Design Principles:
- Persistent index storage for fast startup
- Thread-safe operations
- Configurable tokenization
- Lazy loading with caching
"""

from __future__ import annotations

import json
import os
import pickle
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Optional,
    Protocol,
    Tuple,
    Union,
)

import numpy as np
import yaml
from rank_bm25 import BM25Okapi, BM25Plus

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class SparseSearchResult:
    """
    Result from sparse (BM25) search.
    
    Attributes:
        doc_id: Document identifier
        score: BM25 score
        content: Document content
        metadata: Document metadata
        rank: Position in results (1-indexed)
    """
    doc_id: str
    score: float
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    rank: int = 0


class Tokenizer(Protocol):
    """Protocol for tokenization strategies."""
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into terms."""
        ...


class SimpleTokenizer:
    """
    Simple whitespace tokenizer with optional stemming.
    
    For production, consider NLTK or spaCy tokenizers.
    """
    
    # Stopwords for English
    STOPWORDS: ClassVar[frozenset] = frozenset({
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
        'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'this',
        'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they'
    })
    
    def __init__(
        self,
        lowercase: bool = True,
        remove_stopwords: bool = True,
        min_length: int = 2
    ):
        self.lowercase = lowercase
        self.remove_stopwords = remove_stopwords
        self.min_length = min_length
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into terms."""
        import re
        
        # Extract words
        if self.lowercase:
            text = text.lower()
        
        tokens = re.findall(r'\b\w+\b', text)
        
        # Filter
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.STOPWORDS]
        
        tokens = [t for t in tokens if len(t) >= self.min_length]
        
        return tokens


class BM25Index:
    """
    BM25 index with persistence support.
    
    Features:
    - Okapi BM25 and BM25+ variants
    - Index persistence to disk
    - Incremental updates
    - Thread-safe operations
    """
    
    def __init__(
        self,
        tokenizer: Optional[Tokenizer] = None,
        variant: str = "okapi",  # "okapi" or "plus"
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 0.5  # For BM25+
    ):
        """
        Initialize BM25 index.
        
        Args:
            tokenizer: Tokenizer to use
            variant: BM25 variant ("okapi" or "plus")
            k1: Term frequency saturation parameter
            b: Length normalization parameter
            delta: Delta for BM25+ variant
        """
        self.tokenizer = tokenizer or SimpleTokenizer()
        self.variant = variant
        self.k1 = k1
        self.b = b
        self.delta = delta
        
        self._lock = threading.RLock()
        self._index: Optional[Union[BM25Okapi, BM25Plus]] = None
        self._documents: List[Dict[str, Any]] = []
        self._tokenized_corpus: List[List[str]] = []
    
    @property
    def is_built(self) -> bool:
        """Check if index is built."""
        return self._index is not None
    
    @property
    def document_count(self) -> int:
        """Number of indexed documents."""
        return len(self._documents)
    
    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        content_field: str = "page_content",
        id_field: str = "id"
    ) -> None:
        """
        Add documents to the index.
        
        Args:
            documents: List of document dictionaries
            content_field: Field containing document text
            id_field: Field containing document ID
        """
        with self._lock:
            for doc in documents:
                content = doc.get(content_field, "")
                tokens = self.tokenizer.tokenize(content)
                
                self._documents.append({
                    "id": doc.get(id_field, str(len(self._documents))),
                    "content": content,
                    "metadata": {k: v for k, v in doc.items() 
                               if k not in (content_field, id_field)},
                    "tokens": tokens
                })
                self._tokenized_corpus.append(tokens)
            
            logger.info(f"Added {len(documents)} documents. Total: {self.document_count}")
    
    def build(self) -> None:
        """Build the BM25 index from added documents."""
        with self._lock:
            if not self._tokenized_corpus:
                logger.warning("No documents to index")
                return
            
            logger.info(f"Building BM25 index ({self.variant}) with {len(self._tokenized_corpus)} documents")
            
            if self.variant == "plus":
                self._index = BM25Plus(
                    self._tokenized_corpus,
                    k1=self.k1,
                    b=self.b,
                    delta=self.delta
                )
            else:
                self._index = BM25Okapi(
                    self._tokenized_corpus,
                    k1=self.k1,
                    b=self.b
                )
            
            logger.info("BM25 index built successfully")
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        score_threshold: float = 0.0
    ) -> List[SparseSearchResult]:
        """
        Search the index.
        
        Args:
            query: Search query
            top_k: Number of results to return
            score_threshold: Minimum score threshold
            
        Returns:
            List of SparseSearchResult
        """
        if not self.is_built:
            logger.warning("Index not built. Call build() first.")
            return []
        
        with self._lock:
            # Tokenize query
            query_tokens = self.tokenizer.tokenize(query)
            
            if not query_tokens:
                return []
            
            # Get scores
            scores = self._index.get_scores(query_tokens)
            
            # Get top-k indices
            top_indices = np.argsort(scores)[::-1][:top_k]
            
            results = []
            for rank, idx in enumerate(top_indices, 1):
                score = float(scores[idx])
                
                if score < score_threshold:
                    continue
                
                doc = self._documents[idx]
                results.append(SparseSearchResult(
                    doc_id=doc["id"],
                    score=score,
                    content=doc["content"],
                    metadata=doc["metadata"],
                    rank=rank
                ))
            
            return results
    
    def save(self, path: str) -> None:
        """
        Save index to disk.
        
        Args:
            path: Directory path to save index
        """
        with self._lock:
            os.makedirs(path, exist_ok=True)
            
            # Save index
            index_path = os.path.join(path, "bm25_index.pkl")
            with open(index_path, "wb") as f:
                pickle.dump({
                    "index": self._index,
                    "documents": self._documents,
                    "tokenized_corpus": self._tokenized_corpus,
                    "config": {
                        "variant": self.variant,
                        "k1": self.k1,
                        "b": self.b,
                        "delta": self.delta
                    }
                }, f)
            
            logger.info(f"Saved BM25 index to {path}")
    
    def load(self, path: str) -> bool:
        """
        Load index from disk.
        
        Args:
            path: Directory path containing index
            
        Returns:
            True if loaded successfully
        """
        index_path = os.path.join(path, "bm25_index.pkl")
        
        if not os.path.exists(index_path):
            logger.warning(f"No index found at {path}")
            return False
        
        with self._lock:
            try:
                with open(index_path, "rb") as f:
                    data = pickle.load(f)
                
                self._index = data["index"]
                self._documents = data["documents"]
                self._tokenized_corpus = data["tokenized_corpus"]
                
                config = data.get("config", {})
                self.variant = config.get("variant", self.variant)
                self.k1 = config.get("k1", self.k1)
                self.b = config.get("b", self.b)
                self.delta = config.get("delta", self.delta)
                
                logger.info(f"Loaded BM25 index with {self.document_count} documents")
                return True
                
            except Exception as e:
                logger.error(f"Failed to load index: {e}")
                return False
    
    def clear(self) -> None:
        """Clear the index."""
        with self._lock:
            self._index = None
            self._documents = []
            self._tokenized_corpus = []


class SparseRetriever:
    """
    Production sparse retriever using BM25.
    
    Features:
    - Automatic index management
    - Persistence and lazy loading
    - Integration with document store
    - Configurable parameters
    
    Usage:
        retriever = SparseRetriever()
        retriever.index_documents(documents)
        results = retriever.retrieve("What is attention mechanism?", top_k=10)
    """
    
    def __init__(
        self,
        config_path: str = "config/config.yaml",
        index_path: Optional[str] = None,
        auto_load: bool = True
    ):
        """
        Initialize sparse retriever.
        
        Args:
            config_path: Path to configuration
            index_path: Path to store/load index
            auto_load: Automatically load existing index
        """
        self._load_config(config_path)
        
        # Set index path
        self.index_path = index_path or self._get_default_index_path()
        
        # Initialize BM25 index
        bm25_config = self.config.get("retrieval", {}).get("bm25", {})
        self.index = BM25Index(
            tokenizer=SimpleTokenizer(
                lowercase=True,
                remove_stopwords=True,
                min_length=2
            ),
            variant=bm25_config.get("variant", "okapi"),
            k1=bm25_config.get("k1", 1.5),
            b=bm25_config.get("b", 0.75)
        )
        
        # Auto-load existing index
        if auto_load and self.index_path:
            self._try_load_index()
        
        logger.info(f"SparseRetriever initialized (docs: {self.index.document_count})")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            self.config = {}
    
    def _get_default_index_path(self) -> str:
        """Get default index storage path."""
        data_dir = self.config.get("paths", {}).get("data_dir", "data")
        return os.path.join(data_dir, "bm25_index")
    
    def _try_load_index(self) -> None:
        """Attempt to load existing index."""
        if os.path.exists(self.index_path):
            self.index.load(self.index_path)
    
    def index_documents(
        self,
        documents: List[Any],
        content_field: str = "page_content",
        save: bool = True
    ) -> None:
        """
        Index documents for BM25 search.
        
        Args:
            documents: List of documents (dicts or Document objects)
            content_field: Field/attribute containing text
            save: Save index after building
        """
        # Convert to dicts if needed
        doc_dicts = []
        for i, doc in enumerate(documents):
            if hasattr(doc, "page_content"):
                # LangChain Document
                doc_dicts.append({
                    "id": str(i),
                    "page_content": doc.page_content,
                    **doc.metadata
                })
            elif isinstance(doc, dict):
                doc_dicts.append({
                    "id": doc.get("id", str(i)),
                    **doc
                })
            else:
                doc_dicts.append({
                    "id": str(i),
                    "page_content": str(doc)
                })
        
        # Clear and rebuild
        self.index.clear()
        self.index.add_documents(doc_dicts, content_field=content_field)
        self.index.build()
        
        # Save
        if save and self.index_path:
            self.index.save(self.index_path)
    
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        score_threshold: float = 0.0
    ) -> List[SparseSearchResult]:
        """
        Retrieve documents using BM25.
        
        Args:
            query: Search query
            top_k: Number of results
            score_threshold: Minimum score
            
        Returns:
            List of SparseSearchResult
        """
        return self.index.search(query, top_k=top_k, score_threshold=score_threshold)
    
    def retrieve_with_keywords(
        self,
        query: str,
        keywords: List[str],
        top_k: int = 10,
        keyword_boost: float = 1.5
    ) -> List[SparseSearchResult]:
        """
        Retrieve with keyword boosting.
        
        Boosts query with additional keywords (e.g., from entity extraction).
        
        Args:
            query: Original query
            keywords: Additional keywords to boost
            top_k: Number of results
            keyword_boost: Weight for keywords
            
        Returns:
            List of SparseSearchResult
        """
        # Combine query with boosted keywords
        boosted_query = query
        for kw in keywords:
            # Repeat keywords for boosting effect
            boosted_query += f" {kw}" * int(keyword_boost)
        
        return self.retrieve(boosted_query, top_k=top_k)
    
    def save_index(self) -> None:
        """Save current index to disk."""
        if self.index_path:
            self.index.save(self.index_path)
    
    def load_index(self) -> bool:
        """Load index from disk."""
        if self.index_path:
            return self.index.load(self.index_path)
        return False


# Convenience function
def create_sparse_retriever(config_path: str = "config/config.yaml") -> SparseRetriever:
    """Create a sparse retriever instance."""
    return SparseRetriever(config_path=config_path)

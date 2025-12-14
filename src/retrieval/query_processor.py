"""
Enhanced Query Processor - Production-Grade Query Processing Pipeline

This module orchestrates query normalization, classification, and entity extraction
to produce enriched query objects for intelligent retrieval.

Integrates:
- QueryAnalyzer: Query type classification and complexity scoring
- EntityExtractor: Named entity recognition and technical term extraction
- Normalization: Text cleaning and standardization
"""

from __future__ import annotations

import hashlib
import re
import string
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import yaml

from src.retrieval.entity_extractor import EntityExtractor, ExtractionResult
from src.retrieval.query_analyzer import QueryAnalysis, QueryAnalyzer, QueryType
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass(frozen=True)
class ProcessedQuery:
    """
    Immutable processed query with all enrichments.
    
    Attributes:
        original_query: The raw user query
        normalized_query: Cleaned and normalized query
        query_hash: MD5 hash for caching
        analysis: Query classification and complexity from QueryAnalyzer
        entities: Extracted entities from EntityExtractor
        keywords: Combined keywords for BM25 boosting
        metadata: Additional processing metadata
    """
    original_query: str
    normalized_query: str
    query_hash: str
    analysis: QueryAnalysis
    entities: ExtractionResult
    keywords: Tuple[str, ...] = field(default_factory=tuple)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def query_type(self) -> QueryType:
        """Shortcut to query type."""
        return self.analysis.query_type
    
    @property
    def complexity_score(self) -> int:
        """Shortcut to complexity score."""
        return self.analysis.complexity_score
    
    @property
    def requires_multi_hop(self) -> bool:
        """Whether multi-hop retrieval is recommended."""
        return self.analysis.requires_multi_hop
    
    @property
    def suggested_top_k(self) -> int:
        """Recommended number of documents to retrieve."""
        return self.analysis.suggested_top_k
    
    @property
    def technical_terms(self) -> List[str]:
        """Technical terms for BM25 boosting."""
        return self.entities.technical_terms
    
    @property
    def named_entities(self) -> List[str]:
        """Named entities for filtering."""
        return self.entities.named_entities
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "original_query": self.original_query,
            "normalized_query": self.normalized_query,
            "query_hash": self.query_hash,
            "query_type": self.analysis.query_type.name,
            "complexity_score": self.analysis.complexity_score,
            "requires_multi_hop": self.analysis.requires_multi_hop,
            "suggested_top_k": self.analysis.suggested_top_k,
            "keywords": list(self.keywords),
            "technical_terms": self.technical_terms,
            "named_entities": self.named_entities,
        }


class QueryNormalizer:
    """
    Query normalization utilities.
    
    Handles:
    - Case normalization (configurable)
    - Whitespace cleanup
    - Unicode normalization
    - Optional punctuation handling
    """
    
    # Contraction expansions
    CONTRACTIONS: Dict[str, str] = {
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "won't": "will not",
        "wouldn't": "would not",
        "couldn't": "could not",
        "shouldn't": "should not",
        "can't": "cannot",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "haven't": "have not",
        "hasn't": "has not",
        "hadn't": "had not",
        "i'm": "i am",
        "you're": "you are",
        "we're": "we are",
        "they're": "they are",
        "it's": "it is",
        "that's": "that is",
        "what's": "what is",
        "who's": "who is",
        "where's": "where is",
        "how's": "how is",
        "i've": "i have",
        "you've": "you have",
        "we've": "we have",
        "they've": "they have",
        "i'll": "i will",
        "you'll": "you will",
        "we'll": "we will",
        "they'll": "they will",
        "i'd": "i would",
        "you'd": "you would",
        "we'd": "we would",
        "they'd": "they would",
    }
    
    @classmethod
    def normalize(
        cls,
        query: str,
        lowercase: bool = True,
        expand_contractions: bool = True,
        remove_punctuation: bool = False,
        preserve_case_for_entities: bool = True
    ) -> str:
        """
        Normalize a query string.
        
        Args:
            query: Raw query string
            lowercase: Convert to lowercase
            expand_contractions: Expand contractions (e.g., don't -> do not)
            remove_punctuation: Remove all punctuation
            preserve_case_for_entities: Keep original case (for NER)
            
        Returns:
            Normalized query string
        """
        if not query:
            return ""
        
        # Unicode normalization
        import unicodedata
        text = unicodedata.normalize("NFKC", query)
        
        # Expand contractions
        if expand_contractions:
            for contraction, expansion in cls.CONTRACTIONS.items():
                text = re.sub(
                    r'\b' + re.escape(contraction) + r'\b',
                    expansion,
                    text,
                    flags=re.IGNORECASE
                )
        
        # Lowercase (but we may keep original for entity extraction)
        if lowercase and not preserve_case_for_entities:
            text = text.lower()
        
        # Remove punctuation (optional)
        if remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Normalize whitespace
        text = " ".join(text.split())
        
        return text.strip()
    
    @classmethod
    def compute_hash(cls, query: str) -> str:
        """Compute MD5 hash of query for caching."""
        return hashlib.md5(query.encode('utf-8')).hexdigest()


class QueryProcessor:
    """
    Production query processor combining normalization, analysis, and entity extraction.
    
    This is the main entry point for query processing in the RAG pipeline.
    
    Features:
    - Full query enrichment pipeline
    - Configurable components
    - Result caching
    - Backwards-compatible API
    
    Usage:
        processor = QueryProcessor()
        result = processor.process("What is the difference between BERT and GPT?")
        print(result.query_type)  # QueryType.COMPARATIVE
        print(result.technical_terms)  # ['bert', 'gpt']
    """
    
    def __init__(
        self,
        config_path: str = "config/config.yaml",
        use_ml_classifier: bool = True,
        use_spacy: bool = True
    ):
        """
        Initialize query processor.
        
        Args:
            config_path: Path to configuration file
            use_ml_classifier: Use ML-based query classification
            use_spacy: Use spaCy for entity extraction
        """
        self._load_config(config_path)
        
        # Initialize components
        self.analyzer = QueryAnalyzer(
            config_path=config_path,
            use_ml_classifier=use_ml_classifier
        )
        self.extractor = EntityExtractor(
            use_spacy=use_spacy,
            use_regex=True
        )
        self.normalizer = QueryNormalizer()
        
        logger.info("QueryProcessor initialized with analyzer and extractor")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            self.config = {}
    
    @lru_cache(maxsize=1024)
    def process(self, query: str) -> ProcessedQuery:
        """
        Process a query through the full enrichment pipeline.
        
        Args:
            query: Raw user query
            
        Returns:
            ProcessedQuery with all enrichments
        """
        if not query or not query.strip():
            return self._empty_result(query)
        
        # Normalize query
        normalized = self.normalizer.normalize(
            query,
            lowercase=False,  # Keep case for entity extraction
            expand_contractions=True
        )
        
        # Compute hash
        query_hash = self.normalizer.compute_hash(normalized.lower())
        
        # Analyze query
        analysis = self.analyzer.analyze(normalized)
        
        # Extract entities
        entities = self.extractor.extract(normalized)
        
        # Combine keywords from analysis and entities
        combined_keywords = self._combine_keywords(analysis, entities)
        
        return ProcessedQuery(
            original_query=query,
            normalized_query=normalized,
            query_hash=query_hash,
            analysis=analysis,
            entities=entities,
            keywords=tuple(combined_keywords),
            metadata={
                "processor_version": "2.0",
                "components": ["normalizer", "analyzer", "extractor"]
            }
        )
    
    def _combine_keywords(
        self, 
        analysis: QueryAnalysis, 
        entities: ExtractionResult
    ) -> List[str]:
        """Combine keywords from multiple sources."""
        keywords = list(analysis.keywords)
        
        # Add entity keywords
        entity_keywords = entities.to_keywords()
        
        # Merge without duplicates
        seen = set(keywords)
        for kw in entity_keywords:
            if kw not in seen:
                keywords.append(kw)
                seen.add(kw)
        
        return keywords
    
    def _empty_result(self, query: str) -> ProcessedQuery:
        """Create empty result for invalid queries."""
        return ProcessedQuery(
            original_query=query,
            normalized_query="",
            query_hash="",
            analysis=QueryAnalysis(
                query_type=QueryType.UNKNOWN,
                confidence=0.0,
                complexity_score=1,
                requires_multi_hop=False,
                suggested_top_k=5
            ),
            entities=ExtractionResult()
        )
    
    # Backwards-compatible methods
    def normalize_query(self, query: str) -> str:
        """Legacy method: Normalize query string."""
        return self.normalizer.normalize(query, lowercase=True)
    
    def extract_keywords(self, query: str) -> List[str]:
        """Legacy method: Extract keywords from query."""
        result = self.process(query)
        return list(result.keywords)
    
    def clear_cache(self) -> None:
        """Clear all caches."""
        self.process.cache_clear()
        self.analyzer.clear_cache()
        self.extractor.clear_cache()


# Convenience function for simple usage
def process_query(query: str) -> ProcessedQuery:
    """Process a query using the default processor."""
    return QueryProcessor().process(query)

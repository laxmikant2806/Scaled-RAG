"""
Query Analyzer Module - Production-Grade Query Classification & Complexity Scoring

This module provides zero-shot query classification and complexity analysis
for intelligent routing in the RAG pipeline.

Design Principles:
- Lazy loading of models to minimize startup time
- Thread-safe singleton pattern for model caching
- Graceful degradation with rule-based fallbacks
- Extensible query type taxonomy
"""

from __future__ import annotations

import re
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Dict,
    List,
    Optional,
    Protocol,
    Tuple,
    Union,
)

import yaml

from src.utils.logger import setup_logger

if TYPE_CHECKING:
    from transformers import Pipeline

logger = setup_logger(__name__)


class QueryType(Enum):
    """
    Taxonomy of query types for routing decisions.
    
    Each type maps to different retrieval strategies:
    - FACTUAL: Single-hop dense retrieval sufficient
    - ANALYTICAL: May need multi-hop or broader context
    - COMPARATIVE: Requires multiple document retrieval
    - PROCEDURAL: Step-by-step, often sequential chunks
    - DEFINITIONAL: Dictionary-style, precise matching
    - EXPLORATORY: Open-ended, needs diverse results
    """
    FACTUAL = auto()
    ANALYTICAL = auto()
    COMPARATIVE = auto()
    PROCEDURAL = auto()
    DEFINITIONAL = auto()
    EXPLORATORY = auto()
    UNKNOWN = auto()

    @classmethod
    def from_string(cls, value: str) -> "QueryType":
        """Safe conversion from string with fallback."""
        try:
            return cls[value.upper()]
        except KeyError:
            return cls.UNKNOWN


@dataclass(frozen=True)
class QueryAnalysis:
    """
    Immutable analysis result for a query.
    
    Attributes:
        query_type: Classified type of the query
        confidence: Classification confidence [0.0, 1.0]
        complexity_score: Estimated complexity [1-5]
        requires_multi_hop: Whether iterative retrieval is recommended
        suggested_top_k: Recommended number of documents to retrieve
        keywords: Extracted important terms
        metadata: Additional analysis metadata
    """
    query_type: QueryType
    confidence: float
    complexity_score: int
    requires_multi_hop: bool
    suggested_top_k: int
    keywords: Tuple[str, ...] = field(default_factory=tuple)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Validate invariants
        if not 0.0 <= self.confidence <= 1.0:
            object.__setattr__(self, 'confidence', max(0.0, min(1.0, self.confidence)))
        if not 1 <= self.complexity_score <= 5:
            object.__setattr__(self, 'complexity_score', max(1, min(5, self.complexity_score)))


class QueryClassifier(Protocol):
    """Protocol for query classification strategies."""
    
    def classify(self, query: str) -> Tuple[QueryType, float]:
        """Classify query and return (type, confidence)."""
        ...


class RuleBasedClassifier:
    """
    Fast rule-based classifier using keyword patterns.
    
    Used as fallback when ML models are unavailable or for low-latency requirements.
    """
    
    # Compiled patterns for efficiency
    PATTERNS: ClassVar[Dict[QueryType, re.Pattern]] = {
        QueryType.DEFINITIONAL: re.compile(
            r'\b(what\s+is|define|meaning\s+of|definition|explain\s+what)\b',
            re.IGNORECASE
        ),
        QueryType.PROCEDURAL: re.compile(
            r'\b(how\s+to|steps\s+to|guide|tutorial|process\s+for|way\s+to)\b',
            re.IGNORECASE
        ),
        QueryType.COMPARATIVE: re.compile(
            r'\b(compare|versus|vs\.?|difference\s+between|better|worse|similarities)\b',
            re.IGNORECASE
        ),
        QueryType.ANALYTICAL: re.compile(
            r'\b(why|analyze|analysis|reason|cause|effect|impact|implications)\b',
            re.IGNORECASE
        ),
        QueryType.EXPLORATORY: re.compile(
            r'\b(tell\s+me\s+about|overview|introduction|summary|explain)\b',
            re.IGNORECASE
        ),
    }

    def classify(self, query: str) -> Tuple[QueryType, float]:
        """
        Classify using pattern matching.
        
        Returns highest confidence match or FACTUAL as default.
        """
        matches: List[Tuple[QueryType, int]] = []
        
        for query_type, pattern in self.PATTERNS.items():
            match = pattern.search(query)
            if match:
                # Weight by match position (earlier = more important)
                weight = 1.0 - (match.start() / max(len(query), 1)) * 0.3
                matches.append((query_type, weight))
        
        if matches:
            # Return best match
            best_type, confidence = max(matches, key=lambda x: x[1])
            return best_type, min(confidence, 0.85)  # Cap confidence for rule-based
        
        return QueryType.FACTUAL, 0.5


class ZeroShotClassifier:
    """
    Zero-shot classification using transformer models.
    
    Uses Hugging Face's zero-shot classification pipeline with
    lazy model loading and thread-safe singleton pattern.
    """
    
    _instance: ClassVar[Optional["ZeroShotClassifier"]] = None
    _lock: ClassVar[threading.Lock] = threading.Lock()
    _pipeline: Optional["Pipeline"] = None
    
    # Label mapping for zero-shot classification
    LABELS: ClassVar[Dict[str, QueryType]] = {
        "factual question": QueryType.FACTUAL,
        "definition or explanation": QueryType.DEFINITIONAL,
        "how-to or procedural": QueryType.PROCEDURAL,
        "comparison or versus": QueryType.COMPARATIVE,
        "analysis or reasoning": QueryType.ANALYTICAL,
        "exploration or overview": QueryType.EXPLORATORY,
    }
    
    def __new__(cls, model_name: str = "facebook/bart-large-mnli") -> "ZeroShotClassifier":
        """Thread-safe singleton instantiation."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._model_name = model_name
                    instance._initialized = False
                    cls._instance = instance
        return cls._instance
    
    def _ensure_initialized(self) -> bool:
        """Lazy initialization of the classification pipeline."""
        if self._initialized:
            return self._pipeline is not None
            
        with self._lock:
            if self._initialized:
                return self._pipeline is not None
                
            try:
                from transformers import pipeline
                
                logger.info(f"Loading zero-shot classifier: {self._model_name}")
                self._pipeline = pipeline(
                    "zero-shot-classification",
                    model=self._model_name,
                    device=-1  # CPU for compatibility; change to 0 for GPU
                )
                self._initialized = True
                logger.info("Zero-shot classifier loaded successfully")
                return True
            except Exception as e:
                logger.warning(f"Failed to load zero-shot classifier: {e}")
                self._initialized = True  # Don't retry on failure
                return False
    
    def classify(self, query: str) -> Tuple[QueryType, float]:
        """
        Classify query using zero-shot classification.
        
        Falls back to UNKNOWN with low confidence if model unavailable.
        """
        if not self._ensure_initialized():
            return QueryType.UNKNOWN, 0.0
        
        try:
            result = self._pipeline(
                query,
                candidate_labels=list(self.LABELS.keys()),
                multi_label=False
            )
            
            top_label = result["labels"][0]
            confidence = result["scores"][0]
            query_type = self.LABELS.get(top_label, QueryType.UNKNOWN)
            
            return query_type, confidence
            
        except Exception as e:
            logger.error(f"Zero-shot classification failed: {e}")
            return QueryType.UNKNOWN, 0.0


class ComplexityAnalyzer:
    """
    Analyzes query complexity to determine retrieval strategy.
    
    Complexity factors:
    - Query length and structure
    - Presence of conjunctions/multi-part questions
    - Technical vocabulary density
    - Temporal or conditional clauses
    """
    
    # Patterns indicating complexity
    MULTI_PART_PATTERN = re.compile(r'\b(and|also|additionally|furthermore|moreover)\b', re.I)
    CONDITIONAL_PATTERN = re.compile(r'\b(if|when|unless|assuming|given\s+that)\b', re.I)
    TEMPORAL_PATTERN = re.compile(r'\b(before|after|during|while|since|until)\b', re.I)
    QUESTION_WORDS = re.compile(r'\b(who|what|where|when|why|how|which)\b', re.I)
    
    @classmethod
    def analyze(cls, query: str) -> Tuple[int, bool]:
        """
        Analyze query complexity.
        
        Returns:
            Tuple of (complexity_score [1-5], requires_multi_hop)
        """
        score = 1
        
        # Length factor
        word_count = len(query.split())
        if word_count > 20:
            score += 1
        if word_count > 40:
            score += 1
        
        # Multi-part questions
        multi_parts = len(cls.MULTI_PART_PATTERN.findall(query))
        if multi_parts > 0:
            score += min(multi_parts, 2)
        
        # Conditional complexity
        if cls.CONDITIONAL_PATTERN.search(query):
            score += 1
        
        # Temporal reasoning
        if cls.TEMPORAL_PATTERN.search(query):
            score += 1
        
        # Multiple question words
        question_words = len(set(cls.QUESTION_WORDS.findall(query.lower())))
        if question_words > 1:
            score += 1
        
        # Normalize to 1-5
        complexity = min(max(score, 1), 5)
        
        # Multi-hop needed for complex queries
        requires_multi_hop = complexity >= 3 or multi_parts > 0
        
        return complexity, requires_multi_hop


class QueryAnalyzer:
    """
    Production query analyzer combining multiple classification strategies.
    
    Features:
    - Hybrid classification (rule-based + ML)
    - Complexity analysis for routing
    - Keyword extraction for BM25 boosting
    - Configurable thresholds and strategies
    
    Usage:
        analyzer = QueryAnalyzer()
        analysis = analyzer.analyze("What is the difference between CNN and RNN?")
        print(analysis.query_type)  # QueryType.COMPARATIVE
        print(analysis.requires_multi_hop)  # True
    """
    
    def __init__(
        self,
        config_path: str = "config/config.yaml",
        use_ml_classifier: bool = True,
        ml_confidence_threshold: float = 0.6
    ):
        """
        Initialize the query analyzer.
        
        Args:
            config_path: Path to configuration file
            use_ml_classifier: Whether to use ML-based classification
            ml_confidence_threshold: Minimum confidence to trust ML results
        """
        self._load_config(config_path)
        
        self.use_ml = use_ml_classifier
        self.ml_threshold = ml_confidence_threshold
        
        # Initialize classifiers
        self.rule_classifier = RuleBasedClassifier()
        self.ml_classifier = ZeroShotClassifier() if use_ml_classifier else None
        
        # Top-k suggestions by query type
        self.top_k_map: Dict[QueryType, int] = {
            QueryType.FACTUAL: 5,
            QueryType.DEFINITIONAL: 3,
            QueryType.PROCEDURAL: 7,
            QueryType.COMPARATIVE: 10,
            QueryType.ANALYTICAL: 8,
            QueryType.EXPLORATORY: 10,
            QueryType.UNKNOWN: 5,
        }
        
        logger.info(f"QueryAnalyzer initialized (ML={use_ml_classifier})")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration from YAML."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Config not found at {config_path}, using defaults")
            self.config = {}
    
    @lru_cache(maxsize=1024)
    def analyze(self, query: str) -> QueryAnalysis:
        """
        Perform comprehensive query analysis.
        
        Results are cached for repeated queries.
        
        Args:
            query: The user query to analyze
            
        Returns:
            QueryAnalysis with type, complexity, and recommendations
        """
        # Normalize query
        normalized = query.strip()
        if not normalized:
            return QueryAnalysis(
                query_type=QueryType.UNKNOWN,
                confidence=0.0,
                complexity_score=1,
                requires_multi_hop=False,
                suggested_top_k=5
            )
        
        # Get classifications from both strategies
        rule_type, rule_conf = self.rule_classifier.classify(normalized)
        
        ml_type, ml_conf = QueryType.UNKNOWN, 0.0
        if self.ml_classifier and self.use_ml:
            ml_type, ml_conf = self.ml_classifier.classify(normalized)
        
        # Combine results: prefer ML if confident, else use rules
        if ml_conf >= self.ml_threshold:
            final_type = ml_type
            final_conf = ml_conf
        elif rule_conf >= 0.6:
            final_type = rule_type
            final_conf = rule_conf
        else:
            # Ensemble: average if both available
            if ml_conf > 0:
                final_type = ml_type if ml_conf > rule_conf else rule_type
                final_conf = (ml_conf + rule_conf) / 2
            else:
                final_type = rule_type
                final_conf = rule_conf
        
        # Analyze complexity
        complexity, requires_multi_hop = ComplexityAnalyzer.analyze(normalized)
        
        # Extract keywords
        keywords = self._extract_keywords(normalized)
        
        # Determine suggested top_k
        base_top_k = self.top_k_map.get(final_type, 5)
        # Increase for complex queries
        adjusted_top_k = base_top_k + (complexity - 1) * 2
        
        return QueryAnalysis(
            query_type=final_type,
            confidence=final_conf,
            complexity_score=complexity,
            requires_multi_hop=requires_multi_hop,
            suggested_top_k=min(adjusted_top_k, 20),  # Cap at 20
            keywords=tuple(keywords),
            metadata={
                "rule_classification": (rule_type.name, rule_conf),
                "ml_classification": (ml_type.name, ml_conf) if ml_conf > 0 else None,
            }
        )
    
    def _extract_keywords(self, query: str) -> List[str]:
        """
        Extract important keywords for BM25 boosting.
        
        Simple extraction; can be enhanced with TF-IDF or KeyBERT.
        """
        # Stopwords (minimal set)
        stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
            'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'this',
            'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
            'what', 'which', 'who', 'whom', 'when', 'where', 'why', 'how', 'me',
            'my', 'your', 'its', 'our', 'their', 'if', 'then', 'else', 'about'
        }
        
        # Tokenize and filter
        words = re.findall(r'\b[a-zA-Z]{2,}\b', query.lower())
        keywords = [w for w in words if w not in stopwords]
        
        # Return unique keywords preserving order
        seen = set()
        unique = []
        for kw in keywords:
            if kw not in seen:
                seen.add(kw)
                unique.append(kw)
        
        return unique[:10]  # Limit to top 10
    
    def clear_cache(self) -> None:
        """Clear the analysis cache."""
        self.analyze.cache_clear()


# Convenience function for simple usage
def analyze_query(query: str) -> QueryAnalysis:
    """Analyze a query using the default analyzer."""
    return QueryAnalyzer().analyze(query)

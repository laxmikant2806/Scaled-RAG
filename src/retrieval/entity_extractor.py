"""
Entity Extractor Module - Production-Grade Named Entity Recognition

This module provides entity extraction for query enhancement and BM25 keyword boosting.
Supports multiple backends: spaCy (preferred), regex fallback, and custom patterns.

Design Principles:
- Lazy loading of heavy models (spaCy)
- Thread-safe singleton for model caching
- Extensible entity type definitions
- Graceful degradation to regex when spaCy unavailable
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
    FrozenSet,
    List,
    Optional,
    Protocol,
    Set,
    Tuple,
    Union,
)

from src.utils.logger import setup_logger

if TYPE_CHECKING:
    import spacy
    from spacy.language import Language

logger = setup_logger(__name__)


class EntityType(Enum):
    """
    Entity types for RAG query processing.
    
    Aligned with common NER schemas (OntoNotes, CoNLL) plus domain-specific types.
    """
    # Standard NER types
    PERSON = auto()
    ORGANIZATION = auto()
    LOCATION = auto()
    DATE = auto()
    TIME = auto()
    MONEY = auto()
    PERCENT = auto()
    
    # Technical/Domain types
    TECHNICAL_TERM = auto()
    PROGRAMMING_LANGUAGE = auto()
    FRAMEWORK = auto()
    ALGORITHM = auto()
    MODEL_NAME = auto()
    
    # Document-specific
    SECTION = auto()
    CHAPTER = auto()
    
    # Generic
    QUANTITY = auto()
    UNKNOWN = auto()

    @classmethod
    def from_spacy_label(cls, label: str) -> "EntityType":
        """Map spaCy entity labels to our types."""
        mapping = {
            "PERSON": cls.PERSON,
            "ORG": cls.ORGANIZATION,
            "GPE": cls.LOCATION,
            "LOC": cls.LOCATION,
            "DATE": cls.DATE,
            "TIME": cls.TIME,
            "MONEY": cls.MONEY,
            "PERCENT": cls.PERCENT,
            "QUANTITY": cls.QUANTITY,
            "CARDINAL": cls.QUANTITY,
            "ORDINAL": cls.QUANTITY,
        }
        return mapping.get(label, cls.UNKNOWN)


@dataclass(frozen=True)
class Entity:
    """
    Immutable entity extracted from text.
    
    Attributes:
        text: The entity surface form
        entity_type: Classified entity type
        start: Start character offset in original text
        end: End character offset in original text
        confidence: Extraction confidence [0.0, 1.0]
        normalized: Normalized form of entity (lowercase, canonical)
    """
    text: str
    entity_type: EntityType
    start: int
    end: int
    confidence: float = 1.0
    normalized: str = ""
    
    def __post_init__(self):
        if not self.normalized:
            object.__setattr__(self, 'normalized', self.text.lower().strip())

    def __hash__(self):
        return hash((self.normalized, self.entity_type))
    
    def __eq__(self, other):
        if not isinstance(other, Entity):
            return False
        return self.normalized == other.normalized and self.entity_type == other.entity_type


@dataclass
class ExtractionResult:
    """
    Result of entity extraction on a query.
    
    Attributes:
        entities: List of extracted entities
        entity_types: Set of entity types found
        technical_terms: Technical terms for BM25 boosting
        named_entities: Person, Org, Location entities for filtering
    """
    entities: List[Entity] = field(default_factory=list)
    
    @property
    def entity_types(self) -> FrozenSet[EntityType]:
        return frozenset(e.entity_type for e in self.entities)
    
    @property
    def technical_terms(self) -> List[str]:
        tech_types = {
            EntityType.TECHNICAL_TERM,
            EntityType.PROGRAMMING_LANGUAGE,
            EntityType.FRAMEWORK,
            EntityType.ALGORITHM,
            EntityType.MODEL_NAME,
        }
        return [e.text for e in self.entities if e.entity_type in tech_types]
    
    @property
    def named_entities(self) -> List[str]:
        named_types = {
            EntityType.PERSON,
            EntityType.ORGANIZATION,
            EntityType.LOCATION,
        }
        return [e.text for e in self.entities if e.entity_type in named_types]
    
    def get_by_type(self, entity_type: EntityType) -> List[Entity]:
        return [e for e in self.entities if e.entity_type == entity_type]
    
    def to_keywords(self) -> List[str]:
        """Convert entities to keyword list for BM25."""
        return list(dict.fromkeys(e.normalized for e in self.entities))


class EntityExtractorBackend(Protocol):
    """Protocol for entity extraction backends."""
    
    def extract(self, text: str) -> List[Entity]:
        """Extract entities from text."""
        ...


class RegexEntityExtractor:
    """
    Regex-based entity extractor for lightweight, fast extraction.
    
    Used as fallback or complement to ML-based extraction.
    """
    
    # Technical terms and frameworks
    TECH_TERMS: ClassVar[Set[str]] = {
        # ML/DL
        "machine learning", "deep learning", "neural network", "transformer",
        "attention mechanism", "backpropagation", "gradient descent", "loss function",
        "activation function", "dropout", "batch normalization", "convolution",
        "recurrent", "lstm", "gru", "encoder", "decoder", "embedding",
        "fine-tuning", "transfer learning", "pre-training", "tokenization",
        # RAG specific
        "retrieval", "augmented generation", "vector database", "embedding model",
        "semantic search", "keyword search", "bm25", "reranking", "chunking",
        "hallucination", "faithfulness", "context window", "prompt engineering",
        # Architectures
        "bert", "gpt", "t5", "llama", "falcon", "mistral", "claude", "gemini",
        "rag", "crag", "hyde", "reranker", "cross-encoder", "bi-encoder",
    }
    
    PROGRAMMING_LANGUAGES: ClassVar[Set[str]] = {
        "python", "javascript", "typescript", "java", "c++", "rust", "go",
        "ruby", "php", "swift", "kotlin", "scala", "r", "julia", "sql",
    }
    
    FRAMEWORKS: ClassVar[Set[str]] = {
        "pytorch", "tensorflow", "keras", "jax", "huggingface", "langchain",
        "llamaindex", "fastapi", "flask", "django", "react", "vue", "angular",
        "qdrant", "pinecone", "weaviate", "milvus", "chromadb", "faiss",
    }
    
    # Regex patterns
    PATTERNS: ClassVar[Dict[EntityType, re.Pattern]] = {
        EntityType.DATE: re.compile(
            r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|'
            r'(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|'
            r'\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{4})\b',
            re.IGNORECASE
        ),
        EntityType.PERCENT: re.compile(r'\b(\d+(?:\.\d+)?)\s*%\b'),
        EntityType.MONEY: re.compile(r'\$\s*\d+(?:,\d{3})*(?:\.\d{2})?|\d+(?:,\d{3})*(?:\.\d{2})?\s*(?:dollars?|usd|eur|gbp)\b', re.I),
        EntityType.QUANTITY: re.compile(r'\b\d+(?:\.\d+)?\s*(?:gb|mb|kb|tb|ms|seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b', re.I),
    }
    
    def __init__(self):
        # Pre-compile term patterns for efficiency
        self._tech_pattern = self._build_term_pattern(self.TECH_TERMS)
        self._lang_pattern = self._build_term_pattern(self.PROGRAMMING_LANGUAGES)
        self._framework_pattern = self._build_term_pattern(self.FRAMEWORKS)
    
    def _build_term_pattern(self, terms: Set[str]) -> re.Pattern:
        """Build regex pattern from term set."""
        escaped = [re.escape(t) for t in sorted(terms, key=len, reverse=True)]
        return re.compile(r'\b(' + '|'.join(escaped) + r')\b', re.IGNORECASE)
    
    def extract(self, text: str) -> List[Entity]:
        """Extract entities using regex patterns."""
        entities: List[Entity] = []
        
        # Extract technical terms
        for match in self._tech_pattern.finditer(text):
            entities.append(Entity(
                text=match.group(),
                entity_type=EntityType.TECHNICAL_TERM,
                start=match.start(),
                end=match.end(),
                confidence=0.9
            ))
        
        # Extract programming languages
        for match in self._lang_pattern.finditer(text):
            entities.append(Entity(
                text=match.group(),
                entity_type=EntityType.PROGRAMMING_LANGUAGE,
                start=match.start(),
                end=match.end(),
                confidence=0.95
            ))
        
        # Extract frameworks
        for match in self._framework_pattern.finditer(text):
            entities.append(Entity(
                text=match.group(),
                entity_type=EntityType.FRAMEWORK,
                start=match.start(),
                end=match.end(),
                confidence=0.9
            ))
        
        # Extract pattern-based entities
        for entity_type, pattern in self.PATTERNS.items():
            for match in pattern.finditer(text):
                entities.append(Entity(
                    text=match.group(),
                    entity_type=entity_type,
                    start=match.start(),
                    end=match.end(),
                    confidence=0.85
                ))
        
        return entities


class SpacyEntityExtractor:
    """
    spaCy-based entity extractor with lazy model loading.
    
    Uses en_core_web_sm by default, can be configured for larger models.
    Thread-safe singleton pattern for model caching.
    """
    
    _instance: ClassVar[Optional["SpacyEntityExtractor"]] = None
    _lock: ClassVar[threading.Lock] = threading.Lock()
    _nlp: Optional["Language"] = None
    
    def __new__(cls, model_name: str = "en_core_web_sm") -> "SpacyEntityExtractor":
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
        """Lazy initialization of spaCy model."""
        if self._initialized:
            return self._nlp is not None
        
        with self._lock:
            if self._initialized:
                return self._nlp is not None
            
            try:
                import spacy
                
                logger.info(f"Loading spaCy model: {self._model_name}")
                self._nlp = spacy.load(self._model_name)
                self._initialized = True
                logger.info("spaCy model loaded successfully")
                return True
                
            except OSError:
                logger.warning(f"spaCy model {self._model_name} not found. "
                             f"Install with: python -m spacy download {self._model_name}")
                self._initialized = True
                return False
                
            except ImportError:
                logger.warning("spaCy not installed. Install with: pip install spacy")
                self._initialized = True
                return False
    
    def extract(self, text: str) -> List[Entity]:
        """Extract entities using spaCy NER."""
        if not self._ensure_initialized():
            return []
        
        try:
            doc = self._nlp(text)
            entities = []
            
            for ent in doc.ents:
                entity_type = EntityType.from_spacy_label(ent.label_)
                entities.append(Entity(
                    text=ent.text,
                    entity_type=entity_type,
                    start=ent.start_char,
                    end=ent.end_char,
                    confidence=0.85  # spaCy doesn't provide confidence
                ))
            
            return entities
            
        except Exception as e:
            logger.error(f"spaCy extraction failed: {e}")
            return []


class EntityExtractor:
    """
    Production entity extractor combining multiple backends.
    
    Features:
    - Hybrid extraction (spaCy + regex)
    - Deduplication and merging
    - Configurable backends
    - Result caching
    
    Usage:
        extractor = EntityExtractor()
        result = extractor.extract("How does BERT handle attention in PyTorch?")
        print(result.technical_terms)  # ['bert', 'attention', 'pytorch']
    """
    
    def __init__(
        self,
        use_spacy: bool = True,
        use_regex: bool = True,
        spacy_model: str = "en_core_web_sm"
    ):
        """
        Initialize entity extractor.
        
        Args:
            use_spacy: Whether to use spaCy for NER
            use_regex: Whether to use regex patterns
            spacy_model: spaCy model name
        """
        self.backends: List[EntityExtractorBackend] = []
        
        if use_regex:
            self.backends.append(RegexEntityExtractor())
        
        if use_spacy:
            self.backends.append(SpacyEntityExtractor(spacy_model))
        
        logger.info(f"EntityExtractor initialized with {len(self.backends)} backends")
    
    @lru_cache(maxsize=512)
    def extract(self, text: str) -> ExtractionResult:
        """
        Extract entities from text using all backends.
        
        Results are cached and deduplicated.
        
        Args:
            text: Input text to extract entities from
            
        Returns:
            ExtractionResult with all entities
        """
        if not text or not text.strip():
            return ExtractionResult()
        
        all_entities: List[Entity] = []
        
        for backend in self.backends:
            try:
                entities = backend.extract(text)
                all_entities.extend(entities)
            except Exception as e:
                logger.warning(f"Backend {type(backend).__name__} failed: {e}")
        
        # Deduplicate by normalized text and type
        unique_entities = self._deduplicate(all_entities)
        
        # Sort by position
        unique_entities.sort(key=lambda e: e.start)
        
        return ExtractionResult(entities=unique_entities)
    
    def _deduplicate(self, entities: List[Entity]) -> List[Entity]:
        """
        Deduplicate entities, preferring higher confidence.
        """
        seen: Dict[Tuple[str, EntityType], Entity] = {}
        
        for entity in entities:
            key = (entity.normalized, entity.entity_type)
            
            if key not in seen or entity.confidence > seen[key].confidence:
                seen[key] = entity
        
        return list(seen.values())
    
    def extract_keywords(self, text: str) -> List[str]:
        """
        Extract keywords suitable for BM25 boosting.
        
        Combines entity extraction with basic keyword extraction.
        """
        result = self.extract(text)
        return result.to_keywords()
    
    def clear_cache(self) -> None:
        """Clear the extraction cache."""
        self.extract.cache_clear()


# Convenience function
def extract_entities(text: str) -> ExtractionResult:
    """Extract entities using default extractor."""
    return EntityExtractor().extract(text)

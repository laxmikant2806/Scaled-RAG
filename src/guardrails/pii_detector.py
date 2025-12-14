"""
PII Detector Module - Production-Grade Personal Information Detection

This module provides comprehensive PII detection using:
- Regex patterns for structured PII (SSN, email, phone, credit cards)
- Optional NER for names and addresses
- Configurable detection sensitivity

Design Principles:
- Multiple detection strategies
- Configurable sensitivity levels
- Redaction support
- Thread-safe operations
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import (
    Any,
    ClassVar,
    Dict,
    FrozenSet,
    List,
    Optional,
    Pattern,
    Set,
    Tuple,
)

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class PIIType(Enum):
    """Types of PII that can be detected."""
    # Structured PII
    SSN = auto()
    EMAIL = auto()
    PHONE = auto()
    CREDIT_CARD = auto()
    IP_ADDRESS = auto()
    
    # Semi-structured PII
    DATE_OF_BIRTH = auto()
    ADDRESS = auto()
    ZIP_CODE = auto()
    
    # Unstructured PII (requires NER)
    PERSON_NAME = auto()
    ORGANIZATION = auto()
    
    # Financial
    BANK_ACCOUNT = auto()
    ROUTING_NUMBER = auto()
    
    # Medical
    MEDICAL_RECORD = auto()
    
    # Other
    PASSPORT = auto()
    DRIVERS_LICENSE = auto()
    
    @property
    def sensitivity(self) -> str:
        """Get sensitivity level for this PII type."""
        high_sensitivity = {
            PIIType.SSN, PIIType.CREDIT_CARD, PIIType.BANK_ACCOUNT,
            PIIType.MEDICAL_RECORD, PIIType.PASSPORT, PIIType.DRIVERS_LICENSE
        }
        medium_sensitivity = {
            PIIType.DATE_OF_BIRTH, PIIType.ADDRESS, PIIType.PHONE,
            PIIType.ROUTING_NUMBER
        }
        
        if self in high_sensitivity:
            return "high"
        elif self in medium_sensitivity:
            return "medium"
        return "low"


@dataclass(frozen=True)
class PIIMatch:
    """
    A detected PII instance.
    
    Attributes:
        pii_type: Type of PII detected
        text: The matched text
        start: Start position in original text
        end: End position in original text
        confidence: Detection confidence
        redacted: Redacted version of the text
    """
    pii_type: PIIType
    text: str
    start: int
    end: int
    confidence: float = 1.0
    redacted: str = "[REDACTED]"


@dataclass
class PIIDetectionResult:
    """
    Result of PII detection.
    
    Attributes:
        has_pii: Whether any PII was detected
        matches: List of PII matches
        redacted_text: Text with PII redacted
        pii_types: Set of PII types found
        high_sensitivity_count: Count of high-sensitivity PII
    """
    has_pii: bool = False
    matches: List[PIIMatch] = field(default_factory=list)
    redacted_text: str = ""
    
    @property
    def pii_types(self) -> FrozenSet[PIIType]:
        return frozenset(m.pii_type for m in self.matches)
    
    @property
    def high_sensitivity_count(self) -> int:
        return sum(1 for m in self.matches if m.pii_type.sensitivity == "high")


class RegexPIIDetector:
    """
    Regex-based PII detector for structured patterns.
    
    Provides high-precision detection for common PII formats.
    """
    
    # Compiled regex patterns
    PATTERNS: ClassVar[Dict[PIIType, Tuple[Pattern, str]]] = {}
    
    @classmethod
    def _init_patterns(cls):
        """Initialize regex patterns (called once)."""
        if cls.PATTERNS:
            return
        
        cls.PATTERNS = {
            # SSN: XXX-XX-XXXX or XXXXXXXXX
            PIIType.SSN: (
                re.compile(r'\b(?!000|666|9\d{2})\d{3}[-\s]?(?!00)\d{2}[-\s]?(?!0000)\d{4}\b'),
                "[SSN REDACTED]"
            ),
            
            # Email
            PIIType.EMAIL: (
                re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
                "[EMAIL REDACTED]"
            ),
            
            # Phone: Various US formats
            PIIType.PHONE: (
                re.compile(
                    r'\b(?:\+1[-.\s]?)?'  # Optional +1
                    r'(?:\(?\d{3}\)?[-.\s]?)?'  # Area code
                    r'\d{3}[-.\s]?\d{4}\b'  # Main number
                ),
                "[PHONE REDACTED]"
            ),
            
            # Credit Card: Major formats (Visa, MC, Amex, Discover)
            PIIType.CREDIT_CARD: (
                re.compile(
                    r'\b(?:'
                    r'4[0-9]{12}(?:[0-9]{3})?|'  # Visa
                    r'5[1-5][0-9]{14}|'  # MasterCard
                    r'3[47][0-9]{13}|'  # Amex
                    r'6(?:011|5[0-9]{2})[0-9]{12}'  # Discover
                    r')\b'
                ),
                "[CREDIT CARD REDACTED]"
            ),
            
            # IP Address (IPv4)
            PIIType.IP_ADDRESS: (
                re.compile(
                    r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}'
                    r'(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b'
                ),
                "[IP REDACTED]"
            ),
            
            # Date of Birth: Various formats
            PIIType.DATE_OF_BIRTH: (
                re.compile(
                    r'\b(?:dob|date\s+of\s+birth|born|birthday)[\s:]*'
                    r'(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})\b',
                    re.IGNORECASE
                ),
                "[DOB REDACTED]"
            ),
            
            # ZIP Code (US)
            PIIType.ZIP_CODE: (
                re.compile(r'\b\d{5}(?:-\d{4})?\b'),
                "[ZIP REDACTED]"
            ),
            
            # Bank Account (simple pattern)
            PIIType.BANK_ACCOUNT: (
                re.compile(
                    r'\b(?:account|acct)[\s#:]*\d{8,17}\b',
                    re.IGNORECASE
                ),
                "[ACCOUNT REDACTED]"
            ),
            
            # Routing Number (9 digits)
            PIIType.ROUTING_NUMBER: (
                re.compile(
                    r'\b(?:routing|aba|rti)[\s#:]*\d{9}\b',
                    re.IGNORECASE
                ),
                "[ROUTING REDACTED]"
            ),
            
            # Passport Number (various formats)
            PIIType.PASSPORT: (
                re.compile(
                    r'\b(?:passport)[\s#:]*[A-Z0-9]{6,9}\b',
                    re.IGNORECASE
                ),
                "[PASSPORT REDACTED]"
            ),
            
            # Driver's License (varies by state, generic pattern)
            PIIType.DRIVERS_LICENSE: (
                re.compile(
                    r'\b(?:driver.?s?\s*license|dl)[\s#:]*[A-Z0-9]{5,15}\b',
                    re.IGNORECASE
                ),
                "[DL REDACTED]"
            ),
        }
    
    def __init__(self):
        """Initialize detector."""
        self._init_patterns()
    
    def detect(self, text: str) -> List[PIIMatch]:
        """
        Detect PII in text using regex patterns.
        
        Args:
            text: Text to scan
            
        Returns:
            List of PIIMatch objects
        """
        matches: List[PIIMatch] = []
        
        for pii_type, (pattern, redaction) in self.PATTERNS.items():
            for match in pattern.finditer(text):
                # Validate match to reduce false positives
                if self._validate_match(pii_type, match.group()):
                    matches.append(PIIMatch(
                        pii_type=pii_type,
                        text=match.group(),
                        start=match.start(),
                        end=match.end(),
                        confidence=0.9,
                        redacted=redaction
                    ))
        
        return matches
    
    def _validate_match(self, pii_type: PIIType, text: str) -> bool:
        """Additional validation for matches."""
        if pii_type == PIIType.CREDIT_CARD:
            # Luhn algorithm check
            return self._luhn_check(text.replace(" ", "").replace("-", ""))
        
        if pii_type == PIIType.SSN:
            # Check for common invalid SSNs
            clean = text.replace("-", "").replace(" ", "")
            invalid_patterns = {"123456789", "111111111", "000000000"}
            return clean not in invalid_patterns
        
        return True
    
    def _luhn_check(self, card_number: str) -> bool:
        """Validate credit card using Luhn algorithm."""
        try:
            digits = [int(d) for d in card_number if d.isdigit()]
            if len(digits) < 13:
                return False
            
            checksum = 0
            for i, digit in enumerate(reversed(digits)):
                if i % 2 == 1:
                    digit *= 2
                    if digit > 9:
                        digit -= 9
                checksum += digit
            
            return checksum % 10 == 0
        except ValueError:
            return False


class NERPIIDetector:
    """
    NER-based PII detector for names and addresses.
    
    Uses spaCy for named entity recognition.
    """
    
    _instance: ClassVar[Optional["NERPIIDetector"]] = None
    _lock: ClassVar[threading.Lock] = threading.Lock()
    
    def __new__(cls, model_name: str = "en_core_web_sm") -> "NERPIIDetector":
        """Thread-safe singleton."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._model_name = model_name
                    instance._nlp = None
                    instance._initialized = False
                    cls._instance = instance
        return cls._instance
    
    def _ensure_initialized(self) -> bool:
        """Lazy load spaCy model."""
        if self._initialized:
            return self._nlp is not None
        
        with self._lock:
            if self._initialized:
                return self._nlp is not None
            
            try:
                import spacy
                self._nlp = spacy.load(self._model_name)
                self._initialized = True
                logger.info(f"Loaded spaCy model for PII detection: {self._model_name}")
                return True
            except Exception as e:
                logger.warning(f"spaCy not available for PII detection: {e}")
                self._initialized = True
                return False
    
    def detect(self, text: str) -> List[PIIMatch]:
        """Detect PII using NER."""
        if not self._ensure_initialized():
            return []
        
        matches: List[PIIMatch] = []
        
        try:
            doc = self._nlp(text)
            
            for ent in doc.ents:
                pii_type = None
                
                if ent.label_ == "PERSON":
                    pii_type = PIIType.PERSON_NAME
                elif ent.label_ == "ORG":
                    pii_type = PIIType.ORGANIZATION
                elif ent.label_ == "GPE" or ent.label_ == "LOC":
                    # Could indicate address component
                    pii_type = PIIType.ADDRESS
                
                if pii_type:
                    matches.append(PIIMatch(
                        pii_type=pii_type,
                        text=ent.text,
                        start=ent.start_char,
                        end=ent.end_char,
                        confidence=0.7,  # Lower confidence for NER
                        redacted=f"[{pii_type.name} REDACTED]"
                    ))
        
        except Exception as e:
            logger.error(f"NER PII detection failed: {e}")
        
        return matches


class PIIDetector:
    """
    Production PII detector combining multiple strategies.
    
    Features:
    - Regex detection for structured PII
    - NER detection for names/addresses (optional)
    - Configurable sensitivity levels
    - Text redaction
    
    Usage:
        detector = PIIDetector()
        result = detector.detect("My SSN is 123-45-6789")
        
        if result.has_pii:
            print(result.redacted_text)
    """
    
    def __init__(
        self,
        use_regex: bool = True,
        use_ner: bool = False,
        sensitivity: str = "medium"  # "low", "medium", "high"
    ):
        """
        Initialize PII detector.
        
        Args:
            use_regex: Use regex-based detection
            use_ner: Use NER-based detection
            sensitivity: Detection sensitivity level
        """
        self.sensitivity = sensitivity
        self.detectors: List[Any] = []
        
        if use_regex:
            self.detectors.append(RegexPIIDetector())
        
        if use_ner:
            self.detectors.append(NERPIIDetector())
        
        logger.info(f"PIIDetector initialized (sensitivity={sensitivity})")
    
    def detect(self, text: str) -> PIIDetectionResult:
        """
        Detect PII in text.
        
        Args:
            text: Text to scan
            
        Returns:
            PIIDetectionResult
        """
        if not text:
            return PIIDetectionResult(redacted_text="")
        
        all_matches: List[PIIMatch] = []
        
        for detector in self.detectors:
            matches = detector.detect(text)
            all_matches.extend(matches)
        
        # Filter by sensitivity
        filtered_matches = self._filter_by_sensitivity(all_matches)
        
        # Deduplicate overlapping matches
        unique_matches = self._deduplicate_matches(filtered_matches)
        
        # Generate redacted text
        redacted = self._redact_text(text, unique_matches)
        
        return PIIDetectionResult(
            has_pii=len(unique_matches) > 0,
            matches=unique_matches,
            redacted_text=redacted
        )
    
    def _filter_by_sensitivity(self, matches: List[PIIMatch]) -> List[PIIMatch]:
        """Filter matches by sensitivity level."""
        sensitivity_order = {"low": 0, "medium": 1, "high": 2}
        threshold = sensitivity_order.get(self.sensitivity, 1)
        
        return [
            m for m in matches
            if sensitivity_order.get(m.pii_type.sensitivity, 0) >= threshold
        ]
    
    def _deduplicate_matches(self, matches: List[PIIMatch]) -> List[PIIMatch]:
        """Remove overlapping matches, preferring higher confidence."""
        if not matches:
            return []
        
        # Sort by start position, then by confidence (descending)
        sorted_matches = sorted(matches, key=lambda m: (m.start, -m.confidence))
        
        unique: List[PIIMatch] = []
        last_end = -1
        
        for match in sorted_matches:
            if match.start >= last_end:
                unique.append(match)
                last_end = match.end
        
        return unique
    
    def _redact_text(self, text: str, matches: List[PIIMatch]) -> str:
        """Replace PII with redaction markers."""
        if not matches:
            return text
        
        # Sort by position (reverse to process from end)
        sorted_matches = sorted(matches, key=lambda m: m.start, reverse=True)
        
        redacted = text
        for match in sorted_matches:
            redacted = redacted[:match.start] + match.redacted + redacted[match.end:]
        
        return redacted
    
    def contains_pii(self, text: str) -> bool:
        """Quick check if text contains PII."""
        return self.detect(text).has_pii


# Convenience function
def detect_pii(text: str) -> PIIDetectionResult:
    """Detect PII using default detector."""
    return PIIDetector().detect(text)

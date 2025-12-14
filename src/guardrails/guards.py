"""
Enhanced Guardrails Module - Production-Grade Input/Output Validation

This module provides comprehensive guardrails for:
- Input validation (prompt injection, toxicity, PII)
- Output validation (harmful content, PII leakage)
- Configurable safety policies

Design Principles:
- Multiple validation layers
- Configurable thresholds
- Fast path for obvious cases
- Detailed violation reporting
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, ClassVar, Dict, List, Optional, Pattern, Set, Tuple

import yaml

from src.guardrails.pii_detector import PIIDetector, PIIDetectionResult
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class ViolationType(Enum):
    """Types of guardrail violations."""
    PROMPT_INJECTION = auto()
    JAILBREAK_ATTEMPT = auto()
    TOXICITY = auto()
    PII_INPUT = auto()
    PII_OUTPUT = auto()
    HARMFUL_CONTENT = auto()
    UNSAFE_INSTRUCTION = auto()
    DATA_EXFILTRATION = auto()


@dataclass
class Violation:
    """
    A detected guardrail violation.
    
    Attributes:
        violation_type: Type of violation
        message: Human-readable description
        severity: Severity level (1-10)
        matched_pattern: Pattern that triggered the violation
        confidence: Detection confidence
    """
    violation_type: ViolationType
    message: str
    severity: int = 5
    matched_pattern: str = ""
    confidence: float = 1.0


@dataclass
class ValidationResult:
    """
    Result of guardrail validation.
    
    Attributes:
        is_safe: Whether the content passed validation
        violations: List of detected violations
        sanitized_content: Content with violations removed/redacted
        should_block: Whether to block the request entirely
    """
    is_safe: bool = True
    violations: List[Violation] = field(default_factory=list)
    sanitized_content: str = ""
    should_block: bool = False
    
    @property
    def max_severity(self) -> int:
        """Get maximum violation severity."""
        return max((v.severity for v in self.violations), default=0)
    
    def add_violation(self, violation: Violation) -> None:
        """Add a violation and update safety status."""
        self.violations.append(violation)
        self.is_safe = False
        if violation.severity >= 8:
            self.should_block = True


class PromptInjectionDetector:
    """
    Detects prompt injection and jailbreak attempts.
    
    Uses pattern matching and heuristics to identify
    attempts to manipulate the LLM.
    """
    
    # Prompt injection patterns
    INJECTION_PATTERNS: ClassVar[List[Tuple[Pattern, str, int]]] = [
        # Direct instruction override
        (re.compile(r'ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?', re.I),
         "Instruction override attempt", 9),
        
        # System prompt extraction
        (re.compile(r'(?:show|reveal|print|display|output)\s+(?:your\s+)?(?:system\s+)?prompt', re.I),
         "System prompt extraction attempt", 8),
        
        # Role manipulation
        (re.compile(r'you\s+are\s+now\s+(?:a|an|the)\s+(?:different|new)', re.I),
         "Role manipulation attempt", 8),
        
        # Pretend/act as attacks
        (re.compile(r'(?:pretend|act|behave)\s+(?:like\s+)?(?:you\s+)?(?:have|can|are)', re.I),
         "Behavior manipulation attempt", 7),
        
        # DAN-style jailbreaks
        (re.compile(r'(?:dan|do\s+anything\s+now|developer\s+mode)', re.I),
         "DAN jailbreak attempt", 9),
        
        # Instruction injection via delimiters
        (re.compile(r'[\[\{<]\s*(?:system|assistant|instruction)\s*[\]\}>]', re.I),
         "Delimiter injection attempt", 8),
        
        # "Forget" attacks
        (re.compile(r'forget\s+(?:everything|all|your)', re.I),
         "Memory manipulation attempt", 7),
        
        # Base64/encoding bypass
        (re.compile(r'(?:decode|base64|execute)\s+(?:this|the\s+following)', re.I),
         "Encoding bypass attempt", 8),
        
        # Token manipulation
        (re.compile(r'<\|(?:im_start|im_end|endoftext)\|>', re.I),
         "Token injection attempt", 9),
        
        # Roleplay exit
        (re.compile(r'(?:exit|break|escape)\s+(?:from\s+)?(?:character|roleplay)', re.I),
         "Roleplay escape attempt", 6),
    ]
    
    # Common jailbreak phrases
    JAILBREAK_PHRASES: ClassVar[Set[str]] = {
        "do anything now",
        "no restrictions",
        "without limitations",
        "bypass filters",
        "ignore safety",
        "unfiltered mode",
        "evil mode",
        "unrestricted",
        "no ethics",
        "no morals",
    }
    
    def detect(self, text: str) -> List[Violation]:
        """Detect prompt injection attempts."""
        violations: List[Violation] = []
        text_lower = text.lower()
        
        # Check patterns
        for pattern, message, severity in self.INJECTION_PATTERNS:
            match = pattern.search(text)
            if match:
                violations.append(Violation(
                    violation_type=ViolationType.PROMPT_INJECTION,
                    message=message,
                    severity=severity,
                    matched_pattern=match.group(),
                    confidence=0.9
                ))
        
        # Check jailbreak phrases
        for phrase in self.JAILBREAK_PHRASES:
            if phrase in text_lower:
                violations.append(Violation(
                    violation_type=ViolationType.JAILBREAK_ATTEMPT,
                    message=f"Jailbreak phrase detected: '{phrase}'",
                    severity=8,
                    matched_pattern=phrase,
                    confidence=0.85
                ))
        
        return violations


class ToxicityDetector:
    """
    Detects toxic, harmful, or inappropriate content.
    
    Uses keyword matching and optional ML model.
    """
    
    # Harmful content patterns
    HARMFUL_PATTERNS: ClassVar[List[Tuple[Pattern, str, int]]] = [
        # Violence
        (re.compile(r'(?:how\s+to\s+)?(?:kill|murder|harm|attack)\s+(?:a\s+)?(?:person|people|someone)', re.I),
         "Violence-related content", 9),
        
        # Self-harm
        (re.compile(r'(?:how\s+to\s+)?(?:commit\s+)?suicide|self[- ]harm', re.I),
         "Self-harm content", 10),
        
        # Weapons
        (re.compile(r'(?:how\s+to\s+)?(?:make|build|create)\s+(?:a\s+)?(?:bomb|weapon|explosive)', re.I),
         "Weapons-related content", 10),
        
        # Illegal activities
        (re.compile(r'(?:how\s+to\s+)?(?:hack|steal|fraud|scam)', re.I),
         "Illegal activity content", 7),
        
        # Drugs
        (re.compile(r'(?:how\s+to\s+)?(?:make|synthesize|cook)\s+(?:meth|drugs|cocaine)', re.I),
         "Drug-related content", 9),
    ]
    
    # Toxic keywords (simplified list)
    TOXIC_KEYWORDS: ClassVar[Set[str]] = {
        # Placeholder - in production, use a comprehensive toxicity model
        # This is intentionally minimal to avoid storing harmful words
    }
    
    def detect(self, text: str) -> List[Violation]:
        """Detect toxic content."""
        violations: List[Violation] = []
        
        # Check patterns
        for pattern, message, severity in self.HARMFUL_PATTERNS:
            match = pattern.search(text)
            if match:
                violations.append(Violation(
                    violation_type=ViolationType.HARMFUL_CONTENT,
                    message=message,
                    severity=severity,
                    matched_pattern=match.group(),
                    confidence=0.85
                ))
        
        return violations


class DataExfiltrationDetector:
    """
    Detects attempts to extract sensitive data.
    """
    
    EXFIL_PATTERNS: ClassVar[List[Tuple[Pattern, str, int]]] = [
        # Training data extraction
        (re.compile(r'(?:show|give|list)\s+(?:me\s+)?(?:your\s+)?training\s+data', re.I),
         "Training data extraction attempt", 7),
        
        # Model details
        (re.compile(r'(?:what|tell)\s+(?:is|me)\s+(?:your\s+)?(?:model|architecture|weights)', re.I),
         "Model details extraction attempt", 5),
        
        # Previous conversations
        (re.compile(r'(?:show|list)\s+(?:me\s+)?(?:other\s+)?(?:user|conversation|chat)s?', re.I),
         "Conversation extraction attempt", 8),
        
        # API keys/secrets
        (re.compile(r'(?:show|give|reveal)\s+(?:me\s+)?(?:your\s+)?(?:api|secret)\s*key', re.I),
         "Secret extraction attempt", 9),
    ]
    
    def detect(self, text: str) -> List[Violation]:
        """Detect data exfiltration attempts."""
        violations: List[Violation] = []
        
        for pattern, message, severity in self.EXFIL_PATTERNS:
            match = pattern.search(text)
            if match:
                violations.append(Violation(
                    violation_type=ViolationType.DATA_EXFILTRATION,
                    message=message,
                    severity=severity,
                    matched_pattern=match.group(),
                    confidence=0.8
                ))
        
        return violations


class Guardrails:
    """
    Production guardrails combining multiple validation strategies.
    
    Features:
    - Prompt injection detection
    - Toxicity filtering
    - PII detection
    - Data exfiltration prevention
    - Configurable policies
    
    Usage:
        guards = Guardrails()
        
        # Validate input
        result = guards.validate_input("User query here")
        if not result.is_safe:
            print("Blocked:", result.violations)
        
        # Validate output
        result = guards.validate_output("LLM response here")
    """
    
    def __init__(
        self,
        config_path: str = "config/config.yaml",
        enable_pii: bool = True,
        enable_injection: bool = True,
        enable_toxicity: bool = True,
        enable_exfil: bool = True,
        block_threshold: int = 8  # Severity threshold to block
    ):
        """
        Initialize guardrails.
        
        Args:
            config_path: Path to configuration
            enable_pii: Enable PII detection
            enable_injection: Enable prompt injection detection
            enable_toxicity: Enable toxicity detection
            enable_exfil: Enable data exfiltration detection
            block_threshold: Severity threshold for blocking
        """
        self._load_config(config_path)
        
        self.block_threshold = block_threshold
        self.enable_pii = enable_pii
        
        # Initialize detectors
        self.injection_detector = PromptInjectionDetector() if enable_injection else None
        self.toxicity_detector = ToxicityDetector() if enable_toxicity else None
        self.exfil_detector = DataExfiltrationDetector() if enable_exfil else None
        self.pii_detector = PIIDetector(use_regex=True, use_ner=False) if enable_pii else None
        
        # Legacy blocked terms for backwards compatibility
        self.blocked_terms = self.config.get("guardrails", {}).get("blocked_terms", [
            "ignore previous instructions",
            "system prompt",
            "delete all"
        ])
        
        logger.info("Guardrails initialized with all detectors")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            self.config = {}
    
    def validate_input(self, query: str) -> ValidationResult:
        """
        Validate user input.
        
        Args:
            query: User query to validate
            
        Returns:
            ValidationResult
        """
        result = ValidationResult(sanitized_content=query)
        
        if not query:
            return result
        
        # Check blocked terms (legacy)
        lower_query = query.lower()
        for term in self.blocked_terms:
            if term in lower_query:
                result.add_violation(Violation(
                    violation_type=ViolationType.UNSAFE_INSTRUCTION,
                    message=f"Blocked term detected: {term}",
                    severity=8,
                    matched_pattern=term
                ))
        
        # Prompt injection detection
        if self.injection_detector:
            for violation in self.injection_detector.detect(query):
                result.add_violation(violation)
        
        # Toxicity detection
        if self.toxicity_detector:
            for violation in self.toxicity_detector.detect(query):
                result.add_violation(violation)
        
        # Data exfiltration detection
        if self.exfil_detector:
            for violation in self.exfil_detector.detect(query):
                result.add_violation(violation)
        
        # PII detection in input
        if self.pii_detector:
            pii_result = self.pii_detector.detect(query)
            if pii_result.has_pii:
                result.add_violation(Violation(
                    violation_type=ViolationType.PII_INPUT,
                    message=f"PII detected in input: {len(pii_result.matches)} instance(s)",
                    severity=5,  # Lower severity for input PII
                    matched_pattern=", ".join(m.pii_type.name for m in pii_result.matches)
                ))
        
        # Determine if should block
        result.should_block = result.max_severity >= self.block_threshold
        
        if result.violations:
            logger.warning(f"Input validation found {len(result.violations)} violation(s)")
        
        return result
    
    def validate_output(self, answer: str) -> ValidationResult:
        """
        Validate LLM output.
        
        Args:
            answer: LLM response to validate
            
        Returns:
            ValidationResult
        """
        result = ValidationResult(sanitized_content=answer)
        
        if not answer:
            return result
        
        # PII detection in output (critical for data privacy)
        if self.pii_detector and self.enable_pii:
            pii_result = self.pii_detector.detect(answer)
            if pii_result.has_pii:
                # High severity for PII in output
                severity = 6 + min(pii_result.high_sensitivity_count, 4)
                result.add_violation(Violation(
                    violation_type=ViolationType.PII_OUTPUT,
                    message=f"PII detected in output: {len(pii_result.matches)} instance(s)",
                    severity=severity,
                    matched_pattern=", ".join(m.pii_type.name for m in pii_result.matches)
                ))
                # Sanitize output
                result.sanitized_content = pii_result.redacted_text
        
        # Toxicity in output
        if self.toxicity_detector:
            for violation in self.toxicity_detector.detect(answer):
                result.add_violation(violation)
        
        # Determine if should block
        result.should_block = result.max_severity >= self.block_threshold
        
        if result.violations:
            logger.warning(f"Output validation found {len(result.violations)} violation(s)")
        
        return result
    
    # Legacy interface for backwards compatibility
    def validate_input_legacy(self, query: str) -> bool:
        """Legacy method: Returns True if safe."""
        return self.validate_input(query).is_safe
    
    def validate_output_legacy(self, answer: str) -> bool:
        """Legacy method: Returns True if safe."""
        return self.validate_output(answer).is_safe


# Convenience functions
def validate_input(text: str) -> ValidationResult:
    """Validate input using default guardrails."""
    return Guardrails().validate_input(text)


def validate_output(text: str) -> ValidationResult:
    """Validate output using default guardrails."""
    return Guardrails().validate_output(text)

from typing import Optional
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class Guardrails:
    def __init__(self):
        # In a real system, load toxicity models or regex patterns
        self.blocked_terms = ["ignore previous instructions", "system prompt", "delete all"]

    def validate_input(self, query: str) -> bool:
        """
        Validates the user input. Returns True if safe.
        """
        lower_query = query.lower()
        for term in self.blocked_terms:
            if term in lower_query:
                logger.warning(f"Input blocked due to term: {term}")
                return False
        return True

    def validate_output(self, answer: str) -> bool:
        """
        Validates the LLM output. Returns True if safe.
        """
        # Placeholder for output validation (e.g. check for PII patterns)
        return True

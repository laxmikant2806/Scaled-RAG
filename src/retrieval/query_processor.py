import re
import string
from typing import List, Dict
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class QueryProcessor:
    def __init__(self):
        # Could load specific NER models here if needed
        pass

    def normalize_query(self, query: str) -> str:
        """Cleans and normalizes the query string."""
        # Lowercase
        query = query.lower()
        # Remove punctuation
        query = query.translate(str.maketrans('', '', string.punctuation))
        # Remove extra whitespace
        query = " ".join(query.split())
        return query

    def extract_keywords(self, query: str) -> List[str]:
        """Simple keyword extraction (stopwords removal)."""
        # In prod, use NLTK/Spacy stopwords
        stopwords = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with'])
        words = self.normalize_query(query).split()
        keywords = [w for w in words if w not in stopwords]
        return keywords
    
    def process(self, query: str) -> Dict[str, any]:
        """Full processing pipeline."""
        return {
            "original_query": query,
            "normalized_query": self.normalize_query(query),
            "keywords": self.extract_keywords(query)
        }

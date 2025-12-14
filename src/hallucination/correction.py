from typing import List, Optional
from langchain_core.documents import Document
from src.generation.generator import Generator
from src.hallucination.checker import HallucinationChecker
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class CorrectionHandler:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.checker = HallucinationChecker(config_path)
        self.generator = Generator(config_path)

    def generate_with_correction(self, query: str, documents: List[Document], max_retries: int = 1) -> str:
        """
        Generates answer, checks faithfulness, and retries if needed.
        """
        # 1. First Generation
        answer = self.generator.generate(query, documents)
        
        # 2. Check Faithfulness
        is_faithful = self.checker.check_faithfulness(answer, documents)
        
        if is_faithful:
            return answer
            
        logger.warning("Answer detected as unfaithful. Attempting correction...")
        
        # 3. Correction Strategy: Filter non-relevant docs and retry
        # This is a simple CRAG-like correction (Corrective RAG)
        relevant_docs = self.checker.filter_relevant_docs(query, documents)
        
        if not relevant_docs:
            return "I could not find relevant information in the retrieved documents to answer your question truthfully."
            
        # Retry generation with filtered docs
        new_answer = self.generator.generate(query, relevant_docs)
        
        # Optionally check again
        if self.checker.check_faithfulness(new_answer, relevant_docs):
            return new_answer
        else:
            return "I had trouble generating a faithful answer based on the provided documents. Please verify with the sources."

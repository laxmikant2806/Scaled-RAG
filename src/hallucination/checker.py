from typing import List, Dict
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from src.generation.llm import LLMService
from src.generation.prompts import PromptTemplates
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class HallucinationChecker:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.llm_service = LLMService(config_path)
        self.llm = self.llm_service.get_llm()
        self.output_parser = StrOutputParser()

    def check_faithfulness(self, answer: str, documents: List[Document]) -> bool:
        """
        Checks if the answer is grounded in the documents.
        Returns True if faithful (yes), False otherwise.
        """
        if not documents:
            return False # Cannot be faithful to nothing? Or maybe True if answer is "I don't know"? 
            # Safest to say False if we expected context.
            
        doc_text = "\n".join([doc.page_content for doc in documents])
        prompt = PromptTemplates.get_hallucination_check_prompt()
        chain = prompt | self.llm | self.output_parser
        
        try:
            result = chain.invoke({
                "documents": doc_text,
                "generation": answer
            })
            cleaned_result = result.strip().lower()
            is_faithful = "yes" in cleaned_result
            logger.info(f"Faithfulness check: {cleaned_result} -> {is_faithful}")
            return is_faithful
        except Exception as e:
            logger.error(f"Faithfulness check failed: {e}")
            return True # Fail open or closed? Fail open (assume faithful) to avoid blocking app, or closed. 
            # For strict RAG, maybe fail closed. I'll fail open for UX but log error.

    def filter_relevant_docs(self, query: str, documents: List[Document]) -> List[Document]:
        """
        Filters documents to only keep those relevant to the query.
        """
        relevant_docs = []
        prompt = PromptTemplates.get_relevance_check_prompt()
        chain = prompt | self.llm | self.output_parser
        
        for doc in documents:
            try:
                result = chain.invoke({
                    "context": doc.page_content, 
                    "question": query
                })
                if "yes" in result.lower():
                    relevant_docs.append(doc)
            except Exception as e:
                logger.error(f"Relevance check failed for doc: {e}")
                
        logger.info(f"Filtered {len(documents)} -> {len(relevant_docs)} relevant docs.")
        return relevant_docs

from typing import List, Iterator, Union
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from src.generation.llm import LLMService
from src.generation.prompts import PromptTemplates
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class Generator:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.llm_service = LLMService(config_path)
        self.llm = self.llm_service.get_llm()
        self.prompt = PromptTemplates.get_qa_prompt()
        self.output_parser = StrOutputParser()
        self.chain = self.prompt | self.llm | self.output_parser

    def _format_context(self, documents: List[Document]) -> str:
        return "\n\n".join([doc.page_content for doc in documents])

    def generate(self, query: str, documents: List[Document]) -> str:
        """Generates a complete answer."""
        context = self._format_context(documents)
        logger.info("Generating answer...")
        
        try:
            return self.chain.invoke({
                "question": query,
                "context": context
            })
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return "I apologize, but I encountered an error while generating the response."

    def stream(self, query: str, documents: List[Document]) -> Iterator[str]:
        """Streams the answer token by token."""
        context = self._format_context(documents)
        logger.info("Streaming answer...")
        
        try:
            for chunk in self.chain.stream({
                "question": query,
                "context": context
            }):
                yield chunk
        except Exception as e:
            logger.error(f"Streaming failed: {e}")
            yield "Error during generation."

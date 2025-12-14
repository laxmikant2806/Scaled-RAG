import time
import yaml
from typing import Dict, Any
from src.retrieval.pipeline import RetrievalPipeline
from src.hallucination.correction import CorrectionHandler
from src.guardrails.guards import Guardrails
from src.utils.logger import setup_logger
from src.utils.cache import cached

logger = setup_logger(__name__)

class RAGPipeline:
    def __init__(self, config_path: str = "config/config.yaml"):
        # Load sub-pipelines
        self.retrieval_pipeline = RetrievalPipeline(config_path)
        self.correction_handler = CorrectionHandler(config_path)
        self.guards = Guardrails()
        
    def run(self, query: str) -> Dict[str, Any]:
        """
        Executes the full RAG pipeline:
        Guard -> Retrieve -> Rerank -> Generate + Correct -> Guard -> Output
        """
        start_time = time.time()
        logger.info(f"Pipeline started for query: {query}")
        
        # 1. Input Guardrails
        if not self.guards.validate_input(query):
            return {
                "answer": "I cannot answer this question due to safety guidelines.",
                "latency": time.time() - start_time
            }

        # 2. Retrieval
        retrieved_docs = self.retrieval_pipeline.retrieve(query)
        
        if not retrieved_docs:
            return {
                "answer": "I could not find any relevant information to answer your question.",
                "latency": time.time() - start_time
            }

        # 3. Generation with Self-Correction (CRAG)
        # This handles Generation -> Faithfulness Check -> Retry internally
        answer = self.correction_handler.generate_with_correction(query, retrieved_docs)
        
        # 4. Output Guardrails
        if not self.guards.validate_output(answer):
            return {
                "answer": "The generated answer was withheld due to safety policies.",
                "latency": time.time() - start_time
            }
            
        latency = time.time() - start_time
        logger.info(f"Pipeline finished in {latency:.2f}s")
        
        return {
            "answer": answer,
            "citations": [doc.metadata for doc in retrieved_docs],
            "latency": latency
        }

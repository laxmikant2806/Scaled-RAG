from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from ragas.embeddings import BaseRagasEmbeddings
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from src.generation.llm import LLMService
# Ragas requires Wrapping LLM or passing it to the evaluate function
# We will export the metrics list and provide a helper to get the LLM/Embeddings
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

# List of metrics to be used
CORE_METRICS = [
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
]

class RagasConfig:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.llm_service = LLMService(config_path)
        # Re-use the embedding model from indexing if possible, or new one
        # For evaluation, we need a LangChain compatible embedding class
        # HuggingFaceBgeEmbeddings is compatible.
        self.embeddings = HuggingFaceBgeEmbeddings(
            model_name="BAAI/bge-large-en-v1.5",
            model_kwargs={'device': 'cpu'}, # Use CPU for eval robustness
            encode_kwargs={'normalize_embeddings': True}
        )
            
    def get_eval_llm(self):
        return self.llm_service.get_llm()
        
    def get_eval_embeddings(self):
        return self.embeddings

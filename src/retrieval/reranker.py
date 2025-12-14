from typing import List
from sentence_transformers import CrossEncoder
import yaml
from langchain_core.documents import Document
from src.utils.logger import setup_logger
import torch

logger = setup_logger(__name__)

class Reranker:
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        model_name = self.config["retrieval"].get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-12-v2")
        device = self.config["indexing"].get("device", "cpu")
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
            
        logger.info(f"Loading Reranker model: {model_name} on {device}")
        self.model = CrossEncoder(model_name, device=device)
        self.top_k = self.config["retrieval"].get("rerank_top_k", 5)

    def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        if not documents:
            return []
            
        logger.info(f"Reranking {len(documents)} documents for query: {query}")
        
        # Prepare pairs [query, doc_text]
        pairs = [[query, doc.page_content] for doc in documents]
        
        # Predict scores
        scores = self.model.predict(pairs)
        
        # Attach scores to documents for debugging/thresholding
        for doc, score in zip(documents, scores):
            doc.metadata["relevance_score"] = float(score)
            
        # Sort by score descending
        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        
        sorted_docs = [documents[i] for i in sorted_indices]
        
        # Return top K
        return sorted_docs[:self.top_k]

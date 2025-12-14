from typing import List
import yaml
from langchain_core.documents import Document
from src.retrieval.query_processor import QueryProcessor
from src.retrieval.search import Searcher
from src.indexing.embedder import Embedder
from src.retrieval.reranker import Reranker
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class RetrievalPipeline:
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.query_processor = QueryProcessor()
        self.embedder = Embedder(config_path)
        self.searcher = Searcher(config_path)
        self.reranker = Reranker(config_path)
        
        self.top_k = self.config["retrieval"].get("top_k", 10)

    def retrieve(self, query: str) -> List[Document]:
        """
        End-to-end retrieval flow:
        Query -> Normalize -> Embed -> Vector Search -> Rerank
        """
        logger.info(f"Processing query: {query}")
        
        # 1. Process Query
        processed = self.query_processor.process(query)
        normalized_query = processed["normalized_query"]
        
        # 2. Embed Query
        query_vector = self.embedder.embed_query(normalized_query)
        
        # 3. Dense Search
        initial_docs = self.searcher.search(query_vector, limit=self.top_k)
        
        # 4. Rerank
        # Rerank uses the original (or normalized) query text + doc text
        reranked_docs = self.reranker.rerank(normalized_query, initial_docs)
        
        logger.info(f"Final retrieved docs: {len(reranked_docs)}")
        return reranked_docs

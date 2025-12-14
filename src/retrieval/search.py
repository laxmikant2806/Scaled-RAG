from typing import List, Dict, Any
from langchain_core.documents import Document
from src.indexing.vector_store import VectorStore
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class Searcher:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.vector_store = VectorStore(config_path)

    def search(self, query_vector: List[float], limit: int = 10) -> List[Document]:
        """
        Executes search using VectorStore and converts results to Documents.
        
        Args:
            query_vector: Embedding of the query.
            limit: Number of results to return.
            
        Returns:
            List[Document]: Retrieved documents.
        """
        results = self.vector_store.search(query_vector, limit=limit)
        
        documents = []
        for point in results:
            # Qdrant client returns ScoredPoint objects
            if hasattr(point, 'payload') and point.payload:
                content = point.payload.get("page_content", "")
                metadata = point.payload.copy()
                del metadata["page_content"]
                
                # Add score to metadata
                metadata["score"] = point.score
                
                doc = Document(page_content=content, metadata=metadata)
                documents.append(doc)
            else:
                logger.warning(f"Point {point.id} has no payload.")
                
        logger.info(f"Retrieved {len(documents)} documents.")
        return documents

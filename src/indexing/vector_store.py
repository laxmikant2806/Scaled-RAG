from typing import List, Dict, Any, Optional
import yaml
from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_core.documents import Document
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class VectorStore:
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.collection_name = self.config["indexing"]["collection_name"]
        # Use local disk-based Qdrant to avoid Docker dependency on Windows
        self.client = QdrantClient(path="data/qdrant_db")
        
    def ensure_collection(self, vector_size: int = 1024):
        """Creates collection if it doesn't exist."""
        try:
            self.client.get_collection(self.collection_name)
            logger.info(f"Collection {self.collection_name} exists.")
        except Exception:
            logger.info(f"Creating collection {self.collection_name} with dim {vector_size}")
            # Use Cosine distance for BGE embeddings
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE
                )
            )

    def upsert_documents(self, documents: List[Document], embeddings: List[List[float]]):
        """Upserts documents with their embeddings."""
        points = []
        for i, (doc, emb) in enumerate(zip(documents, embeddings)):
            # Create a deterministic ID or use UUID. 
            # Simple hash for now or UUID.
            import uuid
            point_id = str(uuid.uuid4())
            
            payload = doc.metadata.copy()
            payload["page_content"] = doc.page_content
            
            points.append(models.PointStruct(
                id=point_id,
                vector=emb,
                payload=payload
            ))
            
        # Batch upsert
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
        logger.info(f"Upserted {len(points)} points to {self.collection_name}")

    def search(self, query_vector: List[float], limit: int = 10) -> List[Dict]:
        """Performs dense vector search."""
        search_result = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=limit
        )
        return search_result

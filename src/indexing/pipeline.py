import os
import yaml
from src.indexing.loader import DocumentLoader
from src.indexing.chunker import SemanticChunker
from src.indexing.embedder import Embedder
from src.indexing.vector_store import VectorStore
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class IndexingPipeline:
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        self.data_dir = self.config["paths"]["data_dir"]
        self.loader = DocumentLoader(self.data_dir)
        self.embedder = Embedder(config_path)
        self.chunker = SemanticChunker(
            embedder=self.embedder,
            initial_chunk_size=self.config["indexing"].get("chunk_size", 512)
        )
        self.vector_store = VectorStore(config_path)

    def run(self):
        logger.info("Starting Indexing Pipeline...")
        
        # 1. Load Documents
        docs = self.loader.load_directory()
        if not docs:
            logger.warning("No documents found. Exiting pipeline.")
            return

        # 2. Split Documents
        logger.info("Chunking documents...")
        chunks = self.chunker.split_documents(docs)
        if not chunks:
            logger.warning("No chunks created.")
            return

        # 3. Embed Documents
        # Getting the dimension from the first embedding to ensure collection is correct
        logger.info("Generating embeddings...")
        texts = [chunk.page_content for chunk in chunks]
        embeddings = self.embedder.embed_documents(texts)
        
        if not embeddings:
            logger.error("Failed to generate embeddings.")
            return
            
        dim = len(embeddings[0])
        
        # 4. Store in Vector DB
        logger.info(f"Upserting to Vector Store (dim={dim})...")
        self.vector_store.ensure_collection(vector_size=dim)
        self.vector_store.upsert_documents(chunks, embeddings)
        
        logger.info("Indexing Pipeline Completed Successfully.")

if __name__ == "__main__":
    pipeline = IndexingPipeline()
    pipeline.run()

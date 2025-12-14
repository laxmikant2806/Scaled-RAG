from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from src.utils.logger import setup_logger
import yaml
import torch

logger = setup_logger(__name__)

class Embedder:
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        model_name = self.config["indexing"]["embedding_model"]
        device = self.config["indexing"].get("device", "cpu")
        
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available. Falling back to CPU.")
            device = "cpu"

        logger.info(f"Initializing embedding model: {model_name} on {device}")
        
        encode_kwargs = {'normalize_embeddings': True} # BGE recommends this
        
        self.embeddings = HuggingFaceBgeEmbeddings(
            model_name=model_name,
            model_kwargs={'device': device},
            encode_kwargs=encode_kwargs
        )

    def get_embeddings(self):
        return self.embeddings

    def embed_documents(self, texts):
        return self.embeddings.embed_documents(texts)
    
    def embed_query(self, text):
        return self.embeddings.embed_query(text)

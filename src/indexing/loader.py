from typing import List, Dict, Any, Optional
import os
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredHTMLLoader,
    TextLoader,
    DirectoryLoader
)
from langchain_core.documents import Document
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class DocumentLoader:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.supported_extensions = {
            ".pdf": PyPDFLoader,
            ".html": UnstructuredHTMLLoader,
            ".txt": TextLoader,
            ".md": TextLoader
        }

    def load_file(self, file_path: str) -> List[Document]:
        """Loads a single file based on extension."""
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self.supported_extensions:
            logger.warning(f"Unsupported file type: {ext} for file {file_path}")
            return []

        try:
            loader_cls = self.supported_extensions[ext]
            # Special handling for different loader init signatures if needed
            loader = loader_cls(file_path)
            docs = loader.load()
            logger.info(f"Loaded {len(docs)} documents from {file_path}")
            return docs
        except Exception as e:
            logger.error(f"Error loading {file_path}: {str(e)}")
            return []

    def load_directory(self, recursive: bool = True) -> List[Document]:
        """Loads all supported files from the data directory."""
        all_docs = []
        if not os.path.exists(self.data_dir):
            logger.error(f"Data directory {self.data_dir} does not exist.")
            return []

        for root, _, files in os.walk(self.data_dir):
            for file in files:
                file_path = os.path.join(root, file)
                all_docs.extend(self.load_file(file_path))
                
            if not recursive:
                break
                
        logger.info(f"Total documents loaded: {len(all_docs)}")
        return all_docs

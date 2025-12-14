from typing import List, Optional
import re
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.indexing.embedder import Embedder
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class SemanticChunker:
    def __init__(
        self, 
        embedder: Embedder, 
        initial_chunk_size: int = 50,  # Characters mainly for initial split
        max_chunk_size: int = 1000, 
        breakpoint_percentile_threshold: float = 90.0
    ):
        self.embedder = embedder
        self.max_chunk_size = max_chunk_size
        self.breakpoint_percentile_threshold = breakpoint_percentile_threshold
        # Fallback splitter
        self.base_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_size,
            chunk_overlap=50
        )

    def _split_into_sentences(self, text: str) -> List[str]:
        # Simple regex for sentence splitting. 
        # For production, spacy is recommended but this avoids heavy deps.
        sentence_endings = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s')
        return sentence_endings.split(text)

    def _combine_sentences(self, sentences: List[str], buffer_size: int = 1) -> List[dict]:
        # Create sliding window combinations for fuller context
        # But for simple semantic chunking, we often just embed individual sentences
        # Let's keep it simple: embed individual sentences. 
        # Ref: https://github.com/FullStackRetrieval-com/RetrievalTutorials/blob/main/5_Levels_Of_Text_Splitting.ipynb
        
        combined_sentences = []
        for i in range(len(sentences)):
            combined_sentence = ""
            # Window previous
            for j in range(i - buffer_size, i):
                if j >= 0:
                    combined_sentence += sentences[j] + " "
            combined_sentence += sentences[i]
            # Window next
            for j in range(i + 1, i + 1 + buffer_size):
                if j < len(sentences):
                    combined_sentence += " " + sentences[j]
            
            combined_sentences.append({
                "sentence": sentences[i], 
                "combined_sentence": combined_sentence,
                "index": i
            })
        return combined_sentences

    def split_documents(self, documents: List[Document]) -> List[Document]:
        final_docs = []
        for doc in documents:
            chunks = self.split_text(doc.page_content)
            for chunk_content in chunks:
                new_doc = Document(page_content=chunk_content, metadata=doc.metadata.copy())
                final_docs.append(new_doc)
        logger.info(f"Split {len(documents)} docs into {len(final_docs)} chunks.")
        return final_docs

    def split_text(self, text: str) -> List[str]:
        sentences = self._split_into_sentences(text)
        if len(sentences) <= 1:
            return self.base_splitter.split_text(text)

        # Embed sentences (using the combined buffer for context if wanted, but simpler to just embed the sentence)
        # Using the actual sentence for embedding is more precise for "breakpoint" detection
        embeddings = self.embedder.embed_documents(sentences)
        
        if len(embeddings) < 2:
             return self.base_splitter.split_text(text)

        # Calculate cosine distances
        distances = []
        for i in range(len(embeddings) - 1):
            # Cosine similarity
            sim = np.dot(embeddings[i], embeddings[i+1]) / (np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i+1]))
            dist = 1 - sim
            distances.append(dist)

        # Determine threshold
        check_dist = distances.copy()
        
        # We want to split where distance is HIGH (similarity is LOW).
        # Any distance above the Xth percentile is a breakpoint.
        if not check_dist:
             return self.base_splitter.split_text(text)
             
        breakpoint_distance_threshold = np.percentile(check_dist, self.breakpoint_percentile_threshold)

        indices_above_thresh = [i for i, x in enumerate(distances) if x > breakpoint_distance_threshold]
        
        chunks = []
        start_index = 0
        
        for index in indices_above_thresh:
            # Split after this sentence
            end_index = index + 1
            chunk = " ".join(sentences[start_index:end_index])
            chunks.append(chunk)
            start_index = end_index
            
        if start_index < len(sentences):
            chunk = " ".join(sentences[start_index:])
            chunks.append(chunk)

        # Post-processing: Ensure no chunk is massively too large despite semantic split
        final_chunks = []
        for chunk in chunks:
            if len(chunk) > self.max_chunk_size:
                sub_chunks = self.base_splitter.split_text(chunk)
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(chunk)
                
        return final_chunks

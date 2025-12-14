"""
Streaming Module - Production-Grade Token Streaming

This module provides async token streaming for real-time UX:
- Server-Sent Events (SSE) streaming
- FastAPI integration
- Backpressure handling
- Error recovery

Design Principles:
- Async-first design
- Graceful error handling
- Memory-efficient streaming
- Observable with metrics
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Union,
)

import yaml

from src.generation.llm import LLMService
from src.generation.prompts import PromptTemplates
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class StreamChunk:
    """
    A single streaming chunk.
    
    Attributes:
        content: The token/text content
        chunk_type: Type of chunk (token, metadata, error, done)
        metadata: Additional metadata
        timestamp: Chunk timestamp
    """
    content: str
    chunk_type: str = "token"  # token, metadata, error, done
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    
    def to_sse(self) -> str:
        """Convert to Server-Sent Event format."""
        data = {
            "content": self.content,
            "type": self.chunk_type,
            "metadata": self.metadata,
            "timestamp": self.timestamp
        }
        return f"data: {json.dumps(data)}\n\n"
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps({
            "content": self.content,
            "type": self.chunk_type,
            "metadata": self.metadata,
            "timestamp": self.timestamp
        })


@dataclass
class StreamMetrics:
    """Metrics for streaming performance."""
    total_tokens: int = 0
    start_time: float = field(default_factory=time.time)
    first_token_time: Optional[float] = None
    end_time: Optional[float] = None
    
    @property
    def time_to_first_token(self) -> Optional[float]:
        """Time to first token in seconds."""
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.start_time
    
    @property
    def total_duration(self) -> Optional[float]:
        """Total streaming duration in seconds."""
        if self.end_time is None:
            return None
        return self.end_time - self.start_time
    
    @property
    def tokens_per_second(self) -> Optional[float]:
        """Token generation rate."""
        if self.total_duration is None or self.total_duration == 0:
            return None
        return self.total_tokens / self.total_duration


class StreamingGenerator:
    """
    Production streaming generator with async support.
    
    Features:
    - Sync and async streaming
    - SSE format output
    - Metrics collection
    - Error recovery
    
    Usage:
        streamer = StreamingGenerator()
        
        # Sync streaming
        for chunk in streamer.stream(query, documents):
            print(chunk.content, end="", flush=True)
        
        # Async streaming
        async for chunk in streamer.stream_async(query, documents):
            await websocket.send(chunk.to_sse())
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize streaming generator."""
        self._load_config(config_path)
        
        self.llm_service = LLMService(config_path)
        self.llm = self.llm_service.get_llm()
        self.prompt = PromptTemplates.get_qa_prompt()
        
        logger.info("StreamingGenerator initialized")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            self.config = {}
    
    def _format_context(self, documents: List[Any]) -> str:
        """Format documents into context string."""
        return "\n\n".join([
            doc.page_content if hasattr(doc, 'page_content') else str(doc)
            for doc in documents
        ])
    
    def stream(
        self,
        query: str,
        documents: List[Any],
        include_metadata: bool = False
    ) -> Iterator[StreamChunk]:
        """
        Stream response tokens.
        
        Args:
            query: User query
            documents: Retrieved documents
            include_metadata: Include metadata chunks
            
        Yields:
            StreamChunk objects
        """
        metrics = StreamMetrics()
        context = self._format_context(documents)
        
        # Create chain
        chain = self.prompt | self.llm
        
        try:
            # Stream tokens
            for chunk in chain.stream({
                "question": query,
                "context": context
            }):
                # Record first token time
                if metrics.first_token_time is None:
                    metrics.first_token_time = time.time()
                
                # Extract content
                content = ""
                if hasattr(chunk, 'content'):
                    content = chunk.content
                elif isinstance(chunk, str):
                    content = chunk
                
                if content:
                    metrics.total_tokens += 1
                    yield StreamChunk(content=content, chunk_type="token")
            
            # Done
            metrics.end_time = time.time()
            
            if include_metadata:
                yield StreamChunk(
                    content="",
                    chunk_type="done",
                    metadata={
                        "total_tokens": metrics.total_tokens,
                        "ttft": metrics.time_to_first_token,
                        "duration": metrics.total_duration,
                        "tps": metrics.tokens_per_second
                    }
                )
            else:
                yield StreamChunk(content="", chunk_type="done")
                
        except Exception as e:
            logger.error(f"Streaming failed: {e}")
            yield StreamChunk(
                content=str(e),
                chunk_type="error",
                metadata={"error_type": type(e).__name__}
            )
    
    async def stream_async(
        self,
        query: str,
        documents: List[Any],
        include_metadata: bool = False
    ) -> AsyncGenerator[StreamChunk, None]:
        """
        Async stream response tokens.
        
        Args:
            query: User query
            documents: Retrieved documents
            include_metadata: Include metadata chunks
            
        Yields:
            StreamChunk objects
        """
        metrics = StreamMetrics()
        context = self._format_context(documents)
        
        # Create chain
        chain = self.prompt | self.llm
        
        try:
            # Use astream for async streaming
            async for chunk in chain.astream({
                "question": query,
                "context": context
            }):
                # Record first token time
                if metrics.first_token_time is None:
                    metrics.first_token_time = time.time()
                
                # Extract content
                content = ""
                if hasattr(chunk, 'content'):
                    content = chunk.content
                elif isinstance(chunk, str):
                    content = chunk
                
                if content:
                    metrics.total_tokens += 1
                    yield StreamChunk(content=content, chunk_type="token")
            
            # Done
            metrics.end_time = time.time()
            
            if include_metadata:
                yield StreamChunk(
                    content="",
                    chunk_type="done",
                    metadata={
                        "total_tokens": metrics.total_tokens,
                        "ttft": metrics.time_to_first_token,
                        "duration": metrics.total_duration,
                        "tps": metrics.tokens_per_second
                    }
                )
            else:
                yield StreamChunk(content="", chunk_type="done")
                
        except Exception as e:
            logger.error(f"Async streaming failed: {e}")
            yield StreamChunk(
                content=str(e),
                chunk_type="error",
                metadata={"error_type": type(e).__name__}
            )
    
    def stream_to_sse(
        self,
        query: str,
        documents: List[Any]
    ) -> Iterator[str]:
        """
        Stream as Server-Sent Events format.
        
        Args:
            query: User query
            documents: Retrieved documents
            
        Yields:
            SSE formatted strings
        """
        for chunk in self.stream(query, documents, include_metadata=True):
            yield chunk.to_sse()
    
    async def stream_to_sse_async(
        self,
        query: str,
        documents: List[Any]
    ) -> AsyncGenerator[str, None]:
        """
        Async stream as Server-Sent Events format.
        
        Args:
            query: User query
            documents: Retrieved documents
            
        Yields:
            SSE formatted strings
        """
        async for chunk in self.stream_async(query, documents, include_metadata=True):
            yield chunk.to_sse()


# FastAPI integration helper
def create_sse_response(query: str, documents: List[Any]):
    """
    Create a FastAPI StreamingResponse for SSE.
    
    Usage:
        @app.get("/stream")
        async def stream_endpoint(query: str):
            docs = await retrieve(query)
            return create_sse_response(query, docs)
    """
    try:
        from fastapi.responses import StreamingResponse
        
        streamer = StreamingGenerator()
        
        return StreamingResponse(
            streamer.stream_to_sse(query, documents),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    except ImportError:
        raise RuntimeError("FastAPI not installed. Install with: pip install fastapi")


# Convenience function
def stream_answer(query: str, documents: List[Any]) -> Iterator[str]:
    """Stream answer text tokens."""
    for chunk in StreamingGenerator().stream(query, documents):
        if chunk.chunk_type == "token":
            yield chunk.content

"""
FastAPI Application - Production RAG API

Provides REST API endpoints for the RAG system with:
- Query endpoint (sync and streaming)
- Batch processing
- Health checks
- Metrics export
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, PlainTextResponse
from pydantic import BaseModel, Field

from src.pipeline.rag_pipeline import RAGPipeline
from src.generation.batch_processor import RAGBatchProcessor
from src.utils.metrics_collector import get_metrics
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


# Request/Response Models
class QueryRequest(BaseModel):
    """Query request model."""
    query: str = Field(..., min_length=1, max_length=2000)
    use_cache: bool = True
    stream: bool = False


class QueryResponse(BaseModel):
    """Query response model."""
    answer: str
    citations: List[Dict[str, Any]] = []
    latency: float
    document_count: int = 0
    cached: bool = False


class BatchQueryRequest(BaseModel):
    """Batch query request model."""
    queries: List[str] = Field(..., min_items=1, max_items=100)
    max_concurrency: int = Field(default=10, ge=1, le=50)


class BatchQueryResponse(BaseModel):
    """Batch query response model."""
    results: List[Dict[str, Any]]
    total_time: float
    success_count: int
    failure_count: int
    throughput: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    uptime: float


# Global pipeline instance
pipeline: Optional[RAGPipeline] = None
start_time: float = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global pipeline, start_time
    
    logger.info("Starting RAG API...")
    start_time = time.time()
    
    # Initialize pipeline
    try:
        pipeline = RAGPipeline()
        logger.info("RAG Pipeline initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        raise
    
    yield
    
    # Cleanup
    logger.info("Shutting down RAG API...")


# Create FastAPI app
app = FastAPI(
    title="Production RAG API",
    description="A production-grade Retrieval Augmented Generation API",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Production RAG API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "query": "POST /query - Submit a query for RAG inference",
            "stream": "GET /query/stream?query=... - Stream response tokens",
            "batch": "POST /batch - Process multiple queries",
            "health": "GET /health - Health check",
            "metrics": "GET /metrics - Prometheus metrics",
            "docs": "GET /docs - Interactive API documentation (Swagger UI)",
            "redoc": "GET /redoc - API documentation (ReDoc)"
        },
        "usage_example": {
            "curl": 'curl -X POST "http://127.0.0.1:8000/query" -H "Content-Type: application/json" -d \'{"query": "What is deep learning?"}\''
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        uptime=time.time() - start_time
    )


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Process a single query.
    
    Args:
        request: Query request with query string and options
        
    Returns:
        QueryResponse with answer and metadata
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    try:
        if request.stream:
            # Return streaming response
            return StreamingResponse(
                stream_response(request.query),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                }
            )
        
        # Sync response
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: pipeline.run(request.query, use_cache=request.use_cache)
        )
        
        return QueryResponse(
            answer=result["answer"],
            citations=result.get("citations", []),
            latency=result["latency"],
            document_count=result.get("document_count", 0),
            cached=result.get("cached", False)
        )
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/query/stream")
async def stream_endpoint(query: str = Query(..., min_length=1)):
    """
    Stream a query response.
    
    Args:
        query: Query string
        
    Returns:
        SSE stream of response tokens
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    return StreamingResponse(
        stream_response(query),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


async def stream_response(query: str):
    """Generate SSE stream for query."""
    import json
    
    try:
        async for token in pipeline.stream_async(query):
            data = json.dumps({"content": token, "type": "token"})
            yield f"data: {data}\n\n"
        
        # Done event
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
        
    except Exception as e:
        error_data = json.dumps({"type": "error", "content": str(e)})
        yield f"data: {error_data}\n\n"


@app.post("/batch", response_model=BatchQueryResponse)
async def batch_endpoint(request: BatchQueryRequest):
    """
    Process multiple queries in batch.
    
    Args:
        request: Batch request with queries and options
        
    Returns:
        BatchQueryResponse with all results
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    try:
        batch_processor = RAGBatchProcessor(
            max_concurrency=request.max_concurrency
        )
        
        result = await batch_processor.process_queries(request.queries)
        
        return BatchQueryResponse(
            results=[
                {
                    "query": item.input_data,
                    "result": item.result,
                    "error": item.error,
                    "success": item.is_success
                }
                for item in result.items
            ],
            total_time=result.total_time,
            success_count=result.success_count,
            failure_count=result.failure_count,
            throughput=result.throughput
        )
        
    except Exception as e:
        logger.error(f"Batch processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def metrics_endpoint():
    """
    Export metrics in Prometheus format.
    
    Returns:
        Prometheus-formatted metrics
    """
    metrics = get_metrics()
    return PlainTextResponse(
        content=metrics.to_prometheus(),
        media_type="text/plain"
    )


@app.get("/metrics/json")
async def metrics_json_endpoint():
    """
    Export metrics in JSON format.
    
    Returns:
        JSON metrics report
    """
    return get_metrics().get_report()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

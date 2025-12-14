# Production RAG System

A battle-tested, production-grade **Retrieval-Augmented Generation** system built for real-world deployment. This isn't another toy RAG tutorial—it's a complete solution with hybrid search, multi-hop reasoning, hallucination detection, and enterprise-ready guardrails.

> **Quick Start:** `python main.py ask "What is deep learning?"` or hit the API at `http://localhost:8000/docs`

---

## Why This Project?

Most RAG implementations stop at "embed → retrieve → generate". That's fine for demos, but production systems need much more:

- **What if BM25 catches keywords that embeddings miss?** → Hybrid search with RRF fusion
- **What if the answer requires info from multiple docs?** → Multi-hop retrieval with query decomposition  
- **What if the LLM hallucinates?** → Faithfulness checking + CRAG-style correction
- **What if users try prompt injection?** → Comprehensive guardrails
- **What about latency at scale?** → Caching, streaming, batch inference

This system addresses all of these. It's the RAG architecture I wish existed when I started.

---

## ✨ Features at a Glance

| Category | What's Implemented |
|----------|-------------------|
| **Retrieval** | Hybrid search (Dense + BM25 + RRF), Multi-hop reasoning, Cross-encoder reranking |
| **Intelligence** | Query classification, Entity extraction, Complexity scoring |
| **Safety** | PII detection, Prompt injection blocking, Toxicity filtering |
| **Generation** | Token streaming, Hallucination detection, CRAG correction |
| **Performance** | Redis caching, Batch inference, Async processing |
| **Ops** | Prometheus metrics, Structured logging, Docker deployment |

---

##  Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER QUERY                                      │
└─────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  INPUT GUARDRAILS                                                            │
│  ├── Prompt Injection Detection                                              │
│  ├── Toxicity Check                                                          │
│  └── PII Redaction                                                           │
└─────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  QUERY PROCESSING                                                            │
│  ├── Normalization (contractions, unicode, case)                             │
│  ├── Classification (factual, comparative, procedural, etc.)                 │
│  ├── Entity Extraction (NER + regex for tech terms)                          │
│  └── Complexity Scoring → Route to single-hop or multi-hop                   │
└─────────────────────────────────────────────────────────────────────────────┘
                                     │
                    ┌────────────────┴────────────────┐
                    ▼                                 ▼
          ┌─────────────────┐               ┌─────────────────┐
          │  DENSE SEARCH   │               │  SPARSE SEARCH  │
          │  (Qdrant)       │               │  (BM25)         │
          └────────┬────────┘               └────────┬────────┘
                   │                                  │
                   └──────────────┬───────────────────┘
                                  ▼
                    ┌─────────────────────────┐
                    │  RRF FUSION             │
                    │  Reciprocal Rank Fusion │
                    └────────────┬────────────┘
                                 ▼
                    ┌─────────────────────────┐
                    │  CROSS-ENCODER RERANK   │
                    │  ms-marco-MiniLM        │
                    └────────────┬────────────┘
                                 │
                    ┌────────────┴──────────────┐
                    │  (If complex query)       │
                    ▼                           │
          ┌─────────────────┐                   │
          │  MULTI-HOP      │                   │
          │  RETRIEVAL      │◄──────────────────┘
          │  ├── Decompose  │
          │  ├── Iterate    │
          │  └── Synthesize │
          └────────┬────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  GENERATION + CORRECTION                                                     │
│  ├── Generate Answer (Groq LLaMA / OpenAI / vLLM)                           │
│  ├── Faithfulness Check (is answer grounded in docs?)                       │
│  └── CRAG Correction (retry with filtered docs if unfaithful)               │
└─────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  OUTPUT GUARDRAILS                                                           │
│  └── PII Leakage Prevention                                                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
                              FINAL RESPONSE
```

---

##  Quick Start

### Prerequisites

- Python 3.10+
- [Groq API Key](https://console.groq.com/) (free tier works great)

### Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/production-rag.git
cd production-rag

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set your API key
echo "GROQ_API_KEY=your_key_here" > .env
```

### Index Your Documents

```bash
# Put your PDFs/text files in the data/ folder, then:
python main.py index
```

### Ask Questions

```bash
# CLI
python main.py ask "What are the key differences between BERT and GPT?"

# Or start the API
uvicorn src.api.main:app --reload
# Then visit http://localhost:8000/docs
```

---

##  API Reference

Once the server is running, interactive docs are at `http://localhost:8000/docs`

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | API info |
| `POST` | `/query` | Submit a query |
| `GET` | `/query/stream?query=...` | Streaming response |
| `POST` | `/batch` | Process multiple queries |
| `GET` | `/health` | Health check |
| `GET` | `/metrics` | Prometheus metrics |

### Example: Query with Streaming

```bash
curl -N "http://localhost:8000/query/stream?query=Explain%20transformers"
```

### Example: Batch Processing

```bash
curl -X POST "http://localhost:8000/batch" \
  -H "Content-Type: application/json" \
  -d '{"queries": ["What is RAG?", "How does BERT work?"], "max_concurrency": 5}'
```

---



---

##  How the Smart Bits Work

### Hybrid Search (Why not just embeddings?)

Embeddings are great at semantic similarity but can miss exact keyword matches. BM25 catches those. We use **Reciprocal Rank Fusion** to combine both:

```
RRF_score(doc) = Σ 1/(k + rank_i)
```

Documents that rank high in *both* systems bubble to the top. The `hybrid_alpha` parameter controls the balance.

### Multi-hop Retrieval (For complex questions)

When someone asks "How does BERT's attention differ from GPT, and what are the implications for sequence length?", a single retrieval pass won't cut it.

The system:
1. Decomposes the query into sub-questions
2. Retrieves for each sub-question iteratively
3. Checks if context is sufficient (LLM-based)
4. Generates follow-up queries if needed
5. Synthesizes all retrieved docs

### Hallucination Detection (CRAG)

Before returning an answer, we ask the LLM: "Is this answer fully supported by the retrieved documents?"

If not, we filter to only the relevant docs and retry generation. This is inspired by the [CRAG paper](https://arxiv.org/abs/2401.15884).

### Guardrails

Three layers of protection:

1. **Prompt Injection** - Regex patterns for "ignore previous instructions", DAN attacks, delimiter injection, etc.
2. **PII Detection** - SSN, email, phone, credit card with Luhn validation
3. **Toxicity** - Pattern-based harmful content filtering

---

##  Metrics & Monitoring

The system exports Prometheus-compatible metrics:

```
# Latency percentiles
retrieval_total_seconds{quantile="0.95"} 0.342

# Throughput
queries_total 1523

# Cache performance
cache_hit_rate 0.73

# Safety
hallucinations_detected 42
guardrail_violations 7
```

Access at `http://localhost:8000/metrics` or `http://localhost:9090` (Prometheus) / `http://localhost:3000` (Grafana) when using Docker Compose.

---

##  Docker Deployment

```bash
# Full stack (RAG + Redis + Qdrant + Prometheus + Grafana)
docker-compose up -d

# Just the RAG app
docker build -t rag-app .
docker run -p 8000:8000 -e GROQ_API_KEY=your_key rag-app
```

For GPU support:
```bash
docker build --target gpu -t rag-app-gpu .
```

---

##  Project Structure

```
.
├── config/
│   └── config.yaml           # All configuration
├── src/
│   ├── api/
│   │   └── main.py           # FastAPI endpoints
│   ├── retrieval/
│   │   ├── query_analyzer.py     # Query classification
│   │   ├── entity_extractor.py   # NER + regex
│   │   ├── sparse_retriever.py   # BM25 implementation
│   │   ├── hybrid_search.py      # RRF fusion
│   │   ├── multi_hop.py          # Iterative retrieval
│   │   ├── search.py             # Unified search interface
│   │   └── pipeline.py           # Retrieval orchestration
│   ├── generation/
│   │   ├── llm.py                # LLM provider abstraction
│   │   ├── generator.py          # Answer generation
│   │   ├── streaming.py          # Token streaming
│   │   └── batch_processor.py    # Batch inference
│   ├── hallucination/
│   │   ├── checker.py            # Faithfulness checking
│   │   └── correction.py         # CRAG correction
│   ├── guardrails/
│   │   ├── guards.py             # Input/output validation
│   │   └── pii_detector.py       # PII detection
│   ├── indexing/
│   │   ├── chunker.py            # Semantic chunking
│   │   ├── embedder.py           # Embedding generation
│   │   └── vector_store.py       # Qdrant operations
│   ├── evaluation/
│   │   ├── metrics.py            # RAGAS metrics
│   │   └── runner.py             # Evaluation runner
│   └── utils/
│       ├── redis_cache.py        # Caching layer
│       ├── metrics_collector.py  # Observability
│       └── logger.py             # Structured logging
├── tests/
│   ├── unit/                     # Unit tests
│   └── integration/              # Integration tests
├── Dockerfile                    # Multi-stage build
├── docker-compose.yml            # Full stack
└── requirements.txt
```

---

##  Testing

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=html

# Just unit tests
pytest tests/unit/ -v

# Just integration tests
pytest tests/integration/ -v
```

---

##  Performance Targets

These are the benchmarks we're aiming for (and largely hitting):

| Metric | Target | Notes |
|--------|--------|-------|
| Accuracy | 70%+ | Measured via RAGAS faithfulness |
| Hallucination Rate | <15% | With CRAG correction |
| P95 Latency | <3s | Including retrieval + generation |
| Throughput | 100+ qps | With batch processing |

---

##  Contributing

PRs welcome. A few areas that could use love:

- [ ] vLLM integration for local inference
- [ ] More sophisticated toxicity detection
- [ ] Query rewriting for better retrieval
- [ ] Kubernetes manifests
- [ ] Evaluation dataset expansion

---

##  License

MIT

---

##  Acknowledgments

This project builds on great work from:

- [LangChain](https://github.com/langchain-ai/langchain) - LLM orchestration
- [Qdrant](https://qdrant.tech/) - Vector database
- [RAGAS](https://github.com/explodinggradients/ragas) - Evaluation framework
- [Groq](https://groq.com/) - Fast inference

And papers like [CRAG](https://arxiv.org/abs/2401.15884) and [RRF](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf).

---

Built with  and a healthy distrust of LLM outputs.

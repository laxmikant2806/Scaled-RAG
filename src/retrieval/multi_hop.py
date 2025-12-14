"""
Multi-hop Retrieval Module - Production-Grade Iterative Retrieval

This module implements multi-hop retrieval for complex queries that
require information synthesis from multiple document sources.

Design Principles:
- Query decomposition into sub-questions
- Iterative retrieval with context accumulation
- Hop limit to control latency
- Result deduplication and relevance scoring
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import lru_cache
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Set,
    Tuple,
    Union,
)

import yaml
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.generation.llm import LLMService
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class HopResult:
    """
    Result from a single retrieval hop.
    
    Attributes:
        hop_number: Which hop this is (1-indexed)
        query: The query used for this hop
        documents: Retrieved documents
        context_summary: Summary of context gathered so far
        is_sufficient: Whether enough info has been gathered
    """
    hop_number: int
    query: str
    documents: List[Document] = field(default_factory=list)
    context_summary: str = ""
    is_sufficient: bool = False


@dataclass
class MultiHopResult:
    """
    Result from multi-hop retrieval.
    
    Attributes:
        original_query: The original user query
        sub_queries: Decomposed sub-queries
        hops: Results from each hop
        final_documents: Deduplicated final document set
        total_hops: Number of hops performed
        early_stopped: Whether retrieval stopped early
    """
    original_query: str
    sub_queries: List[str] = field(default_factory=list)
    hops: List[HopResult] = field(default_factory=list)
    final_documents: List[Document] = field(default_factory=list)
    total_hops: int = 0
    early_stopped: bool = False


class QueryDecomposer:
    """
    Decomposes complex queries into simpler sub-queries.
    
    Uses LLM to break down multi-part questions into atomic queries
    that can be answered independently.
    """
    
    DECOMPOSITION_PROMPT = ChatPromptTemplate.from_messages([
        ("system", """You are an expert at breaking down complex questions into simpler sub-questions.

Given a complex question, decompose it into 2-4 simpler, atomic questions that together would help answer the original question.

Rules:
1. Each sub-question should be answerable independently
2. Sub-questions should be ordered logically (foundations first)
3. Avoid redundant sub-questions
4. If the question is already simple, return just that question

Output format: One question per line, no numbering or bullets."""),
        ("human", "Complex question: {query}\n\nSub-questions:")
    ])
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize decomposer with LLM."""
        self.llm_service = LLMService(config_path)
        self.llm = self.llm_service.get_llm()
        self.parser = StrOutputParser()
        self.chain = self.DECOMPOSITION_PROMPT | self.llm | self.parser
    
    @lru_cache(maxsize=256)
    def decompose(self, query: str) -> List[str]:
        """
        Decompose a query into sub-queries.
        
        Args:
            query: Complex query to decompose
            
        Returns:
            List of sub-queries
        """
        try:
            result = self.chain.invoke({"query": query})
            
            # Parse output
            sub_queries = [
                q.strip() 
                for q in result.strip().split("\n") 
                if q.strip() and not q.strip().startswith(("-", "*", "•"))
            ]
            
            # Remove duplicates while preserving order
            seen = set()
            unique = []
            for q in sub_queries:
                q_lower = q.lower()
                if q_lower not in seen:
                    seen.add(q_lower)
                    unique.append(q)
            
            # Limit to 4 sub-queries
            return unique[:4] if unique else [query]
            
        except Exception as e:
            logger.error(f"Query decomposition failed: {e}")
            return [query]  # Return original query as fallback


class SufficiencyChecker:
    """
    Checks if retrieved context is sufficient to answer the query.
    
    Uses LLM to assess whether more retrieval is needed.
    """
    
    SUFFICIENCY_PROMPT = ChatPromptTemplate.from_messages([
        ("system", """You are assessing whether the provided context contains enough information to answer a question.

Context:
{context}

Question: {query}

Respond with only 'YES' if the context contains sufficient information to answer the question completely.
Respond with 'NO' if more information is needed or the context is missing key details."""),
    ])
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize checker with LLM."""
        self.llm_service = LLMService(config_path)
        self.llm = self.llm_service.get_llm()
        self.parser = StrOutputParser()
        self.chain = self.SUFFICIENCY_PROMPT | self.llm | self.parser
    
    def check(self, query: str, context: str) -> bool:
        """
        Check if context is sufficient for the query.
        
        Args:
            query: Original query
            context: Combined context from retrieval
            
        Returns:
            True if sufficient
        """
        if not context.strip():
            return False
        
        try:
            result = self.chain.invoke({
                "query": query,
                "context": context[:3000]  # Limit context length
            })
            
            return "yes" in result.strip().lower()
            
        except Exception as e:
            logger.error(f"Sufficiency check failed: {e}")
            return True  # Fail open to avoid infinite loops


class FollowUpGenerator:
    """
    Generates follow-up queries based on gaps in retrieved information.
    """
    
    FOLLOWUP_PROMPT = ChatPromptTemplate.from_messages([
        ("system", """You are helping to find missing information to answer a question.

Original question: {query}

Information gathered so far:
{context}

Based on what's still missing, generate ONE focused follow-up question that would help fill the gap.
If no follow-up is needed, respond with 'NONE'.

Follow-up question:"""),
    ])
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize generator with LLM."""
        self.llm_service = LLMService(config_path)
        self.llm = self.llm_service.get_llm()
        self.parser = StrOutputParser()
        self.chain = self.FOLLOWUP_PROMPT | self.llm | self.parser
    
    def generate(self, query: str, context: str) -> Optional[str]:
        """
        Generate a follow-up query.
        
        Args:
            query: Original query
            context: Context gathered so far
            
        Returns:
            Follow-up query or None
        """
        try:
            result = self.chain.invoke({
                "query": query,
                "context": context[:3000]
            })
            
            result = result.strip()
            if result.upper() == "NONE" or not result:
                return None
            
            return result
            
        except Exception as e:
            logger.error(f"Follow-up generation failed: {e}")
            return None


class MultiHopRetriever:
    """
    Production multi-hop retriever for complex queries.
    
    Features:
    - Query decomposition into sub-queries
    - Iterative retrieval with context accumulation
    - Sufficiency checking for early stopping
    - Follow-up query generation
    - Result deduplication
    
    Usage:
        retriever = MultiHopRetriever(search_fn=searcher.search_hybrid)
        result = retriever.retrieve("Compare BERT and GPT architectures")
    """
    
    def __init__(
        self,
        config_path: str = "config/config.yaml",
        search_fn: Optional[Callable[[str, List[float]], List[Document]]] = None,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
        max_hops: int = 3,
        docs_per_hop: int = 5,
        use_decomposition: bool = True,
        check_sufficiency: bool = True
    ):
        """
        Initialize multi-hop retriever.
        
        Args:
            config_path: Path to configuration
            search_fn: Function to perform search (query, vector) -> documents
            embed_fn: Function to embed query
            max_hops: Maximum number of hops
            docs_per_hop: Documents to retrieve per hop
            use_decomposition: Use query decomposition
            check_sufficiency: Check if context is sufficient
        """
        self._load_config(config_path)
        self.config_path = config_path
        
        self.search_fn = search_fn
        self.embed_fn = embed_fn
        self.max_hops = max_hops
        self.docs_per_hop = docs_per_hop
        self.use_decomposition = use_decomposition
        self.check_sufficiency = check_sufficiency
        
        # Initialize components lazily
        self._decomposer: Optional[QueryDecomposer] = None
        self._sufficiency_checker: Optional[SufficiencyChecker] = None
        self._followup_generator: Optional[FollowUpGenerator] = None
        
        logger.info(f"MultiHopRetriever initialized (max_hops={max_hops})")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            self.config = {}
    
    @property
    def decomposer(self) -> QueryDecomposer:
        """Lazy initialization of decomposer."""
        if self._decomposer is None:
            self._decomposer = QueryDecomposer(self.config_path)
        return self._decomposer
    
    @property
    def sufficiency_checker(self) -> SufficiencyChecker:
        """Lazy initialization of sufficiency checker."""
        if self._sufficiency_checker is None:
            self._sufficiency_checker = SufficiencyChecker(self.config_path)
        return self._sufficiency_checker
    
    @property
    def followup_generator(self) -> FollowUpGenerator:
        """Lazy initialization of follow-up generator."""
        if self._followup_generator is None:
            self._followup_generator = FollowUpGenerator(self.config_path)
        return self._followup_generator
    
    def retrieve(
        self,
        query: str,
        query_vector: Optional[List[float]] = None
    ) -> MultiHopResult:
        """
        Perform multi-hop retrieval.
        
        Args:
            query: Original query
            query_vector: Optional pre-computed query embedding
            
        Returns:
            MultiHopResult with all hops and documents
        """
        if self.search_fn is None:
            raise ValueError("search_fn must be provided")
        
        result = MultiHopResult(original_query=query)
        
        # Decompose query if enabled
        if self.use_decomposition:
            result.sub_queries = self.decomposer.decompose(query)
            logger.info(f"Decomposed into {len(result.sub_queries)} sub-queries")
        else:
            result.sub_queries = [query]
        
        # Track all retrieved documents
        all_docs: List[Document] = []
        doc_ids: Set[str] = set()
        context_parts: List[str] = []
        
        # Process each sub-query
        current_queries = list(result.sub_queries)
        hop_num = 0
        
        while current_queries and hop_num < self.max_hops:
            hop_num += 1
            query_to_use = current_queries.pop(0)
            
            logger.info(f"Hop {hop_num}: {query_to_use[:50]}...")
            
            # Get embedding if needed
            if query_vector is None and self.embed_fn:
                current_vector = self.embed_fn(query_to_use)
            else:
                current_vector = query_vector
            
            # Retrieve documents
            try:
                hop_docs = self.search_fn(query_to_use, current_vector)[:self.docs_per_hop]
            except Exception as e:
                logger.error(f"Search failed at hop {hop_num}: {e}")
                hop_docs = []
            
            # Deduplicate
            new_docs = []
            for doc in hop_docs:
                doc_id = self._get_doc_id(doc)
                if doc_id not in doc_ids:
                    doc_ids.add(doc_id)
                    new_docs.append(doc)
                    all_docs.append(doc)
                    context_parts.append(doc.page_content)
            
            # Create hop result
            combined_context = "\n\n".join(context_parts)
            hop_result = HopResult(
                hop_number=hop_num,
                query=query_to_use,
                documents=new_docs,
                context_summary=combined_context[:1000] + "..." if len(combined_context) > 1000 else combined_context
            )
            
            # Check sufficiency
            if self.check_sufficiency and combined_context:
                is_sufficient = self.sufficiency_checker.check(query, combined_context)
                hop_result.is_sufficient = is_sufficient
                
                if is_sufficient:
                    logger.info(f"Context sufficient after hop {hop_num}")
                    result.early_stopped = True
                    result.hops.append(hop_result)
                    break
            
            result.hops.append(hop_result)
            
            # Generate follow-up if more hops available and no pending sub-queries
            if not current_queries and hop_num < self.max_hops:
                followup = self.followup_generator.generate(query, combined_context)
                if followup:
                    current_queries.append(followup)
                    logger.info(f"Generated follow-up: {followup[:50]}...")
        
        # Set final results
        result.final_documents = all_docs
        result.total_hops = len(result.hops)
        
        logger.info(f"Multi-hop complete: {result.total_hops} hops, {len(result.final_documents)} docs")
        return result
    
    def _get_doc_id(self, doc: Document) -> str:
        """Get unique document ID."""
        if "id" in doc.metadata:
            return str(doc.metadata["id"])
        
        import hashlib
        return hashlib.md5(doc.page_content.encode()).hexdigest()[:12]
    
    def retrieve_simple(
        self,
        query: str,
        query_vector: Optional[List[float]] = None
    ) -> List[Document]:
        """
        Simple interface returning just documents.
        
        Args:
            query: Query
            query_vector: Optional embedding
            
        Returns:
            List of documents
        """
        result = self.retrieve(query, query_vector)
        return result.final_documents


# Convenience function
def create_multi_hop_retriever(
    search_fn: Callable,
    embed_fn: Callable,
    config_path: str = "config/config.yaml"
) -> MultiHopRetriever:
    """Create a multi-hop retriever instance."""
    return MultiHopRetriever(
        config_path=config_path,
        search_fn=search_fn,
        embed_fn=embed_fn
    )

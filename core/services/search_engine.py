"""
Advanced hybrid search engine with ColBERT reranking.

This module implements hybrid search capabilities that combine:
- Dense embeddings (semantic similarity)
- Sparse embeddings (BM25 keyword matching)  
- Late interaction reranking (ColBERT)
"""

from qdrant_client.models import Filter, FieldCondition, Range, MatchValue
from typing import List, Dict, Any, Optional, Tuple, Set
import logging
import time
import re
from dataclasses import dataclass

from ..models.search_result import SearchResult, SearchResultType
from ..database.qdrant_client import QdrantManager, SearchPoint
from .embedding_service import EmbeddingService
from ..config.settings import Settings


@dataclass
class SearchQuery:
    """Structured search query with analysis."""
    original_query: str
    processed_query: str
    query_terms: List[str]
    query_type: str  # "technical", "conversational", "mixed"


class QueryAnalyzer:
    """Analyzes queries to determine optimal search strategy."""
    
    def __init__(self):
        self.technical_patterns = [
            r'\b[A-Z]{2,}\b',  # Acronyms
            r'\b\d+\.\d+\b',   # Version numbers
            r'\b[a-zA-Z]+\d+\b',  # Product codes
            r'\b[A-Z][a-z]+[A-Z][a-z]+\b',  # CamelCase
            r'\b\w+\.\w+\b',   # Dotted notation
        ]
        self.technical_keywords = {
            'api', 'sdk', 'framework', 'library', 'function', 'method', 'class',
            'variable', 'parameter', 'configuration', 'installation', 'setup',
            'error', 'exception', 'debug', 'log', 'database', 'query', 'schema'
        }
    
    def analyze_query(self, query: str) -> SearchQuery:
        """Analyze query and determine its type."""
        processed_query = self._preprocess_query(query)
        query_terms = processed_query.lower().split()
        
        # Determine query type
        technical_score = self._calculate_technical_score(query, query_terms)
        
        if technical_score > 0.6:
            query_type = "technical"
        elif technical_score < 0.2:
            query_type = "conversational"
        else:
            query_type = "mixed"
        
        return SearchQuery(
            original_query=query,
            processed_query=processed_query,
            query_terms=query_terms,
            query_type=query_type
        )
    
    def _preprocess_query(self, query: str) -> str:
        """Clean and normalize query text."""
        # Remove extra whitespace
        query = re.sub(r'\s+', ' ', query.strip())
        
        # Preserve important punctuation but remove noise
        query = re.sub(r'[^\w\s\.\-_]', ' ', query)
        
        return query
    
    def _calculate_technical_score(self, query: str, terms: List[str]) -> float:
        """Calculate how technical a query is."""
        score = 0.0
        total_factors = 0
        
        # Check for technical patterns
        for pattern in self.technical_patterns:
            matches = len(re.findall(pattern, query))
            score += min(matches * 0.2, 0.4)
            total_factors += 1
        
        # Check for technical keywords
        technical_term_count = sum(1 for term in terms if term in self.technical_keywords)
        if terms:
            score += (technical_term_count / len(terms)) * 0.6
            total_factors += 1
        
        return score / max(total_factors, 1)


class HybridSearchEngine:
    """
    Advanced hybrid search engine with ColBERT reranking.
    
    This engine combines:
    1. Dense embeddings for semantic understanding
    2. Sparse (BM25) embeddings for keyword matching
    3. Late interaction (ColBERT) for precise reranking
    """
    
    def __init__(
        self, 
        qdrant_manager: QdrantManager, 
        embedding_service: EmbeddingService,
        settings: Settings
    ):
        """Initialize hybrid search engine."""
        self.qdrant = qdrant_manager
        self.embedder = embedding_service
        self.settings = settings
        self.query_analyzer = QueryAnalyzer()
        self.logger = logging.getLogger(__name__)
        
        # Search configuration
        self.prefetch_limit = settings.prefetch_limit
        self.min_score = settings.min_search_score
    
    async def search(
        self, 
        query: str, 
        limit: int = 10,
        prefetch_limit: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None
    ) -> List[SearchResult]:
        """
        Perform hybrid search with ColBERT reranking.
        
        Architecture:
        1. Generate query embeddings (dense, sparse, late interaction)
        2. Prefetch candidates using dense + sparse vectors
        3. Rerank using ColBERT late interaction
        4. Return top results
        """
        start_time = time.time()
        
        # Analyze query
        query_analysis = self.query_analyzer.analyze_query(query)
        
        # Configure search parameters
        prefetch_limit = prefetch_limit or self.prefetch_limit
        min_score = min_score or self.min_score
        
        self.logger.info(
            f"Hybrid search with reranking: query_type={query_analysis.query_type}, "
            f"prefetch_limit={prefetch_limit}, final_limit={limit}"
        )
        
        # Generate all query embeddings
        query_embeddings = self.embedder.create_query_embeddings(query_analysis.processed_query)
        
        # Prepare Qdrant filter
        qdrant_filter = self._build_filter(filters) if filters else None
        
        # Perform hybrid search with ColBERT reranking
        search_results = self.qdrant.hybrid_search_with_rerank(
            dense_vector=query_embeddings["dense"],
            sparse_vector=query_embeddings["sparse"],
            late_interaction_vector=query_embeddings["late_interaction"],
            limit=limit,
            prefetch_limit=prefetch_limit,
            query_filter=qdrant_filter,
            with_payload=True,
            score_threshold=min_score
        )
        
        if not search_results:
            self.logger.warning("No search results found")
            return []
        
        # Convert to SearchResult objects
        final_results = self._convert_to_search_results(search_results, query_analysis)
        
        search_time = time.time() - start_time
        self.logger.info(
            f"Hybrid search completed in {search_time:.3f}s: "
            f"{len(final_results)} results returned"
        )
        
        # Add rank information
        for i, result in enumerate(final_results):
            result.rank = i + 1
        
        return final_results
    
    async def search_dense_only(
        self,
        query: str,
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None
    ) -> List[SearchResult]:
        """Perform dense vector search only (for comparison/fallback)."""
        start_time = time.time()
        
        query_analysis = self.query_analyzer.analyze_query(query)
        min_score = min_score or self.min_score
        
        # Generate dense embedding only
        query_embeddings = self.embedder.create_query_embeddings(query_analysis.processed_query)
        
        # Prepare Qdrant filter
        qdrant_filter = self._build_filter(filters) if filters else None
        
        # Perform dense search
        search_results = self.qdrant.search(
            query_vector=query_embeddings["dense"],
            limit=limit,
            query_filter=qdrant_filter,
            with_payload=True,
            score_threshold=min_score
        )
        
        # Convert to SearchResult objects
        final_results = self._convert_to_search_results(search_results, query_analysis)
        
        search_time = time.time() - start_time
        self.logger.info(f"Dense search completed in {search_time:.3f}s: {len(final_results)} results")
        
        return final_results
    
    def _convert_to_search_results(
        self, 
        search_points: List[SearchPoint],
        query_analysis: SearchQuery
    ) -> List[SearchResult]:
        """Convert SearchPoint objects to SearchResult objects."""
        results = []
        
        for point in search_points:
            # Determine result type
            result_type = SearchResultType.CHUNK if point.payload.get("document_type") == "chunk" else SearchResultType.DOCUMENT
            
            explanation = f"Hybrid search score (ColBERT reranked): {point.score:.4f}"
            
            results.append(SearchResult(
                id=point.id,
                content=point.payload.get("content", ""),
                metadata=point.payload.get("metadata", {}),
                vector_score=point.score,  # This is the final reranked score
                keyword_score=0.0,  # BM25 score is incorporated in hybrid search
                combined_score=point.score,
                explanation=explanation,
                result_type=result_type,
                parent_document_id=point.payload.get("parent_document_id"),
                chunk_index=point.payload.get("chunk_index")
            ))
        
        return results
    
    def _build_filter(self, filters: Dict[str, Any]) -> Filter:
        """Build complex Qdrant filters from simple dictionary."""
        conditions = []
        
        for key, value in filters.items():
            if isinstance(value, dict):
                # Range filter: {"price": {"gte": 100, "lte": 500}}
                if "gte" in value or "lte" in value:
                    conditions.append(
                        FieldCondition(
                            key=f"metadata.{key}",
                            range=Range(
                                gte=value.get("gte"),
                                lte=value.get("lte")
                            )
                        )
                    )
                # List filter: {"category": {"in": ["tech", "business"]}}
                elif "in" in value:
                    # Create OR conditions for list items
                    list_conditions = []
                    for item in value["in"]:
                        list_conditions.append(
                            FieldCondition(
                                key=f"metadata.{key}",
                                match=MatchValue(value=item)
                            )
                        )
                    # Add as OR conditions (should)
                    if list_conditions:
                        if len(list_conditions) == 1:
                            conditions.append(list_conditions[0])
                        else:
                            conditions.append(Filter(should=list_conditions))
            else:
                # Exact match filter
                conditions.append(
                    FieldCondition(
                        key=f"metadata.{key}",
                        match=MatchValue(value=value)
                    )
                )
        
        return Filter(must=conditions) if conditions else None
    
    def get_search_info(self) -> Dict[str, Any]:
        """Get information about the search engine configuration."""
        return {
            "search_type": "hybrid_with_reranking",
            "prefetch_limit": self.prefetch_limit,
            "min_score": self.min_score,
            "dense_model": self.settings.dense_embedding_model,
            "sparse_model": self.settings.sparse_embedding_model,
            "reranking_model": self.settings.late_interaction_model,
            "stages": [
                "1. Dense vector prefetch (semantic similarity)",
                "2. Sparse vector prefetch (BM25 keyword matching)",
                "3. ColBERT late interaction reranking"
            ]
        }

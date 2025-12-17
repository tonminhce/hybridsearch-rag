"""
High-performance Qdrant vector database manager with hybrid search capabilities.

This module provides a comprehensive wrapper around the Qdrant client with
multi-vector support for dense, sparse, and late interaction embeddings.
"""

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, 
    Range, MatchValue, OptimizersConfig, HnswConfig, CollectionInfo,
    SparseVectorParams, Modifier, MultiVectorConfig, MultiVectorComparator,
    HnswConfigDiff, SparseVector, Prefetch
)
from typing import List, Dict, Any, Optional, Union
import logging
import uuid
from dataclasses import dataclass
import time

from ..config.settings import Settings


# Vector name constants
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
LATE_INTERACTION_VECTOR_NAME = "colbert"


@dataclass
class SearchPoint:
    """Represents a search result point from Qdrant."""
    id: str
    score: float
    payload: Dict[str, Any]
    vector: Optional[Dict[str, Any]] = None


class QdrantManager:
    """High-performance Qdrant vector database manager with hybrid search capabilities."""
    
    def __init__(self, settings: Settings, embedding_service=None):
        """Initialize Qdrant manager with settings."""
        self.settings = settings
        
        # Use URL format for local connection (HTTP, not HTTPS)
        if settings.qdrant_api_key:
            # Cloud connection with API key
            self.client = QdrantClient(
                url=f"https://{settings.qdrant_host}:{settings.qdrant_port}",
                api_key=settings.qdrant_api_key
            )
        else:
            # Local connection without SSL - use explicit HTTP URL
            self.client = QdrantClient(
                url=f"http://{settings.qdrant_host}:{settings.qdrant_port}"
            )
        
        self.collection_name = settings.qdrant_collection_name
        self.logger = logging.getLogger(__name__)
        
        # Store embedding service for getting dimensions
        self._embedding_service = embedding_service
        
        # Default dimensions (will be updated from embedding service)
        self._dense_dim = 384  # all-MiniLM-L6-v2 dimension
        self._late_interaction_dim = 128  # ColBERT dimension
    
    def set_embedding_service(self, embedding_service) -> None:
        """Set the embedding service to get accurate dimensions."""
        self._embedding_service = embedding_service
        if embedding_service:
            self._dense_dim = embedding_service.get_dense_dimension()
            self._late_interaction_dim = embedding_service.get_late_interaction_dimension()
            self.logger.info(f"Updated dimensions: dense={self._dense_dim}, late_interaction={self._late_interaction_dim}")
    
    def initialize_collection(self) -> None:
        """Create collection with hybrid search configuration (dense, sparse, late interaction)."""
        try:
            # Check if collection already exists
            collections = self.client.get_collections()
            existing_collections = [col.name for col in collections.collections]
            
            if self.collection_name in existing_collections:
                self.logger.info(f"Collection '{self.collection_name}' already exists")
                return
            
            # Create collection with multi-vector configuration for hybrid search
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    # Dense embeddings (semantic similarity)
                    DENSE_VECTOR_NAME: VectorParams(
                        size=self._dense_dim,
                        distance=Distance.COSINE,
                        on_disk=True
                    ),
                    # Late interaction embeddings (ColBERT for reranking)
                    LATE_INTERACTION_VECTOR_NAME: VectorParams(
                        size=self._late_interaction_dim,
                        distance=Distance.COSINE,
                        multivector_config=MultiVectorConfig(
                            comparator=MultiVectorComparator.MAX_SIM
                        ),
                        # Disable HNSW indexing for reranking vector (not needed for final reranking)
                        hnsw_config=HnswConfigDiff(m=0)
                    )
                },
                sparse_vectors_config={
                    # BM25 sparse embeddings (keyword matching)
                    SPARSE_VECTOR_NAME: SparseVectorParams(
                        modifier=Modifier.IDF
                    )
                }
            )
            self.logger.info(f"Collection '{self.collection_name}' created successfully with hybrid search config")
            
        except Exception as e:
            self.logger.error(f"Error creating collection: {e}")
            raise
    
    def recreate_collection(self) -> None:
        """Delete and recreate the collection with updated configuration."""
        try:
            # Delete if exists
            collections = self.client.get_collections()
            existing_collections = [col.name for col in collections.collections]
            
            if self.collection_name in existing_collections:
                self.client.delete_collection(self.collection_name)
                self.logger.info(f"Deleted existing collection '{self.collection_name}'")
            
            # Create new collection
            self.initialize_collection()
            
        except Exception as e:
            self.logger.error(f"Error recreating collection: {e}")
            raise
    
    def get_collection_info(self) -> Optional[CollectionInfo]:
        """Get information about the collection."""
        try:
            return self.client.get_collection(self.collection_name)
        except Exception as e:
            self.logger.error(f"Error getting collection info: {e}")
            return None
    
    def upsert_hybrid_points(
        self, 
        points: List[Dict[str, Any]], 
        batch_size: int = 100
    ) -> bool:
        """
        Upsert points with hybrid embeddings (dense, sparse, late interaction).
        
        Args:
            points: List of dictionaries with keys:
                - id: Point ID
                - dense_embedding: Dense vector
                - sparse_embedding: SparseVector with indices and values
                - late_interaction_embedding: Multi-vector for ColBERT
                - payload: Document metadata and content
            batch_size: Batch size for upserting
        """
        try:
            total_points = len(points)
            self.logger.info(f"Upserting {total_points} hybrid points in batches of {batch_size}")
            
            for i in range(0, total_points, batch_size):
                batch = points[i:i + batch_size]
                
                point_structs = []
                for point in batch:
                    # Build vector dictionary
                    vectors = {
                        DENSE_VECTOR_NAME: point["dense_embedding"],
                        LATE_INTERACTION_VECTOR_NAME: point["late_interaction_embedding"]
                    }
                    
                    # Add sparse vector
                    sparse_emb = point["sparse_embedding"]
                    if hasattr(sparse_emb, 'as_object'):
                        sparse_dict = sparse_emb.as_object()
                    else:
                        sparse_dict = sparse_emb
                    
                    vectors[SPARSE_VECTOR_NAME] = SparseVector(
                        indices=sparse_dict["indices"],
                        values=sparse_dict["values"]
                    )
                    
                    point_struct = PointStruct(
                        id=point["id"],
                        vector=vectors,
                        payload=point["payload"]
                    )
                    point_structs.append(point_struct)
                
                operation_info = self.client.upsert(
                    collection_name=self.collection_name,
                    points=point_structs,
                    wait=True
                )
                
                self.logger.debug(f"Batch {i//batch_size + 1}: {operation_info}")
            
            self.logger.info(f"Successfully upserted {total_points} hybrid points")
            return True
            
        except Exception as e:
            self.logger.error(f"Error upserting hybrid points: {e}")
            return False
    
    def hybrid_search_with_rerank(
        self,
        dense_vector: List[float],
        sparse_vector: Dict[str, Any],
        late_interaction_vector: List[List[float]],
        limit: int = 10,
        prefetch_limit: int = 20,
        query_filter: Optional[Filter] = None,
        with_payload: bool = True,
        score_threshold: Optional[float] = None
    ) -> List[SearchPoint]:
        """
        Perform hybrid search with ColBERT reranking.
        
        1. Prefetch candidates using dense and sparse vectors
        2. Rerank using late interaction (ColBERT) embeddings
        """
        try:
            start_time = time.time()
            
            # Build sparse vector object
            if hasattr(sparse_vector, 'as_object'):
                sparse_dict = sparse_vector.as_object()
            else:
                sparse_dict = sparse_vector
            
            qdrant_sparse = SparseVector(
                indices=sparse_dict["indices"],
                values=sparse_dict["values"]
            )
            
            # Build prefetch queries for hybrid search
            prefetch = [
                # Dense vector search (semantic similarity)
                Prefetch(
                    query=dense_vector,
                    using=DENSE_VECTOR_NAME,
                    limit=prefetch_limit,
                    filter=query_filter
                ),
                # Sparse vector search (BM25 keyword matching)
                Prefetch(
                    query=qdrant_sparse,
                    using=SPARSE_VECTOR_NAME,
                    limit=prefetch_limit,
                    filter=query_filter
                )
            ]
            
            # Execute hybrid search with ColBERT reranking
            results = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetch,
                query=late_interaction_vector,
                using=LATE_INTERACTION_VECTOR_NAME,
                with_payload=with_payload,
                limit=limit,
                score_threshold=score_threshold
            )
            
            search_time = time.time() - start_time
            self.logger.debug(f"Hybrid search with rerank completed in {search_time:.3f}s, found {len(results.points)} results")
            
            # Convert to SearchPoint objects
            points = []
            for result in results.points:
                points.append(SearchPoint(
                    id=str(result.id),
                    score=result.score,
                    payload=result.payload or {}
                ))
            
            return points
            
        except Exception as e:
            self.logger.error(f"Error during hybrid search: {e}")
            return []
    
    def search(
        self,
        query_vector: List[float],
        limit: int = 10,
        query_filter: Optional[Filter] = None,
        with_payload: bool = True,
        with_vectors: bool = False,
        score_threshold: Optional[float] = None
    ) -> List[SearchPoint]:
        """Perform dense vector search only (backward compatibility)."""
        try:
            start_time = time.time()
            
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=(DENSE_VECTOR_NAME, query_vector),
                query_filter=query_filter,
                limit=limit,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold
            )
            
            search_time = time.time() - start_time
            self.logger.debug(f"Dense search completed in {search_time:.3f}s, found {len(search_result)} results")
            
            # Convert to SearchPoint objects
            points = []
            for result in search_result:
                points.append(SearchPoint(
                    id=str(result.id),
                    score=result.score,
                    payload=result.payload or {},
                    vector=result.vector if with_vectors else None
                ))
            
            return points
            
        except Exception as e:
            self.logger.error(f"Error during search: {e}")
            return []
    
    def upsert_points(
        self, 
        points: List[PointStruct], 
        batch_size: int = 100
    ) -> bool:
        """Upsert points in batches (backward compatibility)."""
        try:
            total_points = len(points)
            self.logger.info(f"Upserting {total_points} points in batches of {batch_size}")
            
            for i in range(0, total_points, batch_size):
                batch = points[i:i + batch_size]
                
                operation_info = self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch,
                    wait=True
                )
                
                self.logger.debug(f"Batch {i//batch_size + 1}: {operation_info}")
            
            self.logger.info(f"Successfully upserted {total_points} points")
            return True
            
        except Exception as e:
            self.logger.error(f"Error upserting points: {e}")
            return False
    
    def delete_points(self, point_ids: List[str]) -> bool:
        """Delete points by their IDs."""
        try:
            operation_info = self.client.delete(
                collection_name=self.collection_name,
                points_selector=point_ids,
                wait=True
            )
            
            self.logger.info(f"Deleted {len(point_ids)} points: {operation_info}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error deleting points: {e}")
            return False
    
    def count_points(self, count_filter: Optional[Filter] = None) -> int:
        """Count points in the collection with optional filtering."""
        try:
            count_result = self.client.count(
                collection_name=self.collection_name,
                count_filter=count_filter,
                exact=True
            )
            return count_result.count
            
        except Exception as e:
            self.logger.error(f"Error counting points: {e}")
            return 0
    
    def scroll_points(
        self,
        limit: int = 100,
        offset: Optional[str] = None,
        with_payload: bool = True,
        with_vectors: bool = False
    ) -> tuple[List[SearchPoint], Optional[str]]:
        """Scroll through points in the collection."""
        try:
            scroll_result = self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors
            )
            
            points = []
            for point in scroll_result[0]:
                points.append(SearchPoint(
                    id=str(point.id),
                    score=1.0,  # Scroll doesn't provide scores
                    payload=point.payload or {},
                    vector=point.vector if with_vectors else None
                ))
            
            next_offset = scroll_result[1]
            return points, next_offset
            
        except Exception as e:
            self.logger.error(f"Error scrolling points: {e}")
            return [], None
    
    def create_payload_index(self, field_name: str, field_type: str = "keyword") -> bool:
        """Create an index on a payload field for faster filtering."""
        try:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=field_type
            )
            
            self.logger.info(f"Created payload index for field '{field_name}' with type '{field_type}'")
            return True
            
        except Exception as e:
            self.logger.error(f"Error creating payload index: {e}")
            return False
    
    def delete_collection(self) -> bool:
        """Delete the entire collection."""
        try:
            self.client.delete_collection(self.collection_name)
            self.logger.info(f"Collection '{self.collection_name}' deleted successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Error deleting collection: {e}")
            return False
    
    def health_check(self) -> bool:
        """Check if Qdrant is healthy and accessible."""
        try:
            collections = self.client.get_collections()
            self.logger.debug(f"Health check passed, found {len(collections.collections)} collections")
            return True
            
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return False

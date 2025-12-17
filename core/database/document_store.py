"""
Document storage and management for QdrantRAG with hybrid embeddings.

This module provides high-level document operations including ingestion,
retrieval, and management with automatic hybrid embedding generation.
"""

from typing import List, Dict, Any, Optional, Union
import uuid
import logging
import hashlib
import json
from datetime import datetime
from dataclasses import dataclass

from .qdrant_client import QdrantManager, SearchPoint
from ..models.document import Document, DocumentMetadata
from ..config.settings import Settings
from qdrant_client.models import Filter, FieldCondition, Range, MatchValue

@dataclass
class IngestionResult:
    """Result of document ingestion operation."""
    success: bool
    document_id: str
    message: str
    processing_time: float
    token_count: Optional[int] = None
    chunk_count: Optional[int] = None


class DocumentStore:
    """High-level document storage and retrieval system with hybrid embeddings."""
    
    def __init__(self, qdrant_manager: QdrantManager, settings: Settings):
        """Initialize document store."""
        self.qdrant = qdrant_manager
        self.settings = settings
        self.logger = logging.getLogger(__name__)
    
    def ingest_document_hybrid(
        self,
        document: Document,
        dense_embedding: List[float],
        sparse_embedding: Any,
        late_interaction_embedding: List[List[float]],
        chunk_hybrid_embeddings: Optional[List[Dict[str, Any]]] = None
    ) -> IngestionResult:
        """Ingest a single document with hybrid embeddings (dense, sparse, late interaction)."""
        start_time = datetime.now()
        
        try:
            # Generate document ID if not provided
            if not document.id:
                document.id = self._generate_document_id(document.content)
            
            # Create main document point with hybrid embeddings
            main_point = {
                "id": document.id,
                "dense_embedding": dense_embedding,
                "sparse_embedding": sparse_embedding,
                "late_interaction_embedding": late_interaction_embedding,
                "payload": {
                    "content": document.content,
                    "metadata": document.metadata.model_dump() if hasattr(document.metadata, 'model_dump') else document.metadata,
                    "document_type": "main",
                    "created_at": datetime.now().isoformat(),
                    "content_hash": self._hash_content(document.content),
                    "token_count": len(document.content.split()),
                }
            }
            
            points_to_upsert = [main_point]
            chunk_count = 0
            
            # Add chunk points if provided
            if chunk_hybrid_embeddings and document.chunks:
                for i, (chunk, chunk_emb) in enumerate(zip(document.chunks, chunk_hybrid_embeddings)):
                    # Generate valid UUID for chunk
                    chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{document.id}_chunk_{i}"))
                    chunk_point = {
                        "id": chunk_id,
                        "dense_embedding": chunk_emb["dense"],
                        "sparse_embedding": chunk_emb["sparse"],
                        "late_interaction_embedding": chunk_emb["late_interaction"],
                        "payload": {
                            "content": chunk,
                            "metadata": document.metadata.model_dump() if hasattr(document.metadata, 'model_dump') else document.metadata,
                            "document_type": "chunk",
                            "parent_document_id": document.id,
                            "chunk_index": i,
                            "created_at": datetime.now().isoformat(),
                            "content_hash": self._hash_content(chunk),
                            "token_count": len(chunk.split()),
                        }
                    }
                    points_to_upsert.append(chunk_point)
                    chunk_count += 1
            
            # Upsert all points with hybrid embeddings
            success = self.qdrant.upsert_hybrid_points(points_to_upsert)
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            if success:
                self.logger.info(f"Successfully ingested document {document.id} with {chunk_count} chunks (hybrid embeddings)")
                return IngestionResult(
                    success=True,
                    document_id=document.id,
                    message=f"Document ingested successfully with {chunk_count} chunks",
                    processing_time=processing_time,
                    token_count=len(document.content.split()),
                    chunk_count=chunk_count
                )
            else:
                return IngestionResult(
                    success=False,
                    document_id=document.id,
                    message="Failed to upsert document points",
                    processing_time=processing_time
                )
                
        except Exception as e:
            processing_time = (datetime.now() - start_time).total_seconds()
            self.logger.error(f"Error ingesting document: {e}")
            return IngestionResult(
                success=False,
                document_id=document.id or "unknown",
                message=f"Ingestion failed: {str(e)}",
                processing_time=processing_time
            )
    
    def ingest_documents_batch_hybrid(
        self,
        documents: List[Document],
        hybrid_embeddings: List[Dict[str, Any]],
        chunk_hybrid_embeddings: Optional[List[List[Dict[str, Any]]]] = None
    ) -> List[IngestionResult]:
        """Ingest multiple documents in batch with hybrid embeddings."""
        results = []
        
        for i, (document, emb) in enumerate(zip(documents, hybrid_embeddings)):
            chunk_emb = chunk_hybrid_embeddings[i] if chunk_hybrid_embeddings else None
            result = self.ingest_document_hybrid(
                document,
                dense_embedding=emb["dense"],
                sparse_embedding=emb["sparse"],
                late_interaction_embedding=emb["late_interaction"],
                chunk_hybrid_embeddings=chunk_emb
            )
            results.append(result)
        
        successful = sum(1 for r in results if r.success)
        self.logger.info(f"Batch ingestion completed: {successful}/{len(results)} documents successful")
        
        return results
    
    def get_document(self, document_id: str, include_chunks: bool = False) -> Optional[Document]:
        """Retrieve a document by ID."""
        try:
            # Get main document
            points, _ = self.qdrant.scroll_points(
                limit=1,
                offset=None,
                with_payload=True
            )
            
            main_doc = None
            for point in points:
                if point.id == document_id and point.payload.get("document_type") == "main":
                    main_doc = point
                    break
            
            if not main_doc:
                return None
            
            # Reconstruct document
            metadata = DocumentMetadata(**main_doc.payload["metadata"])
            chunks = []
            
            if include_chunks:
                # Get all chunks for this document
                chunk_points, _ = self.qdrant.scroll_points(
                    limit=1000,
                    with_payload=True
                )
                
                document_chunks = [
                    p for p in chunk_points 
                    if p.payload.get("parent_document_id") == document_id
                ]
                
                # Sort chunks by index
                document_chunks.sort(key=lambda x: x.payload.get("chunk_index", 0))
                chunks = [chunk.payload["content"] for chunk in document_chunks]
            
            return Document(
                id=document_id,
                content=main_doc.payload["content"],
                metadata=metadata,
                chunks=chunks if chunks else None
            )
            
        except Exception as e:
            self.logger.error(f"Error retrieving document {document_id}: {e}")
            return None
    
    def delete_document(self, document_id: str) -> bool:
        """Delete a document and all its chunks."""
        try:
            # Find all points related to this document
            points_to_delete = [document_id]
            
            # Find chunk IDs
            chunk_points, _ = self.qdrant.scroll_points(
                limit=1000,
                with_payload=True
            )
            
            for point in chunk_points:
                if point.payload.get("parent_document_id") == document_id:
                    points_to_delete.append(point.id)
            
            # Delete all related points
            success = self.qdrant.delete_points(points_to_delete)
            
            if success:
                self.logger.info(f"Deleted document {document_id} and {len(points_to_delete)-1} chunks")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error deleting document {document_id}: {e}")
            return False
    
    def hybrid_search(
        self,
        dense_vector: List[float],
        sparse_vector: Any,
        late_interaction_vector: List[List[float]],
        limit: int = 10,
        prefetch_limit: int = 20,
        filters: Optional[Dict[str, Any]] = None,
        include_chunks: bool = True,
        score_threshold: Optional[float] = None
    ) -> List[SearchPoint]:
        """Search documents using hybrid search with reranking."""
        try:
            qdrant_filter = self._build_filter(filters) if filters else None
            
            results = self.qdrant.hybrid_search_with_rerank(
                dense_vector=dense_vector,
                sparse_vector=sparse_vector,
                late_interaction_vector=late_interaction_vector,
                limit=limit,
                prefetch_limit=prefetch_limit,
                query_filter=qdrant_filter,
                with_payload=True,
                score_threshold=score_threshold
            )
            
            # Filter results based on document type preference
            if not include_chunks:
                results = [r for r in results if r.payload.get("document_type") == "main"]
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error searching documents: {e}")
            return []
    
    def get_document_count(self) -> int:
        """Get total number of points in the collection."""
        try:
            return self.qdrant.count_points()
        except Exception as e:
            self.logger.error(f"Error counting documents: {e}")
            return 0
    
    def _generate_document_id(self, content: str) -> str:
        """Generate a unique document ID based on content hash as UUID."""
        content_hash = hashlib.md5(content.encode()).hexdigest()
        # Use UUID5 based on content hash for consistent, valid UUID
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, content_hash))
    
    def _hash_content(self, content: str) -> str:
        """Generate a hash of the content for deduplication."""
        return hashlib.sha256(content.encode()).hexdigest()
    
    def _build_filter(self, filters: Dict[str, Any]) -> Optional[Any]:
        """Build Qdrant filter from dictionary."""
        if not filters:
            return None
        
       
        
        conditions = []
        
        for key, value in filters.items():
            if isinstance(value, dict):
                # Range filter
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
                # List filter
                elif "in" in value:
                    for item in value["in"]:
                        conditions.append(
                            FieldCondition(
                                key=f"metadata.{key}",
                                match=MatchValue(value=item)
                            )
                        )
            else:
                # Exact match
                conditions.append(
                    FieldCondition(
                        key=f"metadata.{key}",
                        match=MatchValue(value=value)
                    )
                )
        
        return Filter(must=conditions) if conditions else None

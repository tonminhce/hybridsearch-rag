"""
Production-grade embedding service using FastEmbed for local embeddings.

This module provides advanced embedding generation capabilities with support for
dense, sparse (BM25), and late interaction (ColBERT) embeddings for hybrid search.
"""

from fastembed import TextEmbedding, SparseTextEmbedding, LateInteractionTextEmbedding
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, field
import logging
import hashlib
import time
from datetime import datetime, timedelta
import numpy as np

from ..config.settings import Settings


@dataclass
class SparseVector:
    """Represents a sparse vector with indices and values."""
    indices: List[int]
    values: List[float]
    
    def as_object(self) -> Dict[str, Any]:
        """Convert to dictionary format for Qdrant."""
        return {"indices": self.indices, "values": self.values}


@dataclass
class HybridEmbeddingResult:
    """Structured embedding result with all vector types for hybrid search."""
    dense_embedding: List[float]
    sparse_embedding: SparseVector
    late_interaction_embedding: List[List[float]]
    text_hash: str
    processing_time: float
    cached: bool = False
    created_at: Optional[datetime] = None


@dataclass
class EmbeddingResult:
    """Structured embedding result with metadata (for backward compatibility)."""
    embedding: List[float]
    token_count: int
    processing_time: float
    text_hash: str
    model_used: str
    cached: bool = False
    created_at: Optional[datetime] = None


class EmbeddingCache:
    """Simple in-memory cache for embeddings."""
    
    def __init__(self, max_size: int = 10000, ttl_hours: int = 24):
        self.cache: Dict[str, tuple[HybridEmbeddingResult, datetime]] = {}
        self.max_size = max_size
        self.ttl = timedelta(hours=ttl_hours)
        self.logger = logging.getLogger(__name__)
    
    def get(self, text_hash: str) -> Optional[HybridEmbeddingResult]:
        """Get cached embedding if available and not expired."""
        if text_hash in self.cache:
            result, timestamp = self.cache[text_hash]
            if datetime.now() - timestamp < self.ttl:
                result.cached = True
                return result
            else:
                # Remove expired entry
                del self.cache[text_hash]
        return None
    
    def set(self, text_hash: str, result: HybridEmbeddingResult) -> None:
        """Cache an embedding result."""
        # Remove oldest entries if cache is full
        if len(self.cache) >= self.max_size:
            oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k][1])
            del self.cache[oldest_key]
        
        self.cache[text_hash] = (result, datetime.now())
    
    def clear(self) -> None:
        """Clear the cache."""
        self.cache.clear()
        self.logger.info("Embedding cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "size": len(self.cache),
            "max_size": self.max_size,
            "ttl_hours": self.ttl.total_seconds() / 3600
        }


class EmbeddingService:
    """Production-grade embedding service using FastEmbed for hybrid search."""
    
    def __init__(self, settings: Settings, enable_cache: bool = True):
        """Initialize embedding service with FastEmbed models."""
        self.settings = settings
        self.logger = logging.getLogger(__name__)
        
        self.logger.info("Loading FastEmbed models...")
        
        # Initialize FastEmbed models
        self.logger.info(f"Loading dense model: {settings.dense_embedding_model}")
        self.dense_model = TextEmbedding(settings.dense_embedding_model)
        
        self.logger.info(f"Loading sparse model: {settings.sparse_embedding_model}")
        self.sparse_model = SparseTextEmbedding(settings.sparse_embedding_model)
        
        self.logger.info(f"Loading late interaction model: {settings.late_interaction_model}")
        self.late_interaction_model = LateInteractionTextEmbedding(settings.late_interaction_model)
        
        self.logger.info("All FastEmbed models loaded successfully!")
        
        # Get model dimensions
        self._dense_dim = None
        self._late_interaction_dim = None
        
        # Configuration
        self.max_tokens = settings.max_tokens_per_chunk
        self.batch_size = settings.batch_size
        
        # Initialize cache
        self.cache = EmbeddingCache() if enable_cache else None
    
    def _hash_text(self, text: str) -> str:
        """Generate hash for text caching."""
        return hashlib.sha256(text.encode()).hexdigest()
    
    def get_dense_dimension(self) -> int:
        """Get the dimension of dense embeddings."""
        if self._dense_dim is None:
            # Generate a sample embedding to get dimension
            sample = list(self.dense_model.embed(["test"]))[0]
            self._dense_dim = len(sample)
        return self._dense_dim
    
    def get_late_interaction_dimension(self) -> int:
        """Get the dimension of late interaction embeddings."""
        if self._late_interaction_dim is None:
            # Generate a sample embedding to get dimension
            sample = list(self.late_interaction_model.embed(["test"]))[0]
            self._late_interaction_dim = len(sample[0])
        return self._late_interaction_dim
    
    def create_hybrid_embedding(self, text: str) -> HybridEmbeddingResult:
        """Create all embeddings (dense, sparse, late interaction) for a single text."""
        results = self.create_hybrid_embeddings_batch([text])
        return results[0]
    
    def create_hybrid_embeddings_batch(self, texts: List[str]) -> List[HybridEmbeddingResult]:
        """Create all embeddings for multiple texts."""
        if not texts:
            return []
        
        start_time = time.time()
        
        # Preprocess texts
        processed_texts = [self._preprocess_text(text) for text in texts]
        
        # Check cache first
        results = []
        uncached_texts = []
        uncached_indices = []
        
        for i, text in enumerate(processed_texts):
            text_hash = self._hash_text(text)
            
            if self.cache:
                cached_result = self.cache.get(text_hash)
                if cached_result:
                    results.append((i, cached_result))
                    continue
            
            uncached_texts.append(text)
            uncached_indices.append(i)
        
        # Process uncached texts
        if uncached_texts:
            self.logger.debug(f"Processing {len(uncached_texts)} uncached texts")
            
            # Generate all embeddings
            dense_embeddings = list(self.dense_model.embed(uncached_texts))
            sparse_embeddings = list(self.sparse_model.embed(uncached_texts))
            late_interaction_embeddings = list(self.late_interaction_model.embed(uncached_texts))
            
            processing_time = time.time() - start_time
            
            # Create results for uncached texts
            for i, (dense, sparse, late_inter) in enumerate(zip(
                dense_embeddings, sparse_embeddings, late_interaction_embeddings
            )):
                text_hash = self._hash_text(uncached_texts[i])
                
                # Convert sparse embedding to SparseVector
                sparse_vector = SparseVector(
                    indices=sparse.indices.tolist(),
                    values=sparse.values.tolist()
                )
                
                # Convert numpy arrays to lists
                dense_list = dense.tolist() if isinstance(dense, np.ndarray) else list(dense)
                late_inter_list = late_inter.tolist() if isinstance(late_inter, np.ndarray) else [
                    v.tolist() if isinstance(v, np.ndarray) else list(v) for v in late_inter
                ]
                
                result = HybridEmbeddingResult(
                    dense_embedding=dense_list,
                    sparse_embedding=sparse_vector,
                    late_interaction_embedding=late_inter_list,
                    text_hash=text_hash,
                    processing_time=processing_time / len(uncached_texts),
                    cached=False,
                    created_at=datetime.now()
                )
                
                original_index = uncached_indices[i]
                results.append((original_index, result))
                
                # Cache the result
                if self.cache:
                    self.cache.set(text_hash, result)
        
        # Sort results by original index
        results.sort(key=lambda x: x[0])
        return [result for _, result in results]
    
    def create_query_embeddings(self, query: str) -> Dict[str, Any]:
        """Create query embeddings optimized for search."""
        query = self._preprocess_text(query)
        
        # Use query-specific embedding methods
        dense_vector = list(self.dense_model.query_embed(query))[0]
        sparse_vector = list(self.sparse_model.query_embed(query))[0]
        late_interaction_vector = list(self.late_interaction_model.query_embed(query))[0]
        
        # Convert to appropriate formats
        dense_list = dense_vector.tolist() if isinstance(dense_vector, np.ndarray) else list(dense_vector)
        late_inter_list = late_interaction_vector.tolist() if isinstance(late_interaction_vector, np.ndarray) else [
            v.tolist() if isinstance(v, np.ndarray) else list(v) for v in late_interaction_vector
        ]
        
        return {
            "dense": dense_list,
            "sparse": SparseVector(
                indices=sparse_vector.indices.tolist(),
                values=sparse_vector.values.tolist()
            ),
            "late_interaction": late_inter_list
        }
    
    def _preprocess_text(self, text: str) -> str:
        """Optimize text for embedding generation."""
        if not text:
            return ""
        
        # Remove excessive whitespace and normalize
        text = " ".join(text.split())
        
        # Truncate if too long (simple word-based truncation)
        words = text.split()
        if len(words) > self.max_tokens:
            text = " ".join(words[:self.max_tokens])
            self.logger.warning(f"Text truncated from {len(words)} to {self.max_tokens} words")
        
        return text
    
    def chunk_text(
        self, 
        text: str, 
        chunk_size: Optional[int] = None,
        overlap: Optional[int] = None
    ) -> List[str]:
        """Split text into chunks for embedding."""
        if not text:
            return []
        
        chunk_size = chunk_size or self.max_tokens
        overlap = overlap or self.settings.chunk_overlap_tokens
        
        # Simple word-based chunking
        words = text.split()
        
        if len(words) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)
            chunks.append(chunk_text)
            
            # Move start position with overlap
            start = end - overlap
            if start >= len(words):
                break
        
        self.logger.debug(f"Split text into {len(chunks)} chunks")
        return chunks
    
    async def create_embedding(self, text: str) -> EmbeddingResult:
        """Create dense embedding for a single text (backward compatibility)."""
        start_time = time.time()
        text = self._preprocess_text(text)
        text_hash = self._hash_text(text)
        
        dense_embedding = list(self.dense_model.embed([text]))[0]
        dense_list = dense_embedding.tolist() if isinstance(dense_embedding, np.ndarray) else list(dense_embedding)
        
        return EmbeddingResult(
            embedding=dense_list,
            token_count=len(text.split()),
            processing_time=time.time() - start_time,
            text_hash=text_hash,
            model_used=self.settings.dense_embedding_model,
            cached=False,
            created_at=datetime.now()
        )
    
    async def create_embeddings_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        """Create dense embeddings for multiple texts (backward compatibility)."""
        if not texts:
            return []
        
        start_time = time.time()
        processed_texts = [self._preprocess_text(text) for text in texts]
        
        dense_embeddings = list(self.dense_model.embed(processed_texts))
        processing_time = time.time() - start_time
        
        results = []
        for i, dense in enumerate(dense_embeddings):
            text_hash = self._hash_text(processed_texts[i])
            dense_list = dense.tolist() if isinstance(dense, np.ndarray) else list(dense)
            
            results.append(EmbeddingResult(
                embedding=dense_list,
                token_count=len(processed_texts[i].split()),
                processing_time=processing_time / len(texts),
                text_hash=text_hash,
                model_used=self.settings.dense_embedding_model,
                cached=False,
                created_at=datetime.now()
            ))
        
        return results
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get embedding cache statistics."""
        if self.cache:
            return self.cache.get_stats()
        return {"cache_enabled": False}
    
    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        if self.cache:
            self.cache.clear()
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded models."""
        return {
            "dense_model": self.settings.dense_embedding_model,
            "dense_dimension": self.get_dense_dimension(),
            "sparse_model": self.settings.sparse_embedding_model,
            "late_interaction_model": self.settings.late_interaction_model,
            "late_interaction_dimension": self.get_late_interaction_dimension(),
            "batch_size": self.batch_size,
            "max_tokens": self.max_tokens
        }

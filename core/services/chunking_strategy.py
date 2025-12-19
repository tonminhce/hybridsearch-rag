"""
Advanced Semantic Chunking Strategy for Production-Grade RAG.

This module provides intelligent text chunking that:
1. Preserves semantic boundaries (sentences, paragraphs)
2. Uses sentence embeddings to find optimal split points
3. Maintains context coherence within chunks
4. Supports hierarchical document structure

Key improvements over simple word-based chunking:
- Never splits mid-sentence
- Groups semantically related sentences together
- Considers paragraph structure and formatting
- Supports multiple languages (Vietnamese + English)
"""

import re
import logging
from typing import List, Dict, Any, Optional, Tuple, Generator
from dataclasses import dataclass, field
from enum import Enum
import numpy as np


class ChunkingStrategy(str, Enum):
    """Available chunking strategies."""
    FIXED_SIZE = "fixed_size"           # Traditional fixed-size chunking
    SENTENCE = "sentence"                # Sentence-boundary chunking
    PARAGRAPH = "paragraph"              # Paragraph-boundary chunking  
    SEMANTIC = "semantic"                # Semantic similarity-based
    HIERARCHICAL = "hierarchical"        # Multi-level hierarchical


@dataclass
class SemanticBoundary:
    """Represents a potential chunk boundary with semantic score."""
    position: int                        # Character position
    sentence_index: int                  # Sentence index
    boundary_type: str                   # "sentence", "paragraph", "section"
    semantic_score: float = 0.0          # How good this split point is (0-1)
    text_before: str = ""                # Preview text before boundary
    text_after: str = ""                 # Preview text after boundary


@dataclass  
class AdvancedPDFChunk:
    """Enhanced chunk with semantic metadata."""
    content: str
    chunk_id: str
    chunk_index: int
    
    # Semantic info
    semantic_coherence_score: float      # How coherent is this chunk (0-1)
    topic_keywords: List[str]            # Extracted keywords
    
    # Location info
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    
    # Context info
    chapter_title: Optional[str] = None
    section_title: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    
    # Overlap context
    context_before: Optional[str] = None
    context_after: Optional[str] = None
    
    # Stats
    sentence_count: int = 0
    word_count: int = 0
    char_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "content": self.content,
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "semantic_coherence_score": self.semantic_coherence_score,
            "topic_keywords": self.topic_keywords,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "chapter_title": self.chapter_title,
            "section_title": self.section_title,
            "context_before": self.context_before,
            "context_after": self.context_after,
            "sentence_count": self.sentence_count,
            "word_count": self.word_count,
            "char_count": self.char_count,
        }


class SentenceTokenizer:
    """
    Production-grade sentence tokenizer supporting multiple languages.
    
    Handles edge cases:
    - Abbreviations (Dr., Mr., etc.)
    - Numbers with decimals (3.14)
    - URLs and emails
    - Quoted speech
    - Vietnamese punctuation
    """
    
    # Common abbreviations that don't end sentences
    ABBREVIATIONS = {
        'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'vs', 'etc', 'inc',
        'ltd', 'corp', 'eg', 'ie', 'cf', 'al', 'vol', 'no', 'pp', 'ch',
        'fig', 'tab', 'sec', 'jan', 'feb', 'mar', 'apr', 'jun', 'jul',
        'aug', 'sep', 'oct', 'nov', 'dec', 'st', 'nd', 'rd', 'th',
        # Vietnamese
        'tp', 'tx', 'ths', 'ts', 'pgs', 'gs', 'cn', 'ks', 'bs', 'ds',
    }
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Sentence ending patterns
        self.sentence_end_pattern = re.compile(
            r'(?<=[.!?])\s+(?=[A-ZÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ])'
        )
        
        # Pattern to protect abbreviations
        self.abbreviation_pattern = re.compile(
            r'\b(' + '|'.join(self.ABBREVIATIONS) + r')\.\s+',
            re.IGNORECASE
        )
    
    def tokenize(self, text: str) -> List[str]:
        """Split text into sentences with proper boundary detection."""
        if not text or not text.strip():
            return []
        
        # Normalize whitespace
        text = ' '.join(text.split())
        
        # Protect abbreviations by replacing periods temporarily
        protected_text = text
        abbrev_markers = []
        
        for match in self.abbreviation_pattern.finditer(text):
            marker = f"__ABBREV_{len(abbrev_markers)}__"
            abbrev_markers.append((marker, match.group()))
            protected_text = protected_text.replace(match.group(), marker + " ")
        
        # Split on sentence boundaries
        sentences = self.sentence_end_pattern.split(protected_text)
        
        # Restore abbreviations
        restored_sentences = []
        for sent in sentences:
            for marker, original in abbrev_markers:
                sent = sent.replace(marker + " ", original)
            sent = sent.strip()
            if sent:
                restored_sentences.append(sent)
        
        # Handle edge cases where no split occurred
        if len(restored_sentences) <= 1 and text:
            # Fallback: split on any sentence-ending punctuation
            fallback_pattern = re.compile(r'(?<=[.!?])\s+')
            sentences = fallback_pattern.split(text)
            return [s.strip() for s in sentences if s.strip()]
        
        return restored_sentences
    
    def get_sentence_boundaries(self, text: str) -> List[Tuple[int, int]]:
        """Get (start, end) character positions for each sentence."""
        sentences = self.tokenize(text)
        boundaries = []
        pos = 0
        
        for sent in sentences:
            start = text.find(sent, pos)
            if start == -1:
                start = pos
            end = start + len(sent)
            boundaries.append((start, end))
            pos = end
        
        return boundaries


class SemanticChunker:
    """
    Production-grade semantic chunker that creates coherent chunks.
    
    Strategy:
    1. Split text into sentences
    2. Compute semantic similarity between adjacent sentences
    3. Find optimal split points where similarity is lowest
    4. Create chunks respecting size constraints
    5. Add overlap for context continuity
    
    This ensures:
    - Chunks are semantically coherent
    - No mid-sentence splits
    - Optimal trade-off between chunk size and coherence
    """
    
    def __init__(
        self,
        target_chunk_size: int = 500,        # Target words per chunk
        max_chunk_size: int = 750,           # Hard limit
        min_chunk_size: int = 100,           # Minimum viable chunk
        overlap_sentences: int = 2,          # Sentences to overlap
        similarity_threshold: float = 0.5,   # Below this = good split point
        embedding_model: Optional[Any] = None  # For semantic similarity
    ):
        self.target_chunk_size = target_chunk_size
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap_sentences = overlap_sentences
        self.similarity_threshold = similarity_threshold
        self.embedding_model = embedding_model
        
        self.sentence_tokenizer = SentenceTokenizer()
        self.logger = logging.getLogger(__name__)
    
    def chunk_text(
        self,
        text: str,
        chapter_title: Optional[str] = None,
        page_info: Optional[Dict[str, int]] = None
    ) -> List[AdvancedPDFChunk]:
        """
        Create semantic chunks from text.
        
        Args:
            text: Full text to chunk
            chapter_title: Optional chapter/section title for context
            page_info: Optional dict with page_start, page_end
        
        Returns:
            List of AdvancedPDFChunk with semantic metadata
        """
        if not text or not text.strip():
            return []
        
        # Step 1: Split into sentences
        sentences = self.sentence_tokenizer.tokenize(text)
        
        if not sentences:
            return []
        
        self.logger.debug(f"Split text into {len(sentences)} sentences")
        
        # Step 2: Find optimal chunk boundaries
        if self.embedding_model:
            boundaries = self._find_semantic_boundaries(sentences)
        else:
            boundaries = self._find_structural_boundaries(sentences)
        
        # Step 3: Create chunks from boundaries
        chunks = self._create_chunks_from_boundaries(
            sentences, 
            boundaries,
            chapter_title,
            page_info
        )
        
        # Step 4: Add overlap context
        chunks = self._add_overlap_context(chunks)
        
        self.logger.info(f"Created {len(chunks)} semantic chunks")
        return chunks
    
    def _find_structural_boundaries(
        self, 
        sentences: List[str]
    ) -> List[int]:
        """
        Find chunk boundaries using structural cues (without embeddings).
        
        Uses heuristics:
        - Paragraph breaks (empty lines)
        - Topic shifts (indicated by transition words)
        - Size constraints
        """
        boundaries = []
        current_size = 0
        
        # Transition words that indicate topic shifts
        transition_words = {
            'however', 'therefore', 'moreover', 'furthermore', 'nevertheless',
            'consequently', 'meanwhile', 'subsequently', 'additionally',
            'in contrast', 'on the other hand', 'as a result', 'for example',
            'in conclusion', 'to summarize', 'first', 'second', 'third',
            'finally', 'next', 'then', 'now', 'today', 'currently',
            # Vietnamese
            'tuy nhiên', 'vì vậy', 'ngoài ra', 'hơn nữa', 'do đó',
            'kết quả là', 'trong khi đó', 'tiếp theo', 'thêm vào đó',
            'ngược lại', 'ví dụ', 'kết luận', 'tóm lại', 'đầu tiên',
            'thứ hai', 'thứ ba', 'cuối cùng', 'tiếp đó', 'bây giờ',
        }
        
        for i, sentence in enumerate(sentences):
            word_count = len(sentence.split())
            current_size += word_count
            
            # Check for structural boundary indicators
            is_topic_shift = any(
                sentence.lower().startswith(tw) 
                for tw in transition_words
            )
            
            is_paragraph_start = (
                i > 0 and 
                (sentences[i-1].endswith('\n\n') or 
                 sentence.startswith('\n') or
                 sentence.startswith('   '))  # Indentation
            )
            
            # Decide if this is a good boundary
            at_target = current_size >= self.target_chunk_size
            over_max = current_size >= self.max_chunk_size
            good_break_point = is_topic_shift or is_paragraph_start
            
            if over_max or (at_target and good_break_point):
                boundaries.append(i + 1)  # Boundary after this sentence
                current_size = 0
        
        return boundaries
    
    def _find_semantic_boundaries(
        self, 
        sentences: List[str]
    ) -> List[int]:
        """
        Find optimal chunk boundaries using semantic similarity.
        
        Computes embeddings for each sentence and finds points where
        adjacent sentence similarity drops significantly.
        """
        if len(sentences) <= 1:
            return []
        
        # Get embeddings for all sentences
        try:
            embeddings = list(self.embedding_model.embed(sentences))
            embeddings = [np.array(e) for e in embeddings]
        except Exception as e:
            self.logger.warning(f"Embedding failed, falling back to structural: {e}")
            return self._find_structural_boundaries(sentences)
        
        # Compute similarity between adjacent sentences
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = self._cosine_similarity(embeddings[i], embeddings[i + 1])
            similarities.append(sim)
        
        # Find low-similarity points (good split candidates)
        boundaries = []
        current_size = 0
        
        for i, (sentence, sim) in enumerate(zip(sentences[:-1], similarities)):
            word_count = len(sentence.split())
            current_size += word_count
            
            # Good boundary if similarity is low and size is appropriate
            is_good_split = sim < self.similarity_threshold
            at_target = current_size >= self.target_chunk_size
            over_max = current_size >= self.max_chunk_size
            
            if over_max or (at_target and is_good_split):
                boundaries.append(i + 1)
                current_size = 0
        
        return boundaries
    
    def _cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(v1, v2) / (norm1 * norm2))
    
    def _create_chunks_from_boundaries(
        self,
        sentences: List[str],
        boundaries: List[int],
        chapter_title: Optional[str],
        page_info: Optional[Dict[str, int]]
    ) -> List[AdvancedPDFChunk]:
        """Create chunk objects from sentence boundaries."""
        chunks = []
        
        # Add start and end boundaries
        all_boundaries = [0] + boundaries + [len(sentences)]
        
        char_pos = 0
        
        for i in range(len(all_boundaries) - 1):
            start_idx = all_boundaries[i]
            end_idx = all_boundaries[i + 1]
            
            chunk_sentences = sentences[start_idx:end_idx]
            content = ' '.join(chunk_sentences)
            
            if not content.strip():
                continue
            
            # Extract simple keywords (top nouns/phrases)
            keywords = self._extract_keywords(content)
            
            # Calculate coherence score (placeholder - would use embeddings)
            coherence_score = self._calculate_coherence(chunk_sentences)
            
            # Page info estimation
            page_start = page_info.get('page_start', 1) if page_info else 1
            page_end = page_info.get('page_end', 1) if page_info else 1
            
            chunk = AdvancedPDFChunk(
                content=content,
                chunk_id=f"chunk_{i}",
                chunk_index=i,
                semantic_coherence_score=coherence_score,
                topic_keywords=keywords,
                page_start=page_start,
                page_end=page_end,
                char_start=char_pos,
                char_end=char_pos + len(content),
                chapter_title=chapter_title,
                sentence_count=len(chunk_sentences),
                word_count=len(content.split()),
                char_count=len(content)
            )
            
            chunks.append(chunk)
            char_pos += len(content) + 1
        
        return chunks
    
    def _add_overlap_context(
        self, 
        chunks: List[AdvancedPDFChunk]
    ) -> List[AdvancedPDFChunk]:
        """Add context from adjacent chunks for continuity."""
        for i, chunk in enumerate(chunks):
            # Context from previous chunk (last N sentences)
            if i > 0:
                prev_content = chunks[i - 1].content
                prev_sentences = self.sentence_tokenizer.tokenize(prev_content)
                if prev_sentences:
                    overlap = ' '.join(prev_sentences[-self.overlap_sentences:])
                    chunk.context_before = overlap[:500]  # Limit size
            
            # Context from next chunk (first N sentences)  
            if i < len(chunks) - 1:
                next_content = chunks[i + 1].content
                next_sentences = self.sentence_tokenizer.tokenize(next_content)
                if next_sentences:
                    overlap = ' '.join(next_sentences[:self.overlap_sentences])
                    chunk.context_after = overlap[:500]
        
        return chunks
    
    def _extract_keywords(self, text: str, top_k: int = 5) -> List[str]:
        """Extract top keywords from text using simple TF approach."""
        # Simple word frequency approach
        words = re.findall(r'\b[a-zA-Zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]{4,}\b', text.lower())
        
        # Remove stopwords
        stopwords = {
            'that', 'this', 'with', 'from', 'have', 'been', 'were', 'will',
            'would', 'could', 'should', 'their', 'there', 'which', 'about',
            'when', 'where', 'what', 'also', 'more', 'some', 'they', 'them',
            'these', 'those', 'being', 'other', 'into', 'only', 'than',
            'then', 'just', 'such', 'most', 'very', 'each', 'your', 'over',
            # Vietnamese stopwords
            'của', 'và', 'trong', 'được', 'là', 'cho', 'với', 'các', 'này',
            'đã', 'có', 'một', 'những', 'để', 'theo', 'như', 'khi', 'từ',
            'về', 'không', 'cũng', 'còn', 'vào', 'nhiều', 'nên', 'bằng',
        }
        
        filtered = [w for w in words if w not in stopwords]
        
        # Count frequencies
        freq = {}
        for word in filtered:
            freq[word] = freq.get(word, 0) + 1
        
        # Return top-k
        sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, _ in sorted_words[:top_k]]
    
    def _calculate_coherence(self, sentences: List[str]) -> float:
        """Calculate semantic coherence of a chunk (0-1)."""
        if len(sentences) <= 1:
            return 1.0
        
        if not self.embedding_model:
            # Without embeddings, use simple heuristic
            # More sentences = potentially less coherent
            return max(0.5, 1.0 - (len(sentences) - 1) * 0.05)
        
        try:
            # With embeddings, compute average pairwise similarity
            embeddings = list(self.embedding_model.embed(sentences))
            embeddings = [np.array(e) for e in embeddings]
            
            total_sim = 0
            count = 0
            
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    total_sim += self._cosine_similarity(embeddings[i], embeddings[j])
                    count += 1
            
            return total_sim / count if count > 0 else 1.0
            
        except Exception:
            return 0.7  # Default moderate coherence


class RecursiveChunker:
    """
    Hierarchical recursive chunker for large documents.
    
    Creates a tree structure:
    - Level 0: Document summary
    - Level 1: Section summaries  
    - Level 2: Paragraph chunks
    - Level 3: Fine-grained chunks (if needed)
    
    This enables:
    - Multi-granularity search
    - Context-aware retrieval
    - Better handling of long documents
    """
    
    def __init__(
        self,
        levels: int = 3,
        size_ratios: List[float] = None  # Size ratio for each level
    ):
        self.levels = levels
        self.size_ratios = size_ratios or [4.0, 2.0, 1.0]  # Each level is 2x smaller
        self.logger = logging.getLogger(__name__)
    
    def chunk_document(
        self,
        text: str,
        base_chunk_size: int = 500
    ) -> Dict[int, List[AdvancedPDFChunk]]:
        """
        Create multi-level chunks.
        
        Returns:
            Dict mapping level -> list of chunks at that level
        """
        result = {}
        
        for level in range(self.levels):
            chunk_size = int(base_chunk_size * self.size_ratios[level])
            chunker = SemanticChunker(
                target_chunk_size=chunk_size,
                max_chunk_size=int(chunk_size * 1.5),
                min_chunk_size=int(chunk_size * 0.2)
            )
            
            chunks = chunker.chunk_text(text)
            
            # Update chunk IDs to include level
            for chunk in chunks:
                chunk.chunk_id = f"L{level}_{chunk.chunk_id}"
            
            result[level] = chunks
            self.logger.debug(f"Level {level}: {len(chunks)} chunks (size ~{chunk_size})")
        
        return result


# Utility functions

def chunk_for_embedding(
    text: str,
    max_tokens: int = 512,
    overlap_tokens: int = 50
) -> List[str]:
    """
    Quick utility to chunk text for embedding with token limits.
    Uses sentence-aware splitting.
    """
    chunker = SemanticChunker(
        target_chunk_size=max_tokens,
        max_chunk_size=max_tokens,
        min_chunk_size=50,
        overlap_sentences=1
    )
    
    chunks = chunker.chunk_text(text)
    return [chunk.content for chunk in chunks]


def estimate_chunk_count(text: str, chunk_size: int = 500) -> int:
    """Estimate how many chunks a text will produce."""
    word_count = len(text.split())
    return max(1, word_count // chunk_size)

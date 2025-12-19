"""
Advanced Text Preprocessing for Production-Grade Embeddings.

This module provides comprehensive text preprocessing to improve embedding quality:
1. Noise removal (headers, footers, page numbers, artifacts)
2. Unicode normalization and encoding fixes
3. Language-specific processing (Vietnamese + English)
4. Content quality filtering
5. Deduplication

Clean text → Better embeddings → Better retrieval
"""

import re
import logging
import unicodedata
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
from enum import Enum
import hashlib


class PreprocessingStrategy(str, Enum):
    """Preprocessing intensity levels."""
    MINIMAL = "minimal"         # Basic cleanup only
    MODERATE = "moderate"       # Standard preprocessing
    AGGRESSIVE = "aggressive"   # Heavy cleanup for noisy documents


@dataclass
class PreprocessingResult:
    """Result of text preprocessing."""
    cleaned_text: str
    original_length: int
    cleaned_length: int
    removed_items: Dict[str, int]    # What was removed and count
    quality_score: float              # 0-1, higher is better
    warnings: List[str]
    

class TextPreprocessor:
    """
    Production-grade text preprocessor for embedding optimization.
    
    Handles common issues in PDFs:
    - Page headers/footers
    - Page numbers
    - Hyphenation across lines
    - OCR artifacts
    - Excessive whitespace
    - Encoding issues
    """
    
    def __init__(self, strategy: PreprocessingStrategy = PreprocessingStrategy.MODERATE):
        self.strategy = strategy
        self.logger = logging.getLogger(__name__)
        
        # Compile regex patterns for efficiency
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Pre-compile regex patterns for performance."""
        
        # Page number patterns
        self.page_number_patterns = [
            re.compile(r'^\s*\d{1,4}\s*$', re.MULTILINE),
            re.compile(r'^\s*-\s*\d{1,4}\s*-\s*$', re.MULTILINE),
            re.compile(r'^\s*Page\s+\d+\s*$', re.MULTILINE | re.IGNORECASE),
            re.compile(r'^\s*Trang\s+\d+\s*$', re.MULTILINE | re.IGNORECASE),
            re.compile(r'\[\s*\d+\s*\]'),  # [123] citations
        ]
        
        # Header/footer patterns (repeated text)
        self.header_footer_patterns = [
            re.compile(r'^.{5,50}$\n', re.MULTILINE),  # Short standalone lines
        ]
        
        # OCR artifact patterns
        self.ocr_artifact_patterns = [
            re.compile(r'[|l]{3,}'),          # Multiple pipes/l
            re.compile(r'[_]{5,}'),           # Long underscores
            re.compile(r'[.]{5,}'),           # Long dots
            re.compile(r'[\*]{5,}'),          # Long asterisks
            re.compile(r'[~]{3,}'),           # Tildes
            re.compile(r'[#]{3,}'),           # Hash symbols
            re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f]'),  # Control chars
        ]
        
        # Hyphenation pattern (word split across lines)
        self.hyphenation_pattern = re.compile(r'(\w+)-\s*\n\s*(\w+)')
        
        # Multiple whitespace
        self.whitespace_pattern = re.compile(r'[ \t]+')
        self.newline_pattern = re.compile(r'\n{3,}')
        
        # URL pattern
        self.url_pattern = re.compile(
            r'https?://[^\s<>"{}|\\^`\[\]]+|www\.[^\s<>"{}|\\^`\[\]]+'
        )
        
        # Email pattern
        self.email_pattern = re.compile(r'[\w.-]+@[\w.-]+\.\w+')
        
        # Vietnamese-specific: Tone mark normalization
        self.vietnamese_composed = True  # Use composed Unicode
    
    def preprocess(self, text: str) -> PreprocessingResult:
        """
        Apply full preprocessing pipeline.
        
        Args:
            text: Raw text to preprocess
            
        Returns:
            PreprocessingResult with cleaned text and metadata
        """
        if not text:
            return PreprocessingResult(
                cleaned_text="",
                original_length=0,
                cleaned_length=0,
                removed_items={},
                quality_score=0.0,
                warnings=["Empty input text"]
            )
        
        original_length = len(text)
        removed_items = {}
        warnings = []
        
        # Step 1: Unicode normalization
        text = self._normalize_unicode(text)
        
        # Step 2: Fix encoding issues
        text = self._fix_encoding(text)
        
        # Step 3: Remove artifacts based on strategy
        if self.strategy in [PreprocessingStrategy.MODERATE, PreprocessingStrategy.AGGRESSIVE]:
            text, count = self._remove_page_numbers(text)
            removed_items['page_numbers'] = count
            
            text, count = self._remove_ocr_artifacts(text)
            removed_items['ocr_artifacts'] = count
        
        if self.strategy == PreprocessingStrategy.AGGRESSIVE:
            text, count = self._remove_headers_footers(text)
            removed_items['headers_footers'] = count
            
            text, count = self._remove_urls_emails(text)
            removed_items['urls_emails'] = count
        
        # Step 4: Fix hyphenation
        text, count = self._fix_hyphenation(text)
        removed_items['hyphenation_fixes'] = count
        
        # Step 5: Normalize whitespace
        text = self._normalize_whitespace(text)
        
        # Step 6: Quality assessment
        quality_score = self._calculate_quality(text)
        
        if quality_score < 0.3:
            warnings.append("Low quality text detected - may produce poor embeddings")
        
        cleaned_length = len(text)
        reduction_pct = (1 - cleaned_length / original_length) * 100 if original_length > 0 else 0
        
        self.logger.debug(
            f"Preprocessing: {original_length} -> {cleaned_length} chars "
            f"({reduction_pct:.1f}% reduction)"
        )
        
        return PreprocessingResult(
            cleaned_text=text,
            original_length=original_length,
            cleaned_length=cleaned_length,
            removed_items=removed_items,
            quality_score=quality_score,
            warnings=warnings
        )
    
    def _normalize_unicode(self, text: str) -> str:
        """Normalize Unicode to consistent form."""
        # Use NFC (Composed) for Vietnamese compatibility
        text = unicodedata.normalize('NFC', text)
        return text
    
    def _fix_encoding(self, text: str) -> str:
        """Fix common encoding issues."""
        # Replace common mojibake patterns
        replacements = {
            'â€™': "'",
            'â€œ': '"',
            'â€': '"',
            'â€"': '—',
            'â€"': '–',
            'Ã¡': 'á',
            'Ã ': 'à',
            'Ã£': 'ã',
            'Ã¢': 'â',
            'Ã©': 'é',
            'Ã¨': 'è',
            'Ãª': 'ê',
            'Ã­': 'í',
            'Ã¬': 'ì',
            'Ã³': 'ó',
            'Ã²': 'ò',
            'Ãµ': 'õ',
            'Ã´': 'ô',
            'Ãº': 'ú',
            'Ã¹': 'ù',
            'Å©': 'ũ',
            'Æ¡': 'ơ',
            'Æ°': 'ư',
            'Ä': 'đ',
            '\ufeff': '',       # BOM
            '\u200b': '',       # Zero-width space
            '\u200c': '',       # Zero-width non-joiner
            '\u200d': '',       # Zero-width joiner
            '\xa0': ' ',        # Non-breaking space
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        return text
    
    def _remove_page_numbers(self, text: str) -> Tuple[str, int]:
        """Remove page numbers."""
        count = 0
        for pattern in self.page_number_patterns:
            matches = pattern.findall(text)
            count += len(matches)
            text = pattern.sub('', text)
        return text, count
    
    def _remove_ocr_artifacts(self, text: str) -> Tuple[str, int]:
        """Remove OCR artifacts and noise."""
        count = 0
        for pattern in self.ocr_artifact_patterns:
            matches = pattern.findall(text)
            count += len(matches)
            text = pattern.sub(' ', text)
        return text, count
    
    def _remove_headers_footers(self, text: str) -> Tuple[str, int]:
        """
        Remove repeated headers/footers.
        Uses frequency analysis to detect repeated short lines.
        """
        lines = text.split('\n')
        line_counts = {}
        
        # Count line occurrences
        for line in lines:
            line_stripped = line.strip()
            if 5 <= len(line_stripped) <= 100:  # Typical header/footer length
                line_counts[line_stripped] = line_counts.get(line_stripped, 0) + 1
        
        # Lines that appear too frequently are likely headers/footers
        threshold = max(3, len(lines) // 50)  # At least 3, or 2% of lines
        repeated_lines = {line for line, count in line_counts.items() if count >= threshold}
        
        # Remove repeated lines
        filtered_lines = []
        removed_count = 0
        
        for line in lines:
            if line.strip() in repeated_lines:
                removed_count += 1
            else:
                filtered_lines.append(line)
        
        return '\n'.join(filtered_lines), removed_count
    
    def _remove_urls_emails(self, text: str) -> Tuple[str, int]:
        """Remove URLs and email addresses."""
        count = 0
        
        urls = self.url_pattern.findall(text)
        count += len(urls)
        text = self.url_pattern.sub('[URL]', text)
        
        emails = self.email_pattern.findall(text)
        count += len(emails)
        text = self.email_pattern.sub('[EMAIL]', text)
        
        return text, count
    
    def _fix_hyphenation(self, text: str) -> Tuple[str, int]:
        """Fix words split across lines with hyphens."""
        matches = self.hyphenation_pattern.findall(text)
        count = len(matches)
        
        # Join hyphenated words
        text = self.hyphenation_pattern.sub(r'\1\2', text)
        
        return text, count
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace throughout text."""
        # Replace tabs and multiple spaces with single space
        text = self.whitespace_pattern.sub(' ', text)
        
        # Replace multiple newlines with double newline (paragraph break)
        text = self.newline_pattern.sub('\n\n', text)
        
        # Strip leading/trailing whitespace from each line
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        # Final strip
        return text.strip()
    
    def _calculate_quality(self, text: str) -> float:
        """
        Calculate text quality score (0-1).
        
        Factors:
        - Character diversity
        - Word length distribution
        - Sentence structure
        - Special character ratio
        """
        if not text:
            return 0.0
        
        # Factor 1: Character diversity (penalize repeated chars)
        unique_chars = len(set(text.lower()))
        total_chars = len(text)
        char_diversity = min(1.0, unique_chars / 50)  # Normalize to ~50 unique chars
        
        # Factor 2: Word length distribution
        words = text.split()
        if words:
            avg_word_len = sum(len(w) for w in words) / len(words)
            word_len_score = 1.0 if 4 <= avg_word_len <= 8 else 0.7
        else:
            word_len_score = 0.0
        
        # Factor 3: Alphanumeric ratio
        alpha_count = sum(1 for c in text if c.isalnum())
        alpha_ratio = alpha_count / total_chars if total_chars > 0 else 0
        
        # Factor 4: Sentence indicators (periods, question marks)
        sentence_endings = text.count('.') + text.count('?') + text.count('!')
        sentence_score = min(1.0, sentence_endings / (len(words) / 15)) if words else 0
        
        # Combine factors
        quality = (
            char_diversity * 0.2 +
            word_len_score * 0.3 +
            alpha_ratio * 0.3 +
            sentence_score * 0.2
        )
        
        return min(1.0, max(0.0, quality))


class ContentDeduplicator:
    """
    Remove duplicate or near-duplicate content.
    
    Uses MinHash for efficient similarity detection.
    """
    
    def __init__(self, similarity_threshold: float = 0.9):
        self.similarity_threshold = similarity_threshold
        self.seen_hashes: Set[str] = set()
        self.logger = logging.getLogger(__name__)
    
    def _hash_content(self, text: str) -> str:
        """Create hash of normalized content."""
        # Normalize for comparison
        normalized = ' '.join(text.lower().split())
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def _shingle_hash(self, text: str, k: int = 5) -> Set[str]:
        """Create k-shingle hash set for similarity comparison."""
        words = text.lower().split()
        if len(words) < k:
            return {' '.join(words)}
        
        shingles = set()
        for i in range(len(words) - k + 1):
            shingle = ' '.join(words[i:i+k])
            shingles.add(hashlib.md5(shingle.encode()).hexdigest()[:8])
        
        return shingles
    
    def is_duplicate(self, text: str) -> bool:
        """Check if text is duplicate of previously seen content."""
        content_hash = self._hash_content(text)
        
        if content_hash in self.seen_hashes:
            return True
        
        self.seen_hashes.add(content_hash)
        return False
    
    def deduplicate_chunks(self, chunks: List[str]) -> List[str]:
        """Remove duplicate chunks from a list."""
        unique_chunks = []
        
        for chunk in chunks:
            if not self.is_duplicate(chunk):
                unique_chunks.append(chunk)
        
        removed = len(chunks) - len(unique_chunks)
        if removed > 0:
            self.logger.info(f"Removed {removed} duplicate chunks")
        
        return unique_chunks
    
    def find_near_duplicates(
        self, 
        chunks: List[str]
    ) -> List[Tuple[int, int, float]]:
        """
        Find near-duplicate chunk pairs.
        
        Returns:
            List of (idx1, idx2, similarity) tuples
        """
        shingle_sets = [self._shingle_hash(chunk) for chunk in chunks]
        duplicates = []
        
        for i in range(len(chunks)):
            for j in range(i + 1, len(chunks)):
                similarity = self._jaccard_similarity(shingle_sets[i], shingle_sets[j])
                
                if similarity >= self.similarity_threshold:
                    duplicates.append((i, j, similarity))
        
        return duplicates
    
    def _jaccard_similarity(self, set1: Set[str], set2: Set[str]) -> float:
        """Calculate Jaccard similarity between two sets."""
        if not set1 or not set2:
            return 0.0
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0
    
    def reset(self):
        """Reset the deduplicator state."""
        self.seen_hashes.clear()


class EmbeddingTextOptimizer:
    """
    Optimize text specifically for embedding models.
    
    Different embedding models have different preferences:
    - Sentence transformers: Prefer clean, complete sentences
    - Dense models: Benefit from context
    - Sparse models (BM25): Benefit from keyword preservation
    """
    
    def __init__(self, model_type: str = "sentence-transformer"):
        self.model_type = model_type
        self.logger = logging.getLogger(__name__)
    
    def optimize_for_dense_embedding(self, text: str) -> str:
        """Optimize text for dense embedding models."""
        # Ensure complete sentences
        text = self._complete_sentences(text)
        
        # Add context markers if available
        text = self._add_context_markers(text)
        
        return text
    
    def optimize_for_sparse_embedding(self, text: str) -> str:
        """Optimize text for sparse (BM25) embedding."""
        # Keep important keywords
        # Remove function words less aggressively
        # Preserve domain-specific terms
        
        # For BM25, we want to keep the original wording
        return text
    
    def optimize_for_hybrid(self, text: str) -> Tuple[str, str]:
        """
        Return both dense and sparse optimized versions.
        
        Returns:
            (dense_optimized, sparse_optimized)
        """
        dense = self.optimize_for_dense_embedding(text)
        sparse = self.optimize_for_sparse_embedding(text)
        
        return dense, sparse
    
    def _complete_sentences(self, text: str) -> str:
        """Ensure text starts and ends with complete sentences."""
        # Check if starts with lowercase (incomplete sentence)
        if text and text[0].islower():
            # Try to find first sentence start
            match = re.search(r'[.!?]\s+[A-Z]', text)
            if match:
                text = text[match.end()-1:]
        
        # Check if ends without punctuation
        if text and text[-1] not in '.!?':
            # Try to find last complete sentence
            match = re.search(r'[.!?]\s*$', text)
            if not match:
                # Find last sentence ending
                last_end = max(
                    text.rfind('.'),
                    text.rfind('!'),
                    text.rfind('?')
                )
                if last_end > len(text) * 0.5:  # Only if we keep most of text
                    text = text[:last_end + 1]
        
        return text
    
    def _add_context_markers(self, text: str) -> str:
        """Add helpful context markers for embedding."""
        # This could add markers like [DOCUMENT], [PASSAGE], etc.
        # For now, just ensure clean formatting
        return text.strip()


# Convenience functions

def clean_text_for_embedding(
    text: str, 
    strategy: PreprocessingStrategy = PreprocessingStrategy.MODERATE
) -> str:
    """Quick utility to clean text for embedding."""
    preprocessor = TextPreprocessor(strategy)
    result = preprocessor.preprocess(text)
    return result.cleaned_text


def clean_chunks_for_embedding(
    chunks: List[str],
    deduplicate: bool = True,
    strategy: PreprocessingStrategy = PreprocessingStrategy.MODERATE
) -> List[str]:
    """Clean a list of chunks for embedding."""
    preprocessor = TextPreprocessor(strategy)
    
    cleaned = []
    for chunk in chunks:
        result = preprocessor.preprocess(chunk)
        if result.cleaned_text and result.quality_score > 0.2:
            cleaned.append(result.cleaned_text)
    
    if deduplicate:
        dedup = ContentDeduplicator()
        cleaned = dedup.deduplicate_chunks(cleaned)
    
    return cleaned

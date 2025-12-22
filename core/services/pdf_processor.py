"""
PDF Processing Service for QdrantRAG with Context-Aware Chunking.

This module provides memory-efficient PDF processing with:
1. Streaming page-by-page processing (không tràn RAM)
2. Context-aware chunking with overlap (giữ context)
3. Hierarchical document structure (document → sections → chunks)
4. Chapter/section detection for books
5. Metadata enrichment for better retrieval
"""

import re
import logging
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Generator, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

import fitz  # PyMuPDF


class ChunkType(str, Enum):
    """Types of chunks for hierarchical processing."""
    DOCUMENT_SUMMARY = "document_summary"  # Tóm tắt toàn bộ document
    CHAPTER = "chapter"                     # Chapter/Section level
    PASSAGE = "passage"                     # Đoạn văn chính
    CHUNK = "chunk"                         # Chunk nhỏ nhất với overlap


@dataclass
class PDFChunk:
    """Represents a chunk extracted from PDF with rich metadata."""
    content: str
    chunk_type: ChunkType
    chunk_index: int
    
    # Location info
    page_start: int
    page_end: int
    
    # Context info (giải quyết vấn đề mất context)
    chapter_title: Optional[str] = None
    section_title: Optional[str] = None
    parent_chunk_id: Optional[str] = None  # Link to parent for hierarchy
    
    # Context window (overlap)
    context_before: Optional[str] = None  # Text từ chunk trước
    context_after: Optional[str] = None   # Text từ chunk sau
    
    # Metadata
    word_count: int = 0
    char_count: int = 0
    
    def get_content_with_context(self) -> str:
        """Get chunk content với context prefix để giữ ngữ cảnh."""
        parts = []
        
        # Add location context
        if self.chapter_title:
            parts.append(f"[Chapter: {self.chapter_title}]")
        if self.section_title:
            parts.append(f"[Section: {self.section_title}]")
        
        # Add overlap context
        if self.context_before:
            parts.append(f"[Previous: ...{self.context_before[-100:]}]")
        
        parts.append(self.content)
        
        return " ".join(parts)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "content": self.content,
            "content_with_context": self.get_content_with_context(),
            "chunk_type": self.chunk_type.value,
            "chunk_index": self.chunk_index,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "chapter_title": self.chapter_title,
            "section_title": self.section_title,
            "parent_chunk_id": self.parent_chunk_id,
            "word_count": self.word_count,
            "char_count": self.char_count,
        }


@dataclass
class PDFDocument:
    """Represents a processed PDF document."""
    file_path: str
    title: str
    author: Optional[str]
    total_pages: int
    total_words: int
    total_chars: int
    
    # Detected structure
    chapters: List[Dict[str, Any]] = field(default_factory=list)
    
    # Processing metadata
    processed_at: datetime = field(default_factory=datetime.now)
    processing_version: str = "2.0"


class PDFProcessor:
    """
    Memory-efficient PDF processor with context-aware chunking.
    
    Chiến lược chống mất context:
    1. Overlapping chunks: Mỗi chunk chứa 20% text từ chunk trước
    2. Hierarchical: Document → Chapter → Section → Chunk
    3. Context prefix: Thêm chapter/section title vào mỗi chunk
    4. Sliding window: Window trượt với overlap
    """
    
    def __init__(
        self,
        chunk_size: int = 500,           # Số từ mỗi chunk
        chunk_overlap: int = 100,         # Số từ overlap (20%)
        min_chunk_size: int = 50,         # Chunk tối thiểu
        detect_chapters: bool = True,     # Tự động detect chapter
        include_page_context: bool = True # Thêm page number vào context
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.detect_chapters = detect_chapters
        self.include_page_context = include_page_context
        self.logger = logging.getLogger(__name__)
        
        # Patterns for chapter detection (tiếng Anh và tiếng Việt)
        self.chapter_patterns = [
            r'^Chapter\s+(\d+|[IVXLCDM]+)',  # Chapter 1, Chapter IV
            r'^CHAPTER\s+(\d+|[IVXLCDM]+)',
            r'^Part\s+(\d+|[IVXLCDM]+)',
            r'^PART\s+(\d+|[IVXLCDM]+)',
            r'^Section\s+(\d+)',
            r'^Chương\s+(\d+)',              # Vietnamese
            r'^Phần\s+(\d+)',
            r'^\d+\.\s+[A-Z]',               # "1. Title"
        ]
    
    def process_pdf_streaming(
        self, 
        pdf_path: Path,
        batch_size: int = 10  # Xử lý 10 pages mỗi lần để tiết kiệm RAM
    ) -> Generator[List[PDFChunk], None, PDFDocument]:
        """
        Stream process PDF page by page để không tràn RAM.
        
        Yields batches of chunks, returns PDFDocument at the end.
        
        Usage:
            processor = PDFProcessor()
            gen = processor.process_pdf_streaming(Path("book.pdf"))
            
            for chunk_batch in gen:
                # Process each batch
                process_chunks(chunk_batch)
            
            # Get final document info (after iteration)
        """
        self.logger.info(f"Starting streaming PDF processing: {pdf_path}")
        
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        
        # Extract metadata
        metadata = doc.metadata
        title = metadata.get("title", pdf_path.stem)
        author = metadata.get("author")
        
        self.logger.info(f"PDF: {title}, {total_pages} pages")
        
        # Process state
        current_chapter = None
        current_section = None
        all_text_buffer = []  # Buffer for sliding window
        chunk_index = 0
        total_words = 0
        total_chars = 0
        chapters_detected = []
        
        # Process pages in batches
        for page_batch_start in range(0, total_pages, batch_size):
            page_batch_end = min(page_batch_start + batch_size, total_pages)
            batch_chunks = []
            
            for page_num in range(page_batch_start, page_batch_end):
                page = doc[page_num]
                page_text = page.get_text("text")
                
                if not page_text.strip():
                    continue
                
                total_chars += len(page_text)
                
                # Detect chapter headers
                if self.detect_chapters:
                    chapter_match = self._detect_chapter(page_text)
                    if chapter_match:
                        current_chapter = chapter_match
                        chapters_detected.append({
                            "title": current_chapter,
                            "page": page_num + 1
                        })
                        self.logger.debug(f"Detected chapter: {current_chapter} at page {page_num + 1}")
                
                # Add to buffer with page info
                all_text_buffer.append({
                    "text": page_text,
                    "page": page_num + 1,
                    "chapter": current_chapter
                })
                
                # Create chunks when buffer is large enough
                buffer_text = " ".join([b["text"] for b in all_text_buffer])
                buffer_words = buffer_text.split()
                
                while len(buffer_words) >= self.chunk_size + self.chunk_overlap:
                    # Extract chunk with overlap
                    chunk_words = buffer_words[:self.chunk_size]
                    chunk_text = " ".join(chunk_words)
                    
                    # Get context from previous chunk
                    context_before = None
                    if chunk_index > 0 and len(buffer_words) > self.chunk_size:
                        # Last N words before this chunk
                        context_before = " ".join(buffer_words[:self.chunk_overlap])
                    
                    # Get page range for this chunk
                    page_start, page_end = self._get_page_range_for_chunk(
                        chunk_text, all_text_buffer
                    )
                    
                    chunk = PDFChunk(
                        content=chunk_text,
                        chunk_type=ChunkType.CHUNK,
                        chunk_index=chunk_index,
                        page_start=page_start,
                        page_end=page_end,
                        chapter_title=current_chapter,
                        context_before=context_before,
                        word_count=len(chunk_words),
                        char_count=len(chunk_text)
                    )
                    
                    batch_chunks.append(chunk)
                    chunk_index += 1
                    total_words += len(chunk_words)
                    
                    # Slide window (keep overlap)
                    buffer_words = buffer_words[self.chunk_size - self.chunk_overlap:]
                    
                    # Update buffer to match
                    remaining_text = " ".join(buffer_words)
                    all_text_buffer = [{
                        "text": remaining_text,
                        "page": page_end,
                        "chapter": current_chapter
                    }]
            
            # Yield batch if not empty
            if batch_chunks:
                yield batch_chunks
        
        # Process remaining buffer
        if all_text_buffer:
            remaining_text = " ".join([b["text"] for b in all_text_buffer])
            remaining_words = remaining_text.split()
            
            if len(remaining_words) >= self.min_chunk_size:
                page_start = all_text_buffer[0]["page"]
                page_end = all_text_buffer[-1]["page"]
                
                final_chunk = PDFChunk(
                    content=remaining_text,
                    chunk_type=ChunkType.CHUNK,
                    chunk_index=chunk_index,
                    page_start=page_start,
                    page_end=page_end,
                    chapter_title=current_chapter,
                    word_count=len(remaining_words),
                    char_count=len(remaining_text)
                )
                
                yield [final_chunk]
                total_words += len(remaining_words)
        
        doc.close()
        
        # Return document info
        return PDFDocument(
            file_path=str(pdf_path),
            title=title,
            author=author,
            total_pages=total_pages,
            total_words=total_words,
            total_chars=total_chars,
            chapters=chapters_detected
        )
    
    def process_pdf_hierarchical(
        self, 
        pdf_path: Path,
        create_summaries: bool = True
    ) -> Tuple[PDFDocument, List[PDFChunk]]:
        """
        Process PDF with hierarchical chunking strategy.
        
        Tạo cấu trúc 3 cấp:
        1. Document summary (tóm tắt toàn bộ sách)
        2. Chapter summaries (tóm tắt từng chapter)
        3. Passage chunks (chunks nhỏ với overlap)
        
        Khi search:
        - Query match document summary → trả về overview
        - Query match chapter → trả về chapter context
        - Query match passage → trả về passage + link to chapter
        """
        self.logger.info(f"Hierarchical processing: {pdf_path}")
        
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        
        # Extract metadata
        metadata = doc.metadata
        title = metadata.get("title", pdf_path.stem)
        author = metadata.get("author")
        
        all_chunks = []
        chapters = []
        current_chapter_text = []
        current_chapter_name = None
        current_chapter_start_page = 1
        chunk_index = 0
        total_words = 0
        total_chars = 0
        
        # First pass: Extract all text and detect chapters
        all_pages_text = []
        
        for page_num in range(total_pages):
            page = doc[page_num]
            page_text = page.get_text("text")
            all_pages_text.append({
                "text": page_text,
                "page": page_num + 1
            })
            
            total_chars += len(page_text)
            
            # Detect chapter
            chapter_match = self._detect_chapter(page_text)
            
            if chapter_match and page_num > 0:  # New chapter detected
                # Save previous chapter
                if current_chapter_text:
                    chapter_content = " ".join(current_chapter_text)
                    chapter_words = chapter_content.split()
                    
                    # Create chapter-level chunk
                    chapter_chunk = PDFChunk(
                        content=chapter_content[:2000],  # First 2000 chars as summary
                        chunk_type=ChunkType.CHAPTER,
                        chunk_index=chunk_index,
                        page_start=current_chapter_start_page,
                        page_end=page_num,
                        chapter_title=current_chapter_name,
                        word_count=len(chapter_words),
                        char_count=len(chapter_content)
                    )
                    all_chunks.append(chapter_chunk)
                    chunk_index += 1
                    
                    # Create passage chunks from chapter
                    passage_chunks = self._create_passage_chunks(
                        chapter_content,
                        current_chapter_name,
                        current_chapter_start_page,
                        page_num,
                        chunk_index
                    )
                    all_chunks.extend(passage_chunks)
                    chunk_index += len(passage_chunks)
                    total_words += len(chapter_words)
                    
                    chapters.append({
                        "title": current_chapter_name,
                        "page_start": current_chapter_start_page,
                        "page_end": page_num,
                        "word_count": len(chapter_words)
                    })
                
                # Start new chapter
                current_chapter_name = chapter_match
                current_chapter_text = [page_text]
                current_chapter_start_page = page_num + 1
            else:
                current_chapter_text.append(page_text)
        
        # Don't forget the last chapter
        if current_chapter_text:
            chapter_content = " ".join(current_chapter_text)
            chapter_words = chapter_content.split()
            
            chapter_chunk = PDFChunk(
                content=chapter_content[:2000],
                chunk_type=ChunkType.CHAPTER,
                chunk_index=chunk_index,
                page_start=current_chapter_start_page,
                page_end=total_pages,
                chapter_title=current_chapter_name or "Final Section",
                word_count=len(chapter_words),
                char_count=len(chapter_content)
            )
            all_chunks.append(chapter_chunk)
            chunk_index += 1
            
            passage_chunks = self._create_passage_chunks(
                chapter_content,
                current_chapter_name,
                current_chapter_start_page,
                total_pages,
                chunk_index
            )
            all_chunks.extend(passage_chunks)
            total_words += len(chapter_words)
            
            if current_chapter_name:
                chapters.append({
                    "title": current_chapter_name,
                    "page_start": current_chapter_start_page,
                    "page_end": total_pages,
                    "word_count": len(chapter_words)
                })
        
        # Create document summary if requested
        if create_summaries and all_pages_text:
            # Use first few pages + table of contents area
            summary_text = " ".join([p["text"] for p in all_pages_text[:5]])
            summary_words = summary_text.split()[:500]  # First 500 words
            
            doc_summary = PDFChunk(
                content=" ".join(summary_words),
                chunk_type=ChunkType.DOCUMENT_SUMMARY,
                chunk_index=0,  # Always first
                page_start=1,
                page_end=min(5, total_pages),
                chapter_title="Document Overview",
                word_count=len(summary_words),
                char_count=len(" ".join(summary_words))
            )
            # Insert at beginning
            all_chunks.insert(0, doc_summary)
        
        doc.close()
        
        pdf_doc = PDFDocument(
            file_path=str(pdf_path),
            title=title,
            author=author,
            total_pages=total_pages,
            total_words=total_words,
            total_chars=total_chars,
            chapters=chapters
        )
        
        self.logger.info(
            f"Hierarchical processing complete: {len(chapters)} chapters, "
            f"{len(all_chunks)} total chunks"
        )
        
        return pdf_doc, all_chunks
    
    def _create_passage_chunks(
        self,
        text: str,
        chapter_title: Optional[str],
        page_start: int,
        page_end: int,
        start_index: int
    ) -> List[PDFChunk]:
        """Create overlapping passage chunks from text."""
        chunks = []
        words = text.split()
        
        if len(words) <= self.chunk_size:
            # Text fits in one chunk
            chunk = PDFChunk(
                content=text,
                chunk_type=ChunkType.PASSAGE,
                chunk_index=start_index,
                page_start=page_start,
                page_end=page_end,
                chapter_title=chapter_title,
                word_count=len(words),
                char_count=len(text)
            )
            return [chunk]
        
        # Sliding window chunking
        chunk_index = start_index
        pos = 0
        prev_chunk_text = None
        
        while pos < len(words):
            end_pos = min(pos + self.chunk_size, len(words))
            chunk_words = words[pos:end_pos]
            chunk_text = " ".join(chunk_words)
            
            # Add context from previous chunk
            context_before = None
            if prev_chunk_text:
                prev_words = prev_chunk_text.split()
                context_before = " ".join(prev_words[-self.chunk_overlap:])
            
            chunk = PDFChunk(
                content=chunk_text,
                chunk_type=ChunkType.PASSAGE,
                chunk_index=chunk_index,
                page_start=page_start,  # Approximate
                page_end=page_end,
                chapter_title=chapter_title,
                context_before=context_before,
                word_count=len(chunk_words),
                char_count=len(chunk_text)
            )
            
            chunks.append(chunk)
            prev_chunk_text = chunk_text
            chunk_index += 1
            
            # Move with overlap
            pos += self.chunk_size - self.chunk_overlap
        
        return chunks
    
    def _detect_chapter(self, text: str) -> Optional[str]:
        """Detect chapter/section header in text."""
        lines = text.strip().split('\n')
        
        for line in lines[:5]:  # Check first 5 lines
            line = line.strip()
            if not line:
                continue
            
            for pattern in self.chapter_patterns:
                if re.match(pattern, line, re.IGNORECASE):
                    # Return the full line as chapter title
                    return line[:100]  # Limit length
        
        return None
    
    def _get_page_range_for_chunk(
        self, 
        chunk_text: str, 
        buffer: List[Dict]
    ) -> Tuple[int, int]:
        """Estimate page range for a chunk based on buffer."""
        if not buffer:
            return (1, 1)
        
        # Simple estimation based on first and last buffer entries
        page_start = buffer[0]["page"]
        page_end = buffer[-1]["page"]
        
        return (page_start, page_end)
    
    def extract_text_only(self, pdf_path: Path) -> Generator[Tuple[int, str], None, None]:
        """
        Simple streaming text extraction without chunking.
        Yields (page_number, page_text) tuples.
        """
        doc = fitz.open(pdf_path)
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            if text.strip():
                yield (page_num + 1, text)
        
        doc.close()


# Utility functions for context preservation

def create_contextual_chunk_text(
    chunk: PDFChunk,
    include_chapter: bool = True,
    include_page: bool = True,
    book_title: str = None  # Thêm tên sách
) -> str:
    """
    Create chunk text with embedded context for better retrieval.
    
    Ví dụ output:
    "[Book: Harry Potter | Chapter: The Boy Who Lived | Pages 1-5] Harry Potter 
    was a perfectly normal boy until..."
    
    Lợi ích:
    - Khi search "trong sách Harry Potter", semantic search sẽ match được
    - Biết rõ chunk thuộc sách nào khi có nhiều sách
    - Hierarchical context: Book → Chapter → Page → Content
    """
    prefix_parts = []
    
    # Thêm tên sách đầu tiên (quan trọng nhất)
    if book_title:
        prefix_parts.append(f"Book: {book_title}")
    
    if include_chapter and chunk.chapter_title:
        prefix_parts.append(f"Chapter: {chunk.chapter_title}")
    
    if include_page:
        if chunk.page_start == chunk.page_end:
            prefix_parts.append(f"Page {chunk.page_start}")
        else:
            prefix_parts.append(f"Pages {chunk.page_start}-{chunk.page_end}")
    
    if prefix_parts:
        prefix = f"[{' | '.join(prefix_parts)}] "
    else:
        prefix = ""
    
    return prefix + chunk.content


def merge_adjacent_chunks(chunks: List[PDFChunk], max_size: int = 1000) -> List[PDFChunk]:
    """
    Merge small adjacent chunks from same chapter.
    Useful for reducing total number of embeddings.
    """
    if not chunks:
        return []
    
    merged = []
    current = chunks[0]
    
    for next_chunk in chunks[1:]:
        # Can merge if same chapter and combined size is OK
        if (current.chapter_title == next_chunk.chapter_title and
            current.word_count + next_chunk.word_count <= max_size):
            # Merge
            current = PDFChunk(
                content=current.content + " " + next_chunk.content,
                chunk_type=current.chunk_type,
                chunk_index=current.chunk_index,
                page_start=current.page_start,
                page_end=next_chunk.page_end,
                chapter_title=current.chapter_title,
                word_count=current.word_count + next_chunk.word_count,
                char_count=current.char_count + next_chunk.char_count
            )
        else:
            merged.append(current)
            current = next_chunk
    
    merged.append(current)
    return merged

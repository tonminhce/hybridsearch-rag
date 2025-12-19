#!/usr/bin/env python3
"""
PDF Document Ingestion Script for QdrantRAG with Hybrid Embeddings.

This script processes PDF documents (like books) with:
1. Memory-efficient streaming processing
2. Context-aware chunking to prevent context loss
3. Hierarchical document structure (document → chapters → chunks)
4. Overlap between chunks to maintain continuity
5. Semantic chunking with sentence-boundary awareness (Production)
6. Embedding quality monitoring (Production)

Giải quyết các vấn đề:
- RAM overflow: Xử lý streaming từng batch pages
- Context loss: Overlapping chunks + chapter context + hierarchical structure
- Traceability: Lưu page numbers, chapter titles trong metadata
- Quality: Semantic chunking + preprocessing + quality monitoring
"""

import sys
import os
import asyncio
import logging
import argparse
import gc
from pathlib import Path
from typing import List, Dict, Any, Optional
import time
from datetime import datetime

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.config.settings import Settings
from core.database.qdrant_client import QdrantManager
from core.database.document_store import DocumentStore
from core.services.embedding_service import EmbeddingService
from core.services.pdf_processor import (
    PDFProcessor, 
    PDFChunk, 
    PDFDocument,
    ChunkType,
    create_contextual_chunk_text
)
# Production-grade chunking and quality modules
from core.services.chunking_strategy import SemanticChunker, AdvancedPDFChunk
from core.services.text_preprocessing import TextPreprocessor, PreprocessingStrategy
from core.services.embedding_quality import EmbeddingQualityMonitor
from core.models.document import Document, DocumentMetadata, DocumentType
import fitz  # PyMuPDF for semantic processing
from rich.console import Console
from rich.progress import Progress, TaskID, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table
from rich.panel import Panel
from rich.live import Live


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('ingest_pdf.log')
        ]
    )


class PDFIngestionPipeline:
    """
    Memory-efficient PDF ingestion pipeline.
    
    Xử lý PDF lớn mà không tràn RAM bằng cách:
    1. Streaming: Đọc và xử lý từng batch pages
    2. Batch embedding: Generate embeddings theo batch nhỏ
    3. Incremental upsert: Upsert vào Qdrant theo batch
    4. Garbage collection: Clear memory sau mỗi batch
    """
    
    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        document_store: DocumentStore,
        console: Console,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        embedding_batch_size: int = 8,  # Nhỏ để tiết kiệm RAM
        use_hierarchical: bool = True,   # Dùng hierarchical chunking
        include_context_prefix: bool = True,  # Thêm chapter/page vào text
        use_semantic_chunking: bool = False,  # NEW: Use semantic chunking
        enable_quality_monitoring: bool = True  # NEW: Monitor embedding quality
    ):
        self.settings = settings
        self.embedding_service = embedding_service
        self.document_store = document_store
        self.console = console
        self.logger = logging.getLogger(__name__)
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_batch_size = embedding_batch_size
        self.use_hierarchical = use_hierarchical
        self.include_context_prefix = include_context_prefix
        self.use_semantic_chunking = use_semantic_chunking
        
        # Initialize PDF processor
        self.pdf_processor = PDFProcessor(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            detect_chapters=True,
            include_page_context=True
        )
        
        # NEW: Initialize semantic chunking components
        if use_semantic_chunking:
            self.semantic_chunker = SemanticChunker(
                target_chunk_size=chunk_size,
                max_chunk_size=int(chunk_size * 1.5),
                min_chunk_size=50
            )
            self.text_preprocessor = TextPreprocessor(
                strategy=PreprocessingStrategy.MODERATE
            )
            self.console.print("[green]✓ Semantic chunking enabled[/green]")
        else:
            self.semantic_chunker = None
            self.text_preprocessor = None
        
        # NEW: Initialize quality monitor
        if enable_quality_monitoring:
            self.quality_monitor = EmbeddingQualityMonitor(window_size=1000)
        else:
            self.quality_monitor = None
        
        # Statistics
        self.stats = {
            "total_chunks": 0,
            "successful_chunks": 0,
            "failed_chunks": 0,
            "total_words": 0,
            "total_pages": 0,
            "chapters_detected": 0,
            "processing_time": 0,
            "embedding_time": 0,
            "upsert_time": 0
        }
    
    async def ingest_pdf(
        self,
        pdf_path: Path,
        custom_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Ingest a PDF file with memory-efficient processing.
        
        Args:
            pdf_path: Path to the PDF file
            custom_metadata: Additional metadata to add to all chunks
        
        Returns:
            Dictionary with ingestion statistics
        """
        start_time = time.time()
        self.console.print(f"\n📖 Processing: [bold]{pdf_path.name}[/bold]")
        
        try:
            # Route to appropriate chunking strategy
            if self.use_semantic_chunking:
                return await self._ingest_semantic(pdf_path, custom_metadata)
            elif self.use_hierarchical:
                return await self._ingest_hierarchical(pdf_path, custom_metadata)
            else:
                return await self._ingest_streaming(pdf_path, custom_metadata)
        
        finally:
            # Force garbage collection after processing
            gc.collect()
    
    async def _ingest_semantic(
        self,
        pdf_path: Path,
        custom_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Ingest PDF using advanced semantic chunking strategy.
        
        Features:
        - Sentence-boundary aware chunking (never splits mid-sentence)
        - Semantic similarity-based split points
        - Text preprocessing for better embedding quality
        - Quality monitoring and anomaly detection
        - Content deduplication
        """
        self.console.print("🧠 Using [bold cyan]semantic chunking[/bold cyan] strategy...")
        self.stats["_start"] = time.time()
        
        # Step 1: Extract text from PDF
        with self.console.status("📄 Extracting text from PDF..."):
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            metadata = doc.metadata
            title = metadata.get("title", pdf_path.stem)
            author = metadata.get("author")
            
            # Extract all text with page tracking
            page_texts = []
            for page_num in range(total_pages):
                page = doc[page_num]
                text = page.get_text("text")
                if text.strip():
                    page_texts.append({
                        "text": text,
                        "page": page_num + 1
                    })
            doc.close()
            
            full_text = "\n\n".join([p["text"] for p in page_texts])
            total_words = len(full_text.split())
        
        self.console.print(f"   📖 Title: [bold]{title}[/bold]")
        self.console.print(f"   📄 Pages: {total_pages}, Words: {total_words:,}")
        
        # Step 2: Preprocess text
        with self.console.status("🧹 Preprocessing text for embedding quality..."):
            preprocess_result = self.text_preprocessor.preprocess(full_text)
            cleaned_text = preprocess_result.cleaned_text
            
            self.console.print(
                f"   ✨ Cleaned: {preprocess_result.original_length:,} → "
                f"{preprocess_result.cleaned_length:,} chars "
                f"({(1-preprocess_result.cleaned_length/preprocess_result.original_length)*100:.1f}% reduction)"
            )
            
            if preprocess_result.warnings:
                for warning in preprocess_result.warnings:
                    self.console.print(f"   ⚠️ {warning}")
        
        # Step 3: Semantic chunking
        with self.console.status("✂️ Creating semantic chunks..."):
            chunks = self.semantic_chunker.chunk_text(
                cleaned_text,
                chapter_title=title,
                page_info={"page_start": 1, "page_end": total_pages}
            )
            
            # Deduplicate chunks
            from core.services.text_preprocessing import ContentDeduplicator
            deduplicator = ContentDeduplicator(similarity_threshold=0.95)
            chunk_contents = [c.content for c in chunks]
            unique_contents = deduplicator.deduplicate_chunks(chunk_contents)
            
            # Filter chunks to only unique ones
            unique_chunks = [c for c in chunks if c.content in unique_contents]
            
            removed_count = len(chunks) - len(unique_chunks)
            if removed_count > 0:
                self.console.print(f"   🔄 Removed {removed_count} duplicate chunks")
            
            chunks = unique_chunks
        
        self.console.print(f"   📦 Created {len(chunks)} semantic chunks")
        
        # Show chunk quality stats
        if chunks:
            avg_coherence = sum(c.semantic_coherence_score for c in chunks) / len(chunks)
            avg_words = sum(c.word_count for c in chunks) / len(chunks)
            self.console.print(
                f"   📊 Avg coherence: {avg_coherence:.2f}, "
                f"Avg words/chunk: {avg_words:.0f}"
            )
        
        self.stats["total_pages"] = total_pages
        self.stats["total_words"] = total_words
        self.stats["total_chunks"] = len(chunks)
        
        # Step 4: Generate embeddings with quality monitoring
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total} chunks"),
            TimeElapsedColumn(),
            console=self.console
        ) as progress:
            task = progress.add_task("🔢 Generating embeddings...", total=len(chunks))
            
            for i in range(0, len(chunks), self.embedding_batch_size):
                batch = chunks[i:i + self.embedding_batch_size]
                batch_num = i // self.embedding_batch_size + 1
                
                # Prepare texts with context
                texts = []
                for chunk in batch:
                    text = chunk.content
                    if chunk.chapter_title:
                        text = f"[{chunk.chapter_title}] {text}"
                    texts.append(text)
                
                # Generate hybrid embeddings
                embed_start = time.time()
                hybrid_results = self.embedding_service.create_hybrid_embeddings_batch(texts)
                self.stats["embedding_time"] += time.time() - embed_start
                
                # Quality monitoring
                if self.quality_monitor:
                    embeddings = [r.dense_embedding for r in hybrid_results]
                    quality_report = self.quality_monitor.analyze_batch(embeddings, texts)
                    
                    if not quality_report.is_healthy():
                        self.console.print(
                            f"   ⚠️ Batch {batch_num}: Quality issues detected"
                        )
                
                # Ingest chunks
                upsert_start = time.time()
                for chunk, hybrid_result, text in zip(batch, hybrid_results, texts):
                    try:
                        metadata = DocumentMetadata(
                            title=title,
                            author=author,
                            document_type=DocumentType.PDF,
                            source=str(pdf_path),
                            custom_fields={
                                "page_start": chunk.page_start,
                                "page_end": chunk.page_end,
                                "chapter_title": chunk.chapter_title,
                                "chunk_index": chunk.chunk_index,
                                "semantic_coherence": chunk.semantic_coherence_score,
                                "keywords": chunk.topic_keywords,
                                "context_before": chunk.context_before[:100] if chunk.context_before else None,
                                "word_count": chunk.word_count,
                                "sentence_count": chunk.sentence_count,
                                **(custom_metadata or {})
                            }
                        )
                        
                        document = Document(content=text, metadata=metadata)
                        
                        result = self.document_store.ingest_document_hybrid(
                            document=document,
                            dense_embedding=hybrid_result.dense_embedding,
                            sparse_embedding=hybrid_result.sparse_embedding,
                            late_interaction_embedding=hybrid_result.late_interaction_embedding,
                            chunk_hybrid_embeddings=None
                        )
                        
                        if result.success:
                            self.stats["successful_chunks"] += 1
                        else:
                            self.stats["failed_chunks"] += 1
                            
                    except Exception as e:
                        self.stats["failed_chunks"] += 1
                        self.logger.error(f"Error ingesting chunk: {e}")
                
                self.stats["upsert_time"] += time.time() - upsert_start
                progress.update(task, advance=len(batch))
                
                # Garbage collection
                if batch_num % 5 == 0:
                    gc.collect()
        
        # Show quality monitoring summary
        if self.quality_monitor:
            health = self.quality_monitor.get_health_status()
            self.console.print(
                f"\n   🩺 Embedding quality: [bold]{health['status']}[/bold] "
                f"(anomaly rate: {health.get('recent_anomaly_rate', 0):.1%})"
            )
        
        self.stats["processing_time"] = time.time() - self.stats["_start"]
        
        # Create pseudo PDFDocument for report
        class SemanticPDFDoc:
            pass
        pdf_doc = SemanticPDFDoc()
        pdf_doc.title = title
        pdf_doc.author = author
        pdf_doc.total_pages = total_pages
        pdf_doc.total_words = total_words
        pdf_doc.chapters = []
        pdf_doc.file_path = str(pdf_path)
        
        return self._generate_report(pdf_doc)
    
    async def _ingest_hierarchical(
        self,
        pdf_path: Path,
        custom_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Ingest PDF using hierarchical chunking strategy.
        
        Tạo structure:
        - Document summary (tóm tắt toàn bộ)
        - Chapter summaries (đầu mỗi chapter)
        - Passage chunks (chunks chi tiết với overlap)
        
        Khi search, có thể:
        1. Match document summary → overview của sách
        2. Match chapter → context của chapter đó
        3. Match passage → chi tiết với link về chapter
        """
        self.console.print("📚 Using hierarchical chunking strategy...")
        
        # Process PDF
        with self.console.status("Extracting text and detecting chapters..."):
            pdf_doc, all_chunks = self.pdf_processor.process_pdf_hierarchical(
                pdf_path,
                create_summaries=True
            )
        
        self.stats["total_pages"] = pdf_doc.total_pages
        self.stats["total_words"] = pdf_doc.total_words
        self.stats["chapters_detected"] = len(pdf_doc.chapters)
        self.stats["total_chunks"] = len(all_chunks)
        
        # Show structure info
        self._display_document_structure(pdf_doc, all_chunks)
        
        # Process chunks in batches
        await self._process_chunks_batch(
            all_chunks, 
            pdf_doc,
            custom_metadata
        )
        
        self.stats["processing_time"] = time.time() - self.stats.get("_start", time.time())
        
        return self._generate_report(pdf_doc)
    
    async def _ingest_streaming(
        self,
        pdf_path: Path,
        custom_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Ingest PDF using streaming approach for very large files.
        
        Process page by page, never loading entire PDF into memory.
        """
        self.console.print("🌊 Using streaming approach for large PDF...")
        self.stats["_start"] = time.time()
        
        # Create generator
        chunk_generator = self.pdf_processor.process_pdf_streaming(
            pdf_path,
            batch_size=10  # 10 pages at a time
        )
        
        pdf_doc = None
        batch_num = 0
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=self.console
        ) as progress:
            task = progress.add_task("Processing PDF...", total=None)
            
            try:
                while True:
                    try:
                        chunk_batch = next(chunk_generator)
                        batch_num += 1
                        
                        progress.update(
                            task, 
                            description=f"Processing batch {batch_num}... ({len(chunk_batch)} chunks)"
                        )
                        
                        # Process this batch
                        await self._process_single_batch(
                            chunk_batch,
                            None,  # No pdf_doc yet
                            custom_metadata,
                            batch_num
                        )
                        
                        # Clear batch from memory
                        del chunk_batch
                        gc.collect()
                        
                    except StopIteration as e:
                        # Generator finished, get return value (PDFDocument)
                        pdf_doc = e.value
                        break
            
            except Exception as e:
                self.logger.error(f"Error in streaming processing: {e}")
                raise
        
        self.stats["processing_time"] = time.time() - self.stats["_start"]
        
        if pdf_doc:
            self.stats["total_pages"] = pdf_doc.total_pages
            self.stats["total_words"] = pdf_doc.total_words
            self.stats["chapters_detected"] = len(pdf_doc.chapters)
        
        return self._generate_report(pdf_doc)
    
    async def _process_chunks_batch(
        self,
        chunks: List[PDFChunk],
        pdf_doc: PDFDocument,
        custom_metadata: Optional[Dict[str, Any]] = None
    ):
        """Process all chunks in batches for memory efficiency."""
        total_batches = (len(chunks) + self.embedding_batch_size - 1) // self.embedding_batch_size
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total} chunks"),
            TimeElapsedColumn(),
            console=self.console
        ) as progress:
            task = progress.add_task("Generating embeddings...", total=len(chunks))
            
            for i in range(0, len(chunks), self.embedding_batch_size):
                batch = chunks[i:i + self.embedding_batch_size]
                batch_num = i // self.embedding_batch_size + 1
                
                progress.update(
                    task,
                    description=f"Batch {batch_num}/{total_batches}"
                )
                
                await self._process_single_batch(
                    batch,
                    pdf_doc,
                    custom_metadata,
                    batch_num
                )
                
                progress.update(task, advance=len(batch))
                
                # Garbage collection every few batches
                if batch_num % 5 == 0:
                    gc.collect()
    
    async def _process_single_batch(
        self,
        chunks: List[PDFChunk],
        pdf_doc: Optional[PDFDocument],
        custom_metadata: Optional[Dict[str, Any]],
        batch_num: int
    ):
        """Process a single batch of chunks."""
        if not chunks:
            return
        
        # Prepare texts for embedding
        # Use contextual text (with chapter/page prefix) for better retrieval
        if self.include_context_prefix:
            texts = [
                create_contextual_chunk_text(chunk, include_chapter=True, include_page=True)
                for chunk in chunks
            ]
        else:
            texts = [chunk.content for chunk in chunks]
        
        # Generate hybrid embeddings
        embed_start = time.time()
        try:
            hybrid_results = self.embedding_service.create_hybrid_embeddings_batch(texts)
        except Exception as e:
            self.logger.error(f"Embedding error in batch {batch_num}: {e}")
            self.stats["failed_chunks"] += len(chunks)
            return
        
        self.stats["embedding_time"] += time.time() - embed_start
        
        # Convert to Documents and ingest
        upsert_start = time.time()
        
        for chunk, hybrid_result, text in zip(chunks, hybrid_results, texts):
            try:
                # Create metadata
                metadata_dict = {
                    "title": pdf_doc.title if pdf_doc else "Unknown",
                    "author": pdf_doc.author if pdf_doc else None,
                    "document_type": DocumentType.PDF,
                    "source": pdf_doc.file_path if pdf_doc else "Unknown",
                    
                    # PDF-specific metadata
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "chapter_title": chunk.chapter_title,
                    "chunk_type": chunk.chunk_type.value,
                    "chunk_index": chunk.chunk_index,
                    
                    # Stats
                    "word_count": chunk.word_count,
                    "total_pages": pdf_doc.total_pages if pdf_doc else None,
                    
                    # Custom fields
                    "custom_fields": custom_metadata or {}
                }
                
                metadata = DocumentMetadata(**{
                    k: v for k, v in metadata_dict.items() 
                    if k in DocumentMetadata.model_fields
                })
                
                # Store additional fields in custom_fields
                metadata.custom_fields = {
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "chapter_title": chunk.chapter_title,
                    "chunk_type": chunk.chunk_type.value,
                    "chunk_index": chunk.chunk_index,
                    "context_before": chunk.context_before[:100] if chunk.context_before else None,
                    **(custom_metadata or {})
                }
                
                document = Document(
                    content=text,  # Use contextual text
                    metadata=metadata
                )
                
                # Ingest with hybrid embeddings
                result = self.document_store.ingest_document_hybrid(
                    document=document,
                    dense_embedding=hybrid_result.dense_embedding,
                    sparse_embedding=hybrid_result.sparse_embedding,
                    late_interaction_embedding=hybrid_result.late_interaction_embedding,
                    chunk_hybrid_embeddings=None  # Already chunked
                )
                
                if result.success:
                    self.stats["successful_chunks"] += 1
                else:
                    self.stats["failed_chunks"] += 1
                    self.logger.warning(f"Failed to ingest chunk {chunk.chunk_index}: {result.message}")
                
            except Exception as e:
                self.stats["failed_chunks"] += 1
                self.logger.error(f"Error ingesting chunk {chunk.chunk_index}: {e}")
        
        self.stats["upsert_time"] += time.time() - upsert_start
    
    def _display_document_structure(self, pdf_doc: PDFDocument, chunks: List[PDFChunk]):
        """Display document structure information."""
        self.console.print(f"\n📄 Document: [bold]{pdf_doc.title}[/bold]")
        if pdf_doc.author:
            self.console.print(f"   Author: {pdf_doc.author}")
        self.console.print(f"   Pages: {pdf_doc.total_pages}")
        self.console.print(f"   Words: {pdf_doc.total_words:,}")
        
        if pdf_doc.chapters:
            self.console.print(f"\n📑 Detected {len(pdf_doc.chapters)} chapters:")
            for i, chapter in enumerate(pdf_doc.chapters[:10]):  # Show first 10
                self.console.print(f"   {i+1}. {chapter['title'][:50]}... (p.{chapter['page']})")
            if len(pdf_doc.chapters) > 10:
                self.console.print(f"   ... and {len(pdf_doc.chapters) - 10} more")
        
        # Chunk type breakdown
        chunk_types = {}
        for chunk in chunks:
            chunk_types[chunk.chunk_type.value] = chunk_types.get(chunk.chunk_type.value, 0) + 1
        
        self.console.print(f"\n📦 Chunk breakdown:")
        for chunk_type, count in chunk_types.items():
            self.console.print(f"   - {chunk_type}: {count}")
    
    def _generate_report(self, pdf_doc: Optional[PDFDocument]) -> Dict[str, Any]:
        """Generate ingestion report."""
        return {
            "document": {
                "title": pdf_doc.title if pdf_doc else "Unknown",
                "author": pdf_doc.author if pdf_doc else None,
                "total_pages": pdf_doc.total_pages if pdf_doc else 0,
                "total_words": pdf_doc.total_words if pdf_doc else 0,
                "chapters": len(pdf_doc.chapters) if pdf_doc else 0
            },
            "ingestion": {
                "total_chunks": self.stats["total_chunks"],
                "successful": self.stats["successful_chunks"],
                "failed": self.stats["failed_chunks"],
                "success_rate": (
                    self.stats["successful_chunks"] / max(self.stats["total_chunks"], 1) * 100
                )
            },
            "performance": {
                "total_time": self.stats["processing_time"],
                "embedding_time": self.stats["embedding_time"],
                "upsert_time": self.stats["upsert_time"],
                "chunks_per_second": (
                    self.stats["successful_chunks"] / max(self.stats["processing_time"], 0.01)
                )
            },
            "config": {
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "embedding_batch_size": self.embedding_batch_size,
                "hierarchical": self.use_hierarchical,
                "context_prefix": self.include_context_prefix
            }
        }


async def main():
    """Main ingestion function."""
    parser = argparse.ArgumentParser(
        description="Ingest PDF documents into QdrantRAG with Hybrid Embeddings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest a single PDF with semantic chunking (recommended)
  python scripts/ingest_pdf.py --pdf-path data/documents/book.pdf --semantic

  # Ingest with custom chunk size (for dense books)
  python scripts/ingest_pdf.py --pdf-path book.pdf --chunk-size 300 --chunk-overlap 75

  # Use streaming for very large PDFs (>500 pages)
  python scripts/ingest_pdf.py --pdf-path large_book.pdf --streaming

  # Ingest all PDFs in a directory with semantic chunking
  python scripts/ingest_pdf.py --pdf-dir data/documents/ --semantic

Chunking Strategies:
  --semantic    : Advanced semantic-aware chunking (recommended for production)
                  - Never splits mid-sentence
                  - Groups semantically related content
                  - Includes quality monitoring
  
  (default)     : Hierarchical chunking with chapter detection
                  - Good for structured documents with chapters
  
  --streaming   : Memory-efficient streaming for very large files
                  - Best for PDFs > 500 pages
        """
    )
    
    parser.add_argument(
        "--pdf-path",
        type=Path,
        help="Path to a single PDF file"
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        help="Directory containing PDF files"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Number of words per chunk (default: 500)"
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=100,
        help="Number of overlapping words between chunks (default: 100, ~20%%)"
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=8,
        help="Batch size for embedding generation (lower = less RAM)"
    )
    parser.add_argument(
        "--semantic",
        action="store_true",
        help="Use semantic chunking strategy (recommended for production)"
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Use streaming mode for very large PDFs (>500 pages)"
    )
    parser.add_argument(
        "--no-context-prefix",
        action="store_true",
        help="Don't add chapter/page context to chunk text"
    )
    parser.add_argument(
        "--no-quality-monitoring",
        action="store_true",
        help="Disable embedding quality monitoring"
    )
    parser.add_argument(
        "--preprocessing",
        default="moderate",
        choices=["minimal", "moderate", "aggressive"],
        help="Text preprocessing intensity (default: moderate)"
    )
    parser.add_argument(
        "--recreate-collection",
        action="store_true",
        help="Delete and recreate the collection before ingestion"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Set logging level"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.pdf_path and not args.pdf_dir:
        parser.error("Please specify --pdf-path or --pdf-dir")
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    # Initialize console
    console = Console()
    
    console.print(Panel.fit(
        "[bold blue]QdrantRAG PDF Ingestion[/bold blue]\n"
        "[cyan]Hybrid Search with Context-Aware Chunking[/cyan]\n"
        "Processing PDFs with dense, sparse, and late interaction embeddings...\n\n"
        "[yellow]Features:[/yellow]\n"
        "• Semantic chunking (never splits mid-sentence)\n"
        "• Overlapping chunks to prevent context loss\n"
        "• Chapter detection for hierarchical structure\n"
        "• Memory-efficient streaming for large files\n"
        "• Embedding quality monitoring\n"
        "• Page/chapter metadata for traceability",
        border_style="blue"
    ))
    
    try:
        # Load settings
        console.print("\n📋 Loading configuration...")
        settings = Settings()
        
        # Initialize services
        console.print("🔌 Initializing services...")
        embedding_service = EmbeddingService(settings)
        qdrant_manager = QdrantManager(settings)
        qdrant_manager.set_embedding_service(embedding_service)
        document_store = DocumentStore(qdrant_manager, settings)
        
        # Health check
        if not qdrant_manager.health_check():
            console.print("[red]❌ Cannot connect to Qdrant database![/red]")
            console.print("Please run: docker-compose up -d")
            return 1
        
        # Recreate collection if requested
        if args.recreate_collection:
            console.print("🔄 Recreating collection...")
            qdrant_manager.recreate_collection()
        else:
            qdrant_manager.initialize_collection()
        
        # Determine chunking mode
        if args.semantic:
            mode = "Semantic"
        elif args.streaming:
            mode = "Streaming"
        else:
            mode = "Hierarchical"
        
        # Show configuration
        config_table = Table(title="Ingestion Configuration")
        config_table.add_column("Setting", style="cyan")
        config_table.add_column("Value", style="green")
        
        config_table.add_row("Chunking Strategy", f"[bold]{mode}[/bold]")
        config_table.add_row("Chunk Size", f"{args.chunk_size} words")
        config_table.add_row("Chunk Overlap", f"{args.chunk_overlap} words ({args.chunk_overlap/args.chunk_size*100:.0f}%)")
        config_table.add_row("Embedding Batch", str(args.embedding_batch_size))
        config_table.add_row("Preprocessing", args.preprocessing)
        config_table.add_row("Quality Monitoring", "No" if args.no_quality_monitoring else "Yes")
        config_table.add_row("Context Prefix", "No" if args.no_context_prefix else "Yes")
        
        console.print(config_table)
        
        # Initialize pipeline with new options
        pipeline = PDFIngestionPipeline(
            settings=settings,
            embedding_service=embedding_service,
            document_store=document_store,
            console=console,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            embedding_batch_size=args.embedding_batch_size,
            use_hierarchical=not args.streaming and not args.semantic,
            include_context_prefix=not args.no_context_prefix,
            use_semantic_chunking=args.semantic,
            enable_quality_monitoring=not args.no_quality_monitoring
        )
        
        # Collect PDF files
        pdf_files = []
        if args.pdf_path:
            if args.pdf_path.exists() and args.pdf_path.suffix.lower() == '.pdf':
                pdf_files.append(args.pdf_path)
            else:
                console.print(f"[red]❌ Invalid PDF path: {args.pdf_path}[/red]")
                return 1
        
        if args.pdf_dir:
            if args.pdf_dir.is_dir():
                pdf_files.extend(args.pdf_dir.glob("*.pdf"))
                pdf_files.extend(args.pdf_dir.glob("**/*.pdf"))
            else:
                console.print(f"[red]❌ Invalid directory: {args.pdf_dir}[/red]")
                return 1
        
        if not pdf_files:
            console.print("[yellow]⚠️ No PDF files found[/yellow]")
            return 0
        
        console.print(f"\n📚 Found {len(pdf_files)} PDF file(s) to process")
        
        # Process each PDF
        all_reports = []
        
        for pdf_path in pdf_files:
            try:
                report = await pipeline.ingest_pdf(pdf_path)
                all_reports.append(report)
                
            except Exception as e:
                console.print(f"[red]❌ Failed to process {pdf_path.name}: {e}[/red]")
                logger.error(f"Failed to process {pdf_path}: {e}", exc_info=True)
        
        # Summary
        console.print("\n")
        
        summary_table = Table(title="📊 Ingestion Summary")
        summary_table.add_column("Metric", style="cyan")
        summary_table.add_column("Value", style="green")
        
        total_chunks = sum(r["ingestion"]["total_chunks"] for r in all_reports)
        total_successful = sum(r["ingestion"]["successful"] for r in all_reports)
        total_failed = sum(r["ingestion"]["failed"] for r in all_reports)
        total_time = sum(r["performance"]["total_time"] for r in all_reports)
        total_pages = sum(r["document"]["total_pages"] for r in all_reports)
        total_words = sum(r["document"]["total_words"] for r in all_reports)
        
        summary_table.add_row("PDF Files Processed", str(len(all_reports)))
        summary_table.add_row("Total Pages", f"{total_pages:,}")
        summary_table.add_row("Total Words", f"{total_words:,}")
        summary_table.add_row("Total Chunks", str(total_chunks))
        summary_table.add_row("Successful", str(total_successful))
        summary_table.add_row("Failed", str(total_failed))
        summary_table.add_row("Success Rate", f"{total_successful/max(total_chunks, 1)*100:.1f}%")
        summary_table.add_row("Total Time", f"{total_time:.2f}s")
        summary_table.add_row("Chunks/Second", f"{total_successful/max(total_time, 0.01):.1f}")
        
        console.print(summary_table)
        
        if total_successful > 0:
            console.print(Panel.fit(
                "[bold green]🎉 PDF ingestion completed![/bold green]\n\n"
                "You can now search documents with:\n"
                "[cyan]python scripts/interactive_search.py[/cyan]\n\n"
                "[yellow]Tips for searching book content:[/yellow]\n"
                "• Search results include page numbers and chapter titles\n"
                "• Use specific character names or plot events\n"
                "• Chunks include overlap context to prevent information loss",
                border_style="green"
            ))
        
        logger.info(f"PDF ingestion completed: {total_successful}/{total_chunks} chunks successful")
        return 0 if total_failed == 0 else 1
        
    except Exception as e:
        console.print(f"\n[red]❌ Ingestion failed: {e}[/red]")
        logger.error(f"Ingestion failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(asyncio.run(main()))

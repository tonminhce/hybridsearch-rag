# QdrantRAG Production-Ready Guide

## 🎯 Overview

Your RAG system now includes **three critical improvements** for production-grade performance:

1. **Semantic Chunking** - Never splits mid-sentence, preserves meaning
2. **Text Preprocessing** - Cleans text before embedding for better quality
3. **Quality Monitoring** - Real-time detection of embedding anomalies

---

## 🚀 Quick Start

### Recommended: Semantic Chunking (Production Best Practice)

```bash
python scripts/ingest_pdf.py \
  --pdf-path data/documents/book.pdf \
  --semantic \
  --recreate-collection
```

**Features:**
- ✅ Sentence-boundary aware (never breaks mid-sentence)
- ✅ Semantic similarity-based split points
- ✅ Quality monitoring enabled by default
- ✅ Text preprocessing enabled
- ✅ Content deduplication

---

## 📋 CLI Options

### Chunking Strategies

```bash
# 1. Semantic (RECOMMENDED for production)
python scripts/ingest_pdf.py --pdf-path book.pdf --semantic

# 2. Hierarchical (good for structured documents with chapters)
python scripts/ingest_pdf.py --pdf-path book.pdf
# (default, no flag needed)

# 3. Streaming (for very large PDFs >500 pages, memory constrained)
python scripts/ingest_pdf.py --pdf-path book.pdf --streaming
```

### Text Preprocessing Intensity

```bash
# Minimal - just basic cleanup
--preprocessing minimal

# Moderate - balanced (recommended)
--preprocessing moderate

# Aggressive - heavy cleanup (for very noisy PDFs)
--preprocessing aggressive
```

### Quality Monitoring

```bash
# Enabled by default (recommended)
# Disable only if needed:
--no-quality-monitoring
```

### Full Example with All Options

```bash
python scripts/ingest_pdf.py \
  --pdf-path data/documents/book.pdf \
  --semantic \
  --preprocessing moderate \
  --chunk-size 500 \
  --chunk-overlap 100 \
  --embedding-batch-size 8 \
  --recreate-collection \
  --log-level INFO
```

---

## 🧠 Understanding the Semantic Chunking

### How it Works

```
Original Text:
"Chapter 1. The Beginning. Harry Potter was not a normal boy. 
His parents had died when he was very young. He lived with his aunt."

↓ Sentence Tokenization (never breaks here)
[
  "Chapter 1.",
  "The Beginning.",
  "Harry Potter was not a normal boy.",
  "His parents had died when he was very young.",
  "He lived with his aunt."
]

↓ Semantic Similarity Analysis
Low similarity between sentences → Good split point
High similarity between sentences → Keep together

↓ Chunk Creation
Chunk 1: "Chapter 1. The Beginning. Harry Potter was not a normal boy. His parents had died..."
Chunk 2: "...he was very young. He lived with his aunt. [Context from Chunk 1 to maintain continuity]"
```

### Why It's Better

| Aspect | Simple Chunking | Semantic Chunking |
|--------|-----------------|-------------------|
| Sentence Boundaries | ❌ May split mid-sentence | ✅ Always respects |
| Context Preservation | ⚠️ Basic overlap | ✅ Semantic overlap |
| Coherence | ⚠️ Low | ✅ High |
| Duplicate Detection | ❌ None | ✅ Automatic |
| Keyword Extraction | ❌ No | ✅ Per-chunk |

---

## 🧹 Text Preprocessing Pipeline

Automatically handles:

### 1. Encoding Issues
```
Input:  "Tôi yêu tiếng Việt" (with encoding errors)
Output: "Tôi yêu tiếng Việt" (fixed)
```

### 2. OCR Artifacts
```
Input:  "H|||||||||||||||||y Po||||||||||t|||||||||t||||||||||"
Output: "Harry Potter" (cleaned)
```

### 3. Headers/Footers
```
Input:  [repeated "Chapter 3" at top of each page]
Output: [repeated lines removed]
```

### 4. Hyphenation
```
Input:  "Pot-\nter" (split across lines)
Output: "Potter" (joined)
```

### 5. Quality Scoring
Each preprocessed text gets a quality score (0-1):
- **0.8-1.0**: Excellent
- **0.6-0.8**: Good
- **0.4-0.6**: Fair (may have issues)
- **0.0-0.4**: Poor (consider different source/strategy)

---

## 🩺 Embedding Quality Monitoring

Real-time monitoring detects:

### Anomalies Detected
```
1. Zero/NaN embeddings
2. Abnormal norms (too large/small)
3. Low diversity (all similar)
4. Statistical outliers
5. Dimension mismatches
```

### Health Status Levels

```
🟢 HEALTHY     - Anomaly rate < 5%
🟡 DEGRADED    - Anomaly rate 5-10%
🟠 WARNING     - Anomaly rate 10-20%
🔴 CRITICAL    - Anomaly rate > 20%
```

### Example Output

```
🩺 Embedding quality: [bold]healthy[/bold] (anomaly rate: 2.3%)
   Samples analyzed: 1000
   Avg norm: 1.23 (expected ~1.0)
   Avg entropy: 0.67
```

---

## 📊 Understanding the Stats

After ingestion completes, you'll see:

```
Ingestion Summary
─────────────────────────────────────────────────
PDF Files Processed    │ 1
Total Pages            │ 309
Total Words            │ 89,234
Total Chunks           │ 156
Successful             │ 156
Failed                 │ 0
Success Rate           │ 100.0%
Total Time             │ 45.23s
Chunks/Second          │ 3.45
─────────────────────────────────────────────────
```

**Key Metrics:**
- **Chunks/Second**: Processing speed (target: 2-5/s with semantic)
- **Success Rate**: Should be 95%+ for production
- **Avg chunk size**: Check logs to see word distribution

---

## 🔧 Configuration Files

### Core Settings: [settings.py](core/config/settings.py)

```python
# Chunking
target_chunk_size: int = 500        # Target words per chunk
max_chunk_size: int = 750           # Hard limit
min_chunk_size: int = 100           # Minimum viable

# Preprocessing
preprocessing_strategy: str = "moderate"
enable_deduplication: bool = True

# Quality
enable_quality_monitoring: bool = True
quality_alert_threshold: float = 0.1  # Alert if >10% anomalies
```

---

## 💾 Where Data Goes

```
ingest_pdf.py
    ↓
PDFIngestionPipeline._ingest_semantic()
    ↓
SemanticChunker.chunk_text()          [chunking_strategy.py]
    ↓
TextPreprocessor.preprocess()         [text_preprocessing.py]
    ↓
EmbeddingService.create_hybrid_embeddings_batch()
    ↓
EmbeddingQualityMonitor.analyze_batch()  [embedding_quality.py]
    ↓
DocumentStore.ingest_document_hybrid()
    ↓
Qdrant Collection (hybrid_search_collection)
```

---

## 🐛 Troubleshooting

### Issue: "Low quality text detected"

**Cause:** PDF may have formatting/OCR issues

**Solution:**
```bash
# Try aggressive preprocessing
python scripts/ingest_pdf.py --pdf-path book.pdf --semantic --preprocessing aggressive

# Or try hierarchical mode (better for structured docs)
python scripts/ingest_pdf.py --pdf-path book.pdf
```

### Issue: "High anomaly rate > 10%"

python scripts/ingest_pdf.py --pdf-path book.pdf --semantic --preprocessing aggressive --log-level DEBUG --streaming

**Cause:** Embeddings are unusual (text quality issue or model problem)

**Check:**
1. Are you using a different embedding model?
2. Is the text very short or very technical?
3. Run with `--log-level DEBUG` for details

**Solution:**
```bash
# Try with quality monitoring disabled to see if it completes
python scripts/ingest_pdf.py --pdf-path book.pdf --no-quality-monitoring

# Check embedding model in .env or Settings
```

### Issue: Memory usage too high

**Solutions:**
```bash
# Reduce batch size
python scripts/ingest_pdf.py --pdf-path book.pdf --embedding-batch-size 4

# Or use streaming mode
python scripts/ingest_pdf.py --pdf-path book.pdf --streaming
```

---

## 📈 Performance Tuning

### For Speed (prioritize throughput)
```bash
python scripts/ingest_pdf.py \
  --pdf-path book.pdf \
  --semantic \
  --preprocessing minimal \
  --embedding-batch-size 32 \
  --chunk-size 750 \
  --chunk-overlap 50
```

### For Quality (prioritize accuracy)
```bash
python scripts/ingest_pdf.py \
  --pdf-path data/documents/book.pdf \
  --semantic \
  --preprocessing aggressive \
  --embedding-batch-size 4 \
  --chunk-size 300 \
  --chunk-overlap 100
```

### For Memory (limited RAM)
```bash
python scripts/ingest_pdf.py \
  --pdf-path book.pdf \
  --streaming \
  --preprocessing minimal \
  --embedding-batch-size 2
```

---

## ✅ Production Checklist

- [ ] Use `--semantic` flag for best results
- [ ] Set `--preprocessing moderate` (balanced)
- [ ] Leave quality monitoring enabled
- [ ] Monitor logs for anomalies
- [ ] Test with small PDF first
- [ ] Verify `Success Rate` > 95%
- [ ] Check `Avg coherence score` > 0.6
- [ ] Scale batch size based on RAM available
- [ ] Use hierarchical mode for structured documents
- [ ] Enable logging to track issues

---

## 📚 Reference

### Module Locations

| Module | Purpose | Location |
|--------|---------|----------|
| SemanticChunker | Intelligent text chunking | `core/services/chunking_strategy.py` |
| TextPreprocessor | Text cleaning & normalization | `core/services/text_preprocessing.py` |
| EmbeddingQualityMonitor | Quality assessment | `core/services/embedding_quality.py` |
| PDFIngestionPipeline | Main orchestration | `scripts/ingest_pdf.py` |

### Key Classes

```python
# Chunking
from core.services.chunking_strategy import SemanticChunker, AdvancedPDFChunk

# Preprocessing
from core.services.text_preprocessing import TextPreprocessor, PreprocessingStrategy

# Quality
from core.services.embedding_quality import EmbeddingQualityMonitor
```

---

## 🎓 Example: Custom Ingestion Script

```python
from core.services.chunking_strategy import SemanticChunker
from core.services.text_preprocessing import TextPreprocessor, PreprocessingStrategy

# Create components
text_preprocessor = TextPreprocessor(strategy=PreprocessingStrategy.AGGRESSIVE)
semantic_chunker = SemanticChunker(target_chunk_size=400)

# Process your text
result = text_preprocessor.preprocess(raw_text)
chunks = semantic_chunker.chunk_text(result.cleaned_text)

print(f"Created {len(chunks)} semantic chunks")
print(f"Avg coherence: {sum(c.semantic_coherence_score for c in chunks) / len(chunks):.2f}")
print(f"Keywords: {chunks[0].topic_keywords}")
```

---

**Last Updated:** December 19, 2025
**Version:** 2.0 (Production-Ready)

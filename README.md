# QdrantRAG - Hybrid Search with Chat API

## Quick Start

```bash
# Create virtual environment
python -m venv venv
source venv/Scripts/activate  # On Windows: venv\Scripts\activate
   
# 1. Cài đặt dependencies
pip install -r requirements.txt

# 2. Chạy Qdrant + Redis + MongoDB (Docker)
docker-compose up -d

# 3. Kéo model Ollama
ollama pull phi3:mini 

# 4. Setup database
python scripts/setup_database.py

# 5. Ingest sample documents (test only)
python scripts/ingest_documents.py --create-sample --recreate-collection

# 5b. Ingest PDF (books, documents)
python scripts/ingest_pdf.py --pdf-path data/documents/book.pdf --streaming

# 6. Tìm kiếm interactively (cli cho vui)
python scripts/interactive_search.py

# 7. Start Chat API
python -m api.main
```

## Chat API

API chạy tại `http://localhost:8000`

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/info` | API & model info |
| POST | `/chat` | Send message, get AI response |
| GET | `/sessions` | List all sessions |
| GET | `/sessions/{id}` | Get session details |
| DELETE | `/sessions/{id}` | Delete session |
| POST | `/sessions/{id}/clear-state` | Clear state, keep history |

### Example Chat Request

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Harry Potter là ai?"}'
```

### Example Response

```json
{
  "session_id": "abc-123",
  "response": "Harry Potter là nhân vật chính...",
  "confidence_score": 0.85,
  "sources": [...],
  "turn_number": 1
}
```

### Continue Conversation

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Anh ấy học ở đâu?", "session_id": "abc-123"}'
```

"Anh ấy" sẽ được tự động resolve thành "Harry Potter" từ context!

## Postman Collection

Import file `postman/QdrantRAG_Chat_API.postman_collection.json` vào Postman để test.

## System Architecture (vui long coi tren mermaid)

### Search & Response Flow

<div align="center">

```mermaid
graph TB
    subgraph Chat["Chat API Layer"]
        A[User Query] --> B[Reference Resolver]
        B --> |"'anh ấy' → 'Harry Potter'"| C[Query Analyzer]
    end

    subgraph Embedding["FastEmbed Service (Local)"]
        C --> D[Dense Model<br/>all-MiniLM-L6-v2]
        C --> E[Sparse Model<br/>BM25]
        C --> F[Late Interaction<br/>ColBERT v2.0]
    end

    subgraph Search["Hybrid Search Engine"]
        D --> G[Dense Vector Search<br/>Cosine Similarity]
        E --> H[Sparse Vector Search<br/>Dot Product]
        G --> I[RRF Fusion<br/>Prefetch ~20 docs]
        H --> I
        F --> J[ColBERT Reranking<br/>MaxSim Score]
        I --> J
    end

    J --> K[(Qdrant Vector DB)]
    K --> L[Top Results]

    subgraph Response["Response Generation"]
        L --> M[Context Builder]
        M --> N[Ollama LLM<br/>phi3:mini]
        N --> O[Structured Response]
    end

    subgraph State["Session Management"]
        P[(Redis)] <--> |UPSERT State| B
        Q[(MongoDB)] <--> |Full History| O
    end

    style K fill:#ff6b6b
    style N fill:#4ecdc4
    style O fill:#45b7d1
    style D fill:#a8e6cf
    style E fill:#a8e6cf
    style F fill:#a8e6cf
```

</div>

### Document Ingestion Flow

<div align="center">

```mermaid
graph TB
    subgraph Input["Document Input"]
        A[PDF File] --> B[PDF Processor<br/>PyMuPDF]
        B --> |Streaming<br/>10 pages/batch| C[Text Extraction]
    end

    subgraph Chunking["Context-Aware Chunking"]
        C --> D[Chapter Detection]
        D --> E[Overlapping Chunks<br/>512 tokens, 20% overlap]
        E --> F[Add Chapter Prefix]
    end

    subgraph Embedding["FastEmbed (Local)"]
        F --> G[Dense Embedding<br/>all-MiniLM-L6-v2]
        F --> H[Sparse Embedding<br/>BM25]
        F --> I[ColBERT Embedding<br/>Late Interaction]
    end

    subgraph Storage["Vector Storage"]
        G --> J[(Qdrant)]
        H --> J
        I --> J
        J --> K[Multi-Vector Point<br/>dense + sparse + colbert]
    end

    style J fill:#ff6b6b
    style G fill:#a8e6cf
    style H fill:#a8e6cf
    style I fill:#a8e6cf
```

</div>

### Hybrid Search Detail

<div align="center">

```mermaid
graph LR
    subgraph Step1["Step 1: Prefetch"]
        A[Query Embeddings] --> B[Dense Search]
        A --> C[Sparse Search]
        B --> D[Candidates A]
        C --> E[Candidates B]
        D --> F[RRF Fusion]
        E --> F
        F --> G[~20 Candidates]
    end

    subgraph Step2["Step 2: Rerank"]
        G --> H[ColBERT Scorer]
        H --> |MaxSim| I[Reranked Results]
        I --> J[Top 10]
    end

    style F fill:#ffd93d
    style H fill:#6bcb77
```

</div>

### Data Flow Summary

```
┌─────────────────────────────────────────────────────────────┐
│              ConversationState (Redis)                      │
│              NOT history - CURRENT STATE only               │
├─────────────────────────────────────────────────────────────┤
│  recent_queries: List[str]    ← MAX 5 turns (turn memory)   │
│  current_entities: Dict       ← UPSERT (overwrite keys)     │
│  last_search_query: str       ← Last resolved query         │
│  last_doc_ids: List[str]      ← Last retrieved docs         │
│  current_topic: str           ← Current topic               │
│  active_filters: Dict         ← User-set filters            │
└─────────────────────────────────────────────────────────────┘
```

### Conversation State Flow

```
User: "Harry Potter là ai?"
    ↓
State UPSERT:
    recent_queries: ["Harry Potter là ai?"]
    current_entities: {"it": "Harry Potter", "topic": "Harry Potter"}
    current_topic: "harry"

User: "Anh ấy học ở đâu?"
    ↓
Resolve: "anh ấy" → "Harry Potter" (from current_entities)
    ↓
State UPSERT:
    recent_queries: ["Harry Potter là ai?", "Anh ấy học ở đâu?"]  # 2 turns
    current_entities: {"it": "Hogwarts", "he": "Harry Potter", ...}  # OVERWRITTEN
    current_topic: "hogwarts"

... sau 6 turns ...
    recent_queries: [q2, q3, q4, q5, q6]  # q1 bị xóa, chỉ giữ 5
```

### Data Storage Summary

```
┌─────────────────────────────────────────────────────────────┐
│              ConversationState (Redis)                      │
│              NOT history - CURRENT STATE only               │
├─────────────────────────────────────────────────────────────┤
│  recent_queries: List[str]    ← MAX 5 turns (turn memory)   │
│  current_entities: Dict       ← UPSERT (overwrite keys)     │
│  last_search_query: str       ← Last resolved query         │
│  last_doc_ids: List[str]      ← Last retrieved docs         │
│  current_topic: str           ← Current topic               │
│  active_filters: Dict         ← User-set filters            │
└─────────────────────────────────────────────────────────────┘
```
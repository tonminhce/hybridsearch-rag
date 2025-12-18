"""
FastAPI Chat API for QdrantRAG.

This module provides REST API endpoints for:
- Chat with hybrid search + RAG
- Session management
- Conversation history

Architecture:
┌──────────────────────────────────────────────────────────────────┐
│                         FastAPI Server                            │
├──────────────────────────────────────────────────────────────────┤
│  POST /chat           - Send message, get AI response             │
│  GET  /sessions       - List all sessions                         │
│  GET  /sessions/{id}  - Get session details                       │
│  DELETE /sessions/{id} - Delete session                           │
│  GET  /health         - Health check                              │
├──────────────────────────────────────────────────────────────────┤
│                      Service Layer                                │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐            │
│  │ Conversation │  │   Search     │  │  Response    │            │
│  │   Service    │  │   Engine     │  │  Generator   │            │
│  └──────────────┘  └──────────────┘  └──────────────┘            │
├──────────────────────────────────────────────────────────────────┤
│           Redis (State)        │      MongoDB (History)           │
└──────────────────────────────────────────────────────────────────┘
"""

import sys
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.config.settings import Settings
from core.models.conversation import (
    ChatRequest, ChatResponse, 
    SessionListResponse, SessionDetailResponse, SessionInfo,
    MessageRole
)
from core.services.conversation_service import ConversationService
from core.services.embedding_service import EmbeddingService
from core.services.search_engine import HybridSearchEngine
from core.services.response_generator import ResponseGenerator
from core.services.openrouter_generator import OpenRouterGenerator
from core.services.groq_generator import GroqGenerator
from core.services.query_translator import QueryTranslator
from core.database.qdrant_client import QdrantManager
from core.database.document_store import DocumentStore


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Global services
settings: Settings = None
conversation_service: ConversationService = None
embedding_service: EmbeddingService = None
search_engine: HybridSearchEngine = None
response_generator = None  # Can be ResponseGenerator (Ollama), OpenRouterGenerator, or GroqGenerator
query_translator: QueryTranslator = None  # For Vietnamese → English translation
qdrant_manager: QdrantManager = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - startup and shutdown."""
    global settings, conversation_service, embedding_service
    global search_engine, response_generator, query_translator, qdrant_manager
    
    logger.info("🚀 Starting QdrantRAG Chat API...")
    
    # Initialize settings
    settings = Settings()
    
    # Initialize services
    logger.info("Initializing services...")
    
    # Embedding service
    embedding_service = EmbeddingService(settings)
    
    # Qdrant
    qdrant_manager = QdrantManager(settings)
    qdrant_manager.set_embedding_service(embedding_service)
    
    # Search engine
    search_engine = HybridSearchEngine(qdrant_manager, embedding_service, settings)
    
    # Query translator (Vietnamese → English for vector search)
    query_translator = QueryTranslator(settings)
    logger.info("Query Translator initialized for Vietnamese → English translation")
    
    # Response generator - choose based on LLM_PROVIDER setting
    if settings.llm_provider == "groq":
        logger.info(f"Using Groq with model: {settings.groq_model}")
        response_generator = GroqGenerator(settings)
    elif settings.llm_provider == "openrouter":
        logger.info(f"Using OpenRouter with model: {settings.openrouter_model}")
        response_generator = OpenRouterGenerator(settings)
    else:
        logger.info(f"Using Ollama with model: {settings.ollama_model}")
        response_generator = ResponseGenerator(settings)
    
    # Conversation service
    conversation_service = ConversationService(settings)
    await conversation_service.connect()
    
    logger.info("✅ All services initialized")
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")
    if settings.llm_provider in ["openrouter", "groq"] and hasattr(response_generator, 'close'):
        if settings.llm_provider == "openrouter":
            await response_generator.close()
    await conversation_service.disconnect()
    logger.info("👋 Goodbye!")


# Create FastAPI app
app = FastAPI(
    title="QdrantRAG Chat API",
    description="Hybrid Search RAG Chatbot with Session Management",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Health Endpoints ====================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    health = {
        "status": "healthy",
        "services": {}
    }
    
    # Check Qdrant
    try:
        if qdrant_manager.health_check():
            health["services"]["qdrant"] = "healthy"
        else:
            health["services"]["qdrant"] = "unhealthy"
            health["status"] = "degraded"
    except Exception as e:
        health["services"]["qdrant"] = f"error: {str(e)}"
        health["status"] = "degraded"
    
    # Check Redis
    try:
        await conversation_service.redis_client.ping()
        health["services"]["redis"] = "healthy"
    except Exception as e:
        health["services"]["redis"] = f"error: {str(e)}"
        health["status"] = "degraded"
    
    # Check MongoDB
    try:
        await conversation_service.db.command("ping")
        health["services"]["mongodb"] = "healthy"
    except Exception as e:
        health["services"]["mongodb"] = f"error: {str(e)}"
        health["status"] = "degraded"
    
    # Check LLM provider
    if settings.llm_provider == "groq":
        try:
            groq_status = response_generator.check_groq_status()
            if groq_status.get("status") == "healthy":
                health["services"]["groq"] = "healthy"
            else:
                health["services"]["groq"] = f"error: {groq_status.get('error', 'unknown')}"
                health["status"] = "degraded"
        except Exception as e:
            health["services"]["groq"] = f"error: {str(e)}"
            health["status"] = "degraded"
    elif settings.llm_provider == "openrouter":
        try:
            openrouter_status = await response_generator.check_openrouter_status()
            if openrouter_status.get("status") == "healthy":
                health["services"]["openrouter"] = "healthy"
            else:
                health["services"]["openrouter"] = f"error: {openrouter_status.get('error', 'unknown')}"
                health["status"] = "degraded"
        except Exception as e:
            health["services"]["openrouter"] = f"error: {str(e)}"
            health["status"] = "degraded"
    else:
        ollama_status = response_generator.check_ollama_status()
        if ollama_status.get("status") == "healthy":
            health["services"]["ollama"] = "healthy"
        else:
            health["services"]["ollama"] = f"error: {ollama_status.get('error', 'unknown')}"
            health["status"] = "degraded"
    
    # Add query translator stats
    health["services"]["query_translator"] = query_translator.get_cache_stats()
    
    return health


@app.get("/info")
async def get_info():
    """Get API and model information."""
    # Determine current LLM
    if settings.llm_provider == "groq":
        llm_info = {
            "provider": "groq",
            "model": settings.groq_model
        }
    elif settings.llm_provider == "openrouter":
        llm_info = {
            "provider": "openrouter",
            "model": settings.openrouter_model
        }
    else:
        llm_info = {
            "provider": "ollama",
            "model": settings.ollama_model
        }
    
    return {
        "api_version": "1.0.0",
        "llm": llm_info,
        "models": {
            "dense_embedding": settings.dense_embedding_model,
            "sparse_embedding": settings.sparse_embedding_model,
            "late_interaction": settings.late_interaction_model
        },
        "features": {
            "query_translation": True,
            "supported_languages": ["vietnamese", "english"],
            "translation_model": settings.groq_model
        },
        "config": {
            "max_turn_memory": settings.max_turn_memory,
            "max_sources": settings.max_sources_per_response,
            "prefetch_limit": settings.prefetch_limit
        }
    }


# ==================== Chat Endpoints ====================

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a chat message and get AI response.
    
    This endpoint:
    1. Gets or creates a session
    2. Resolves references in the query (e.g., "cái đó" → actual entity)
    3. Performs hybrid search with ColBERT reranking
    4. Generates response using LLM
    5. Updates conversation state
    6. Saves to history
    """
    import time
    start_time = time.time()
    
    try:
        # 1. Get or create session
        session = await conversation_service.get_or_create_session(request.session_id)
        
        # 2. Resolve references using conversation state
        resolved_query, resolution_debug = await conversation_service.resolve_references(
            session.session_id,
            request.message
        )
        
        logger.info(f"Session {session.session_id}: '{request.message}' → '{resolved_query}'")
        
        # 2b. Translate query to English for vector search (if Vietnamese)
        search_query, translation_debug = query_translator.translate_query(resolved_query)
        
        logger.info(f"Translation: '{resolved_query}' → '{search_query}' (lang: {translation_debug['detected_language']})")
        
        # 3. Add user message to history
        user_message = await conversation_service.add_message(
            session.session_id,
            MessageRole.USER,
            request.message,
            resolved_query=resolved_query
        )
        
        # 4. Perform hybrid search with translated query
        search_results = await search_engine.search(
            query=search_query,  # Use translated query for search
            limit=request.max_sources or settings.max_sources_per_response,
            prefetch_limit=settings.prefetch_limit
        )
        
        if not search_results:
            # No results found
            answer = "Tôi không tìm thấy thông tin liên quan đến câu hỏi của bạn trong cơ sở dữ liệu."
            confidence = 0.0
            sources = []
        else:
            # 5. Generate response
            # Use translated query for LLM, but pass original language for response formatting
            response_analysis = await response_generator.generate_response(
                query=search_query,  # Use translated query (English) for LLM
                search_results=search_results,
                max_sources=request.max_sources,
                temperature=request.temperature,
                original_query=resolved_query,  # Keep original for reference
                original_language=translation_debug.get("detected_language", "english")
            )
            
            answer = response_analysis.answer
            confidence = response_analysis.confidence_score
            sources = response_analysis.source_details
        
        # 6. Extract entities and update state (UPSERT)
        extracted_entities = conversation_service.extract_entities_from_response(
            answer, request.message
        )
        
        # Extract topic from query/response
        current_topic = conversation_service.extract_topic_keywords(
            request.message, answer
        )
        topic_str = current_topic[0] if current_topic else None
        
        retrieved_doc_ids = [r.id for r in search_results] if search_results else []
        
        # UPSERT state with new values
        state = await conversation_service.update_state_after_turn(
            session_id=session.session_id,
            user_query=request.message,
            resolved_query=resolved_query,
            retrieved_doc_ids=retrieved_doc_ids,
            extracted_entities=extracted_entities,
            current_topic=topic_str
        )
        
        # 7. Add assistant message to history
        assistant_message = await conversation_service.add_message(
            session.session_id,
            MessageRole.ASSISTANT,
            answer,
            sources_used=sources,
            confidence_score=confidence,
            search_query=resolved_query
        )
        
        processing_time = time.time() - start_time

        # 8. Build response
        return ChatResponse(
            session_id=session.session_id,
            message_id=assistant_message.id,
            response=answer,
            sources=sources,
            confidence_score=confidence,
            processing_time=processing_time,
            resolved_query=resolved_query if resolved_query != request.message else None,
            turn_number=len(state.recent_queries),  # Current turn count from state
            debug={
                "resolution": resolution_debug,
                "translation": translation_debug,  # Query translation info
                "search_query": search_query,  # Actual query used for vector search
                "search_results_count": len(search_results) if search_results else 0,
                "entities_extracted": extracted_entities,
                "current_topic": topic_str,
                "recent_queries_in_state": state.recent_queries  # Show turn memory
            }
        )
        
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Session Endpoints ====================

@app.get("/sessions", response_model=SessionListResponse)
async def list_sessions(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100)
):
    """List all chat sessions."""
    try:
        sessions, total = await conversation_service.list_sessions(page, page_size)
        
        return SessionListResponse(
            sessions=sessions,
            total=total,
            page=page,
            page_size=page_size
        )
    except Exception as e:
        logger.error(f"List sessions error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}", response_model=SessionDetailResponse)
async def get_session(session_id: str):
    """Get session details including full history."""
    try:
        session = await conversation_service.get_session(session_id)
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        state = await conversation_service.get_state(session_id)
        
        return SessionDetailResponse(
            session=session,
            state=state
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get session error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a chat session."""
    try:
        deleted = await conversation_service.delete_session(session_id)
        
        if not deleted:
            raise HTTPException(status_code=404, detail="Session not found")
        
        return {"message": "Session deleted", "session_id": session_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete session error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/sessions/{session_id}/clear-state")
async def clear_session_state(session_id: str):
    """Clear conversation state (Redis) while keeping history (MongoDB)."""
    try:
        session = await conversation_service.get_session(session_id)
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Delete Redis state
        await conversation_service.redis_client.delete(f"conv_state:{session_id}")
        
        return {"message": "State cleared", "session_id": session_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Clear state error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Main ====================

def main():
    """Run the API server."""
    import uvicorn
    
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )


if __name__ == "__main__":
    main()

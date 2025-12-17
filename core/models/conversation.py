"""
Conversation models for Chat API.

This module defines data structures for:
- Chat messages and sessions (MongoDB - full history)
- Conversation state (Redis - current state only, UPSERT)
- Turn memory: only last 5 turns for reference resolution
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum
import uuid

from core.config.settings import settings


# Maximum turns to keep in state for reference resolution


class MessageRole(str, Enum):
    """Role of the message sender."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ConversationState(BaseModel):
    """
    Conversation State - stored in Redis (UPSERT).
    
    This is NOT history - it's the CURRENT STATE only.
    Used to decide: retrieval strategy + follow-up handling
    
    Contains ONLY:
    1. Last 5 queries (turn memory) → resolve "cái đó", "anh ấy"
    2. Current entities → resolve pronouns
    3. Last search context → "tell me more"
    4. Active filters → persistent search filters
    
    Full history is in MongoDB, not here.
    """
    session_id: str = Field(..., description="Session identifier")
    
    # ===== TURN MEMORY (max 5 recent) =====
    # Chỉ để resolve references, không phải history
    recent_queries: List[str] = Field(
        default_factory=list,
        max_length=settings.max_turn_memory,
        description="Last 5 user queries for reference resolution only"
    )
    
    # ===== ENTITY CONTEXT (current state) =====
    # Key pronouns → actual entities (overwritten each turn)
    current_entities: Dict[str, str] = Field(
        default_factory=dict, 
        description="Current entity mappings: {'it': 'Harry Potter', 'he': 'Dumbledore'}"
    )
    
    # ===== RETRIEVAL CONTEXT (affects search) =====
    last_search_query: Optional[str] = Field(
        None, 
        description="Last resolved search query - for 'more', 'continue'"
    )
    last_doc_ids: List[str] = Field(
        default_factory=list,
        description="Last retrieved doc IDs - for 'tell me about that one'"
    )
    current_topic: Optional[str] = Field(
        None, 
        description="Current topic being discussed"
    )
    
    # ===== ACTIVE FILTERS (persistent until cleared) =====
    active_filters: Dict[str, Any] = Field(
        default_factory=dict,
        description="User-set filters for search (e.g., chapter, category)"
    )
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }
    
    def add_query(self, query: str) -> None:
        """Add query to turn memory, keeping only last N."""
        self.recent_queries.append(query)
        if len(self.recent_queries) > settings.max_turn_memory:
            self.recent_queries = self.recent_queries[-settings.max_turn_memory:]
    
    def update_entities(self, entities: Dict[str, str]) -> None:
        """Update current entities (UPSERT - overwrite existing keys)."""
        self.current_entities.update(entities)
        # Keep reasonable size
        if len(self.current_entities) > 15:
            # Keep only most common reference keys
            priority_keys = ['it', 'that', 'this', 'he', 'she', 'they', 'topic']
            kept = {k: v for k, v in self.current_entities.items() if k in priority_keys}
            self.current_entities = kept
    
    def to_redis_dict(self) -> Dict[str, str]:
        """Convert to Redis-compatible format (all values as strings)."""
        import json
        return {
            "session_id": self.session_id,
            "recent_queries": json.dumps(self.recent_queries[-settings.max_turn_memory:]),
            "current_entities": json.dumps(self.current_entities),
            "last_search_query": self.last_search_query or "",
            "last_doc_ids": json.dumps(self.last_doc_ids[:10]),
            "current_topic": self.current_topic or "",
            "active_filters": json.dumps(self.active_filters),
        }
    
    @classmethod
    def from_redis_dict(cls, data: Dict[str, str]) -> "ConversationState":
        """Create from Redis hash data."""
        import json
        return cls(
            session_id=data.get("session_id", ""),
            recent_queries=json.loads(data.get("recent_queries", "[]"))[-settings.max_turn_memory:],
            current_entities=json.loads(data.get("current_entities", "{}")),
            last_search_query=data.get("last_search_query") or None,
            last_doc_ids=json.loads(data.get("last_doc_ids", "[]")),
            current_topic=data.get("current_topic") or None,
            active_filters=json.loads(data.get("active_filters", "{}")),
        )


class ChatMessage(BaseModel):
    """A single chat message."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    role: MessageRole
    content: str
    
    # Metadata
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # For assistant messages
    sources_used: Optional[List[Dict[str, Any]]] = Field(None, description="Sources used for response")
    confidence_score: Optional[float] = Field(None, description="Response confidence")
    search_query: Optional[str] = Field(None, description="Query used for search")
    
    # For context resolution
    resolved_query: Optional[str] = Field(None, description="Query after reference resolution")
    
    class Config:
        use_enum_values = True
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class ChatSession(BaseModel):
    """A chat session stored in MongoDB."""
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    
    # Session info
    title: Optional[str] = Field(None, description="Session title (auto-generated from first query)")
    
    # Messages (full history)
    messages: List[ChatMessage] = Field(default_factory=list)
    
    # Metadata
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    message_count: int = Field(0)
    
    # Analytics
    total_tokens_used: int = Field(0)
    avg_confidence: float = Field(0.0)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }
    
    def to_mongo_dict(self) -> Dict[str, Any]:
        """Convert to MongoDB document format."""
        return {
            "_id": self.session_id,
            "title": self.title,
            "messages": [msg.model_dump() for msg in self.messages],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "message_count": self.message_count,
            "total_tokens_used": self.total_tokens_used,
            "avg_confidence": self.avg_confidence
        }
    
    @classmethod
    def from_mongo_dict(cls, data: Dict[str, Any]) -> "ChatSession":
        """Create from MongoDB document."""
        messages = [ChatMessage(**msg) for msg in data.get("messages", [])]
        return cls(
            session_id=data.get("_id", str(uuid.uuid4())),
            title=data.get("title"),
            messages=messages,
            created_at=data.get("created_at", datetime.utcnow()),
            updated_at=data.get("updated_at", datetime.utcnow()),
            message_count=data.get("message_count", len(messages)),
            total_tokens_used=data.get("total_tokens_used", 0),
            avg_confidence=data.get("avg_confidence", 0.0)
        )


# API Request/Response Models

class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    message: str = Field(..., min_length=1, description="User message")
    session_id: Optional[str] = Field(None, description="Session ID (optional, will create new if not provided)")
    
    # Optional overrides
    max_sources: Optional[int] = Field(None, ge=1, le=10, description="Max sources to use")
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0, description="LLM temperature")


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""
    session_id: str
    message_id: str
    
    # Response content
    response: str
    
    # Metadata
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    confidence_score: float
    processing_time: float
    
    # Context info
    resolved_query: Optional[str] = Field(None, description="Query after reference resolution")
    turn_number: int
    
    # Debug info (optional)
    debug: Optional[Dict[str, Any]] = None


class SessionInfo(BaseModel):
    """Session information for listing."""
    session_id: str
    title: Optional[str]
    message_count: int
    created_at: datetime
    updated_at: datetime
    last_message_preview: Optional[str] = None


class SessionListResponse(BaseModel):
    """Response for listing sessions."""
    sessions: List[SessionInfo]
    total: int
    page: int
    page_size: int


class SessionDetailResponse(BaseModel):
    """Detailed session response."""
    session: ChatSession
    state: Optional[ConversationState] = None

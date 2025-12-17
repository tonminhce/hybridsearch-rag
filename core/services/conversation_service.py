"""
Conversation Service for Chat API.

This module manages:
- MongoDB: Full conversation history storage
- Redis: Conversation state for retrieval context
- Turn Memory: Limited recent turns for reference resolution

Architecture:
┌─────────────────────────────────────────────────────────────┐
│                     Conversation Service                     │
├─────────────────────────────────────────────────────────────┤
│  Redis (Fast State)          │  MongoDB (Persistent)        │
│  ─────────────────           │  ─────────────────────       │
│  • Current topic              │  • Full message history      │
│  • Recent N queries (5)       │  • All metadata              │
│  • Mentioned entities         │  • Analytics                 │
│  • Last doc IDs               │  • Session info              │
│  • Active filters             │                              │
│                               │                              │
│  TTL: 1 hour (auto cleanup)   │  Permanent storage           │
└─────────────────────────────────────────────────────────────┘
"""

import logging
import json
import re
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import redis.asyncio as redis
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import DESCENDING

from ..models.conversation import (
    ChatMessage, ChatSession, ConversationState,
    MessageRole, SessionInfo
)
from ..config.settings import Settings


class ConversationService:
    """
    Manages conversation history and state.
    
    KEY CONCEPTS:
    - MongoDB: Full conversation history (all messages)
    - Redis: Current state ONLY (UPSERT, not history)
    
    Turn Memory (5 turns):
    - Only for resolving references like "cái đó", "anh ấy"
    - Stored in Redis ConversationState.recent_queries
    - NOT the full history
    """
    
    # Configuration
    REDIS_STATE_TTL = 3600  # 1 hour TTL for conversation state
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.logger = logging.getLogger(__name__)
        
        # Redis connection
        self.redis_url = settings.redis_url or "redis://localhost:6379"
        self.redis_client: Optional[redis.Redis] = None
        
        # MongoDB connection
        self.mongo_url = settings.mongodb_url or "mongodb://localhost:27017"
        self.mongo_client: Optional[AsyncIOMotorClient] = None
        self.db: Optional[AsyncIOMotorDatabase] = None
        self.collection_name = "chat_sessions"
        
        self.logger.info("ConversationService initialized")
    
    async def connect(self):
        """Connect to Redis and MongoDB."""
        try:
            # Connect to Redis
            self.redis_client = redis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True
            )
            await self.redis_client.ping()
            self.logger.info("Connected to Redis")
            
            # Connect to MongoDB
            self.mongo_client = AsyncIOMotorClient(self.mongo_url)
            self.db = self.mongo_client.qdrant_rag
            
            # Create indexes
            await self.db[self.collection_name].create_index("updated_at")
            await self.db[self.collection_name].create_index("created_at")
            
            self.logger.info("Connected to MongoDB")
            
        except Exception as e:
            self.logger.error(f"Failed to connect: {e}")
            raise
    
    async def disconnect(self):
        """Disconnect from databases."""
        if self.redis_client:
            await self.redis_client.close()
        if self.mongo_client:
            self.mongo_client.close()
    
    # ==================== Session Management ====================
    
    async def create_session(self, session_id: Optional[str] = None) -> ChatSession:
        """Create a new chat session."""
        import uuid
        session = ChatSession(
            session_id=session_id or str(uuid.uuid4()),
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow()
        )
        
        # Save to MongoDB
        await self.db[self.collection_name].insert_one(session.to_mongo_dict())
        
        # Initialize state in Redis
        state = ConversationState(session_id=session.session_id)
        await self._save_state_to_redis(state)
        
        self.logger.info(f"Created new session: {session.session_id}")
        return session
    
    async def get_session(self, session_id: str) -> Optional[ChatSession]:
        """Get a session by ID."""
        doc = await self.db[self.collection_name].find_one({"_id": session_id})
        if doc:
            return ChatSession.from_mongo_dict(doc)
        return None
    
    async def get_or_create_session(self, session_id: Optional[str]) -> ChatSession:
        """Get existing session or create new one."""
        if session_id:
            session = await self.get_session(session_id)
            if session:
                return session
        
        return await self.create_session(session_id)
    
    async def list_sessions(
        self, 
        page: int = 1, 
        page_size: int = 20
    ) -> Tuple[List[SessionInfo], int]:
        """List all sessions with pagination."""
        skip = (page - 1) * page_size
        
        # Get total count
        total = await self.db[self.collection_name].count_documents({})
        
        # Get sessions
        cursor = self.db[self.collection_name].find(
            {},
            {"_id": 1, "title": 1, "message_count": 1, "created_at": 1, "updated_at": 1, "messages": {"$slice": -1}}
        ).sort("updated_at", DESCENDING).skip(skip).limit(page_size)
        
        sessions = []
        async for doc in cursor:
            last_preview = None
            if doc.get("messages"):
                last_msg = doc["messages"][0]
                last_preview = last_msg.get("content", "")[:100]
            
            sessions.append(SessionInfo(
                session_id=doc["_id"],
                title=doc.get("title"),
                message_count=doc.get("message_count", 0),
                created_at=doc.get("created_at", datetime.utcnow()),
                updated_at=doc.get("updated_at", datetime.utcnow()),
                last_message_preview=last_preview
            ))
        
        return sessions, total
    
    async def delete_session(self, session_id: str) -> bool:
        """Delete a session and its state."""
        # Delete from MongoDB
        result = await self.db[self.collection_name].delete_one({"_id": session_id})
        
        # Delete from Redis
        await self.redis_client.delete(f"conv_state:{session_id}")
        
        return result.deleted_count > 0
    
    # ==================== Message Management ====================
    
    async def add_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        **kwargs
    ) -> ChatMessage:
        """Add a message to the session."""
        message = ChatMessage(
            role=role,
            content=content,
            **kwargs
        )
        
        # Update MongoDB
        update_data = {
            "$push": {"messages": message.model_dump()},
            "$inc": {"message_count": 1},
            "$set": {"updated_at": datetime.utcnow()}
        }
        
        # Set title from first user message
        session = await self.get_session(session_id)
        if session and not session.title and role == MessageRole.USER:
            update_data["$set"]["title"] = content[:50] + ("..." if len(content) > 50 else "")
        
        await self.db[self.collection_name].update_one(
            {"_id": session_id},
            update_data
        )
        
        return message
    
    async def get_recent_messages(
        self, 
        session_id: str, 
        limit: int = 10
    ) -> List[ChatMessage]:
        """Get recent messages from a session."""
        doc = await self.db[self.collection_name].find_one(
            {"_id": session_id},
            {"messages": {"$slice": -limit}}
        )
        
        if doc and doc.get("messages"):
            return [ChatMessage(**msg) for msg in doc["messages"]]
        return []
    
    # ==================== Conversation State (Redis) ====================
    
    async def get_state(self, session_id: str) -> ConversationState:
        """Get conversation state from Redis."""
        key = f"conv_state:{session_id}"
        
        data = await self.redis_client.hgetall(key)
        
        if data:
            return ConversationState.from_redis_dict(data)
        
        # Create new state if not exists
        state = ConversationState(session_id=session_id)
        await self._save_state_to_redis(state)
        return state
    
    async def _save_state_to_redis(self, state: ConversationState):
        """Save state to Redis with TTL."""
        key = f"conv_state:{state.session_id}"
        
        await self.redis_client.hset(key, mapping=state.to_redis_dict())
        await self.redis_client.expire(key, self.REDIS_STATE_TTL)
    
    async def update_state_after_turn(
        self,
        session_id: str,
        user_query: str,
        resolved_query: str,
        retrieved_doc_ids: List[str],
        extracted_entities: Optional[Dict[str, str]] = None,
        current_topic: Optional[str] = None
    ) -> ConversationState:
        """
        UPSERT conversation state after a turn.
        
        This overwrites the current state with new values:
        1. Add query to recent_queries (auto-trims to last 5)
        2. Update current_entities (UPSERT)
        3. Update retrieval context
        
        NOT appending to history - just updating current state.
        """
        state = await self.get_state(session_id)
        
        # Add query to turn memory (method handles the 5-turn limit)
        state.add_query(user_query)
        
        # Update retrieval context
        state.last_search_query = resolved_query
        state.last_doc_ids = retrieved_doc_ids[:10]
        
        # Update entities (UPSERT - overwrite existing keys)
        if extracted_entities:
            state.update_entities(extracted_entities)
        
        # Update topic if provided
        if current_topic:
            state.current_topic = current_topic
        
        # UPSERT to Redis (overwrite entire state)
        await self._save_state_to_redis(state)
        
        return state
    
    # ==================== Reference Resolution ====================
    
    async def resolve_references(
        self,
        session_id: str,
        query: str
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Resolve references in query using conversation state.
        
        Examples:
        - "cái đó là gì?" → "Harry Potter là gì?" (if 'đó' refers to 'Harry Potter')
        - "tell me more" → "tell me more about [last topic]"
        - "what about him?" → "what about [last mentioned person]?"
        
        Returns:
            Tuple of (resolved_query, debug_info)
        """
        state = await self.get_state(session_id)
        resolved = query
        debug_info = {
            "original": query,
            "resolutions": [],
            "state_used": {
                "recent_queries": state.recent_queries,  # Max 5 turns
                "entities": state.current_entities,
                "last_topic": state.current_topic
            }
        }
        
        # Reference patterns (Vietnamese + English)
        reference_patterns = {
            # Vietnamese
            r'\b(cái đó|điều đó|nó)\b': self._resolve_it,
            r'\b(ở trên|phía trên|vừa nói)\b': self._resolve_above,
            r'\b(người đó|anh ấy|cô ấy|họ)\b': self._resolve_person,
            r'\b(tiếp tục|thêm nữa|chi tiết hơn)\b': self._resolve_continue,
            
            # English
            r'\b(it|that|this)\b': self._resolve_it,
            r'\b(above|previous|earlier)\b': self._resolve_above,
            r'\b(he|she|they|him|her|them)\b': self._resolve_person,
            r'\b(more|continue|elaborate)\b': self._resolve_continue,
        }
        
        for pattern, resolver in reference_patterns.items():
            if re.search(pattern, query, re.IGNORECASE):
                resolved, resolution = resolver(resolved, state)
                if resolution:
                    debug_info["resolutions"].append(resolution)
        
        # If query is very short and seems like a follow-up
        if len(query.split()) <= 3 and not debug_info["resolutions"]:
            # Check if it's a follow-up question
            if any(q in query.lower() for q in ["what", "how", "why", "who", "khi nào", "như thế nào", "tại sao"]):
                if state.current_topic:
                    resolved = f"{query} about {state.current_topic}"
                    debug_info["resolutions"].append({
                        "type": "topic_addition",
                        "added": state.current_topic
                    })
        
        debug_info["resolved"] = resolved
        return resolved, debug_info
    
    def _resolve_it(self, query: str, state: ConversationState) -> Tuple[str, Optional[Dict]]:
        """Resolve 'it', 'that', 'cái đó' references."""
        # Try to find what 'it' refers to
        referent = None
        
        # Check current entities (UPSERT state)
        for key in ['it', 'that', 'this', 'đó', 'nó', 'topic']:
            if key in state.current_entities:
                referent = state.current_entities[key]
                break
        
        # Fall back to current topic
        if not referent and state.current_topic:
            referent = state.current_topic
        
        # Fall back to last search query subject
        if not referent and state.last_search_query:
            # Extract main subject from last query
            words = state.last_search_query.split()[:5]
            referent = " ".join(words)
        
        if referent:
            # Replace reference with actual entity
            patterns = [r'\b(cái đó|điều đó|nó)\b', r'\b(it|that|this)\b']
            for pattern in patterns:
                query = re.sub(pattern, referent, query, flags=re.IGNORECASE, count=1)
            
            return query, {"type": "it_resolution", "resolved_to": referent}
        
        return query, None
    
    def _resolve_above(self, query: str, state: ConversationState) -> Tuple[str, Optional[Dict]]:
        """Resolve 'above', 'previous', 'ở trên' references."""
        if state.recent_queries:
            last_query = state.recent_queries[-1]
            # Add context from last query
            query = f"{query} (referring to: {last_query})"
            return query, {"type": "above_resolution", "context": last_query}
        return query, None
    
    def _resolve_person(self, query: str, state: ConversationState) -> Tuple[str, Optional[Dict]]:
        """Resolve person references like 'he', 'she', 'anh ấy'."""
        # Look for person entities in current state
        for key in ['he', 'she', 'him', 'her', 'anh ấy', 'cô ấy', 'person']:
            if key in state.current_entities:
                person = state.current_entities[key]
                patterns = [
                    r'\b(anh ấy|cô ấy|người đó)\b',
                    r'\b(he|she|him|her|they|them)\b'
                ]
                for pattern in patterns:
                    query = re.sub(pattern, person, query, flags=re.IGNORECASE, count=1)
                return query, {"type": "person_resolution", "resolved_to": person}
        
        return query, None
    
    def _resolve_continue(self, query: str, state: ConversationState) -> Tuple[str, Optional[Dict]]:
        """Resolve 'continue', 'more', 'tiếp tục' requests."""
        if state.last_search_query:
            # Expand the query with last context
            query = f"{query} {state.last_search_query}"
            return query, {"type": "continue_resolution", "added_context": state.last_search_query}
        return query, None
    
    # ==================== Entity Extraction ====================
    
    def extract_entities_from_response(
        self,
        response: str,
        query: str
    ) -> Dict[str, str]:
        """
        Extract entities from response for future reference resolution.
        
        This is a simple implementation - could be enhanced with NER.
        """
        entities = {}
        
        # Extract quoted terms
        quoted = re.findall(r'"([^"]+)"', response)
        if quoted:
            entities["it"] = quoted[0]
            entities["that"] = quoted[0]
        
        # Extract capitalized terms (likely proper nouns)
        proper_nouns = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', response)
        if proper_nouns:
            # Filter common words
            common = {'The', 'This', 'That', 'Here', 'There', 'When', 'What', 'How', 'Why'}
            proper_nouns = [n for n in proper_nouns if n not in common]
            
            if proper_nouns:
                # Assume first proper noun is the main subject
                entities["it"] = proper_nouns[0]
                entities["that"] = proper_nouns[0]
                
                # Check if it looks like a person name
                if len(proper_nouns[0].split()) >= 2:
                    entities["he"] = proper_nouns[0]
                    entities["she"] = proper_nouns[0]
                    entities["person"] = proper_nouns[0]
        
        # Extract from query too
        query_nouns = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', query)
        for noun in query_nouns:
            if noun not in entities.values():
                entities.setdefault("topic", noun)
        
        return entities
    
    def extract_topic_keywords(self, query: str, response: str) -> List[str]:
        """Extract topic keywords from query and response."""
        # Simple keyword extraction
        text = f"{query} {response}"
        
        # Remove common words
        stopwords = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
            'could', 'should', 'may', 'might', 'must', 'shall',
            'this', 'that', 'these', 'those', 'what', 'which', 'who',
            'là', 'và', 'của', 'trong', 'với', 'cho', 'đến', 'từ',
            'về', 'tại', 'theo', 'như', 'được', 'có', 'không'
        }
        
        words = re.findall(r'\b\w+\b', text.lower())
        keywords = [w for w in words if len(w) > 3 and w not in stopwords]
        
        # Get unique keywords, maintain order
        seen = set()
        unique = []
        for k in keywords:
            if k not in seen:
                seen.add(k)
                unique.append(k)
        
        return unique[:10]  # Max 10 keywords

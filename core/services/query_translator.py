"""
Query Translator for multilingual RAG support.

This module provides:
- Language detection (Vietnamese vs English)
- Query translation using Groq LLaMA-3.1-8b
- Redis caching for translations
"""

from typing import Tuple, Optional, Dict, Any
from groq import Groq
import redis
import logging
import hashlib
import json
import re

from ..config.settings import Settings


class QueryTranslator:
    """
    Translates non-English queries to English for vector search.
    
    Flow:
    1. Detect language (Vietnamese / English / Other)
    2. If Vietnamese → Translate to English via Groq
    3. Cache translations in Redis (TTL 24h)
    4. Return translated query for vector search
    """
    
    # Vietnamese character patterns
    VIETNAMESE_CHARS = set('àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ')
    VIETNAMESE_CHARS.update(set('ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ'))
    
    # Common Vietnamese words for detection
    VIETNAMESE_WORDS = {
        'là', 'và', 'của', 'có', 'không', 'được', 'cho', 'này', 'đó', 'với',
        'trong', 'một', 'những', 'các', 'cái', 'người', 'ai', 'gì', 'nào',
        'thì', 'để', 'như', 'nhưng', 'đã', 'sẽ', 'đang', 'còn', 'khi', 'nếu',
        'về', 'từ', 'theo', 'ra', 'vào', 'lên', 'xuống', 'đến', 'bởi', 'vì',
        'tại', 'ở', 'trên', 'dưới', 'giữa', 'ngoài', 'sau', 'trước', 'bên',
        'anh', 'ấy', 'họ', 'chúng', 'tôi', 'bạn', 'em', 'chị', 'cô', 'ông',
        'làm', 'sao', 'thế', 'nơi', 'đâu', 'bao', 'nhiêu', 'lúc', 'lần'
    }
    
    # Cache settings
    CACHE_PREFIX = "query_translation:"
    CACHE_TTL = 86400  # 24 hours
    
    def __init__(self, settings: Settings):
        """Initialize Query Translator."""
        self.settings = settings
        self.logger = logging.getLogger(__name__)
        
        # Initialize Groq client
        self.groq_client = Groq(api_key=settings.groq_api_key)
        self.model = settings.groq_model
        
        # Initialize Redis client
        self.redis_client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password or None,
            db=settings.redis_db,
            decode_responses=True
        )
        
        self.logger.info(f"Query Translator initialized with model: {self.model}")
    
    def detect_language(self, text: str) -> str:
        """
        Detect if text is Vietnamese or English.
        
        Returns: "vietnamese", "english", or "unknown"
        """
        text_lower = text.lower()
        words = set(re.findall(r'\b\w+\b', text_lower))
        
        # Check for Vietnamese characters
        has_vn_chars = any(c in self.VIETNAMESE_CHARS for c in text)
        
        # Check for Vietnamese words
        vn_word_count = len(words.intersection(self.VIETNAMESE_WORDS))
        vn_word_ratio = vn_word_count / max(len(words), 1)
        
        # Decision logic
        if has_vn_chars or vn_word_ratio > 0.2:
            return "vietnamese"
        elif vn_word_ratio == 0 and not has_vn_chars:
            return "english"
        else:
            return "unknown"
    
    def _get_cache_key(self, query: str) -> str:
        """Generate cache key for query."""
        query_hash = hashlib.md5(query.lower().strip().encode()).hexdigest()
        return f"{self.CACHE_PREFIX}{query_hash}"
    
    def _get_cached_translation(self, query: str) -> Optional[str]:
        """Get translation from Redis cache."""
        try:
            cache_key = self._get_cache_key(query)
            cached = self.redis_client.get(cache_key)
            if cached:
                self.logger.debug(f"Cache hit for query: {query[:50]}...")
                return cached
        except Exception as e:
            self.logger.warning(f"Redis cache read error: {e}")
        return None
    
    def _cache_translation(self, query: str, translation: str) -> None:
        """Cache translation in Redis."""
        try:
            cache_key = self._get_cache_key(query)
            self.redis_client.setex(cache_key, self.CACHE_TTL, translation)
            self.logger.debug(f"Cached translation for: {query[:50]}...")
        except Exception as e:
            self.logger.warning(f"Redis cache write error: {e}")
    
    def translate_query(self, query: str) -> Tuple[str, Dict[str, Any]]:
        """
        Translate query to English if needed.
        
        Returns:
            Tuple of (translated_query, debug_info)
            
        debug_info contains:
            - original_query: str
            - detected_language: str
            - translated: bool
            - cached: bool
            - translated_query: str
        """
        debug_info = {
            "original_query": query,
            "detected_language": None,
            "translated": False,
            "cached": False,
            "translated_query": query
        }
        
        # Detect language
        language = self.detect_language(query)
        debug_info["detected_language"] = language
        
        # If already English, pass through
        if language == "english":
            self.logger.info(f"Query is English, passing through: {query[:50]}...")
            return query, debug_info
        
        # Check cache first
        cached_translation = self._get_cached_translation(query)
        if cached_translation:
            debug_info["translated"] = True
            debug_info["cached"] = True
            debug_info["translated_query"] = cached_translation
            self.logger.info(f"Using cached translation: {query[:30]}... → {cached_translation[:30]}...")
            return cached_translation, debug_info
        
        # Translate using Groq
        try:
            translated = self._translate_with_groq(query)
            
            # Cache the translation
            self._cache_translation(query, translated)
            
            debug_info["translated"] = True
            debug_info["cached"] = False
            debug_info["translated_query"] = translated
            
            self.logger.info(f"Translated: {query[:30]}... → {translated[:30]}...")
            return translated, debug_info
            
        except Exception as e:
            self.logger.error(f"Translation error: {e}")
            # Fallback to original query
            return query, debug_info
    
    def _translate_with_groq(self, query: str) -> str:
        """Translate query using Groq LLaMA."""
        
        system_prompt = """You are a translation assistant for a RAG (Retrieval Augmented Generation) system.

Your task is to translate the user's query from Vietnamese to English for vector database search.

RULES:
1. Translate the query to natural English that would match English documents
2. Preserve the meaning and intent of the original query
3. For proper nouns (names, places, titles), translate if there's a known English equivalent:
   - "Hòn đá phù thủy" → "Philosopher's Stone" or "Sorcerer's Stone"
   - "Harry Potter" → "Harry Potter" (keep as is)
   - "Trường Hogwarts" → "Hogwarts School"
4. Keep the query format as a question if original is a question
5. Output ONLY the translated query, nothing else
6. Do NOT add any explanation or notes

Examples:
- "Harry Potter là ai?" → "Who is Harry Potter?"
- "Hòn đá phù thủy là gì?" → "What is the Philosopher's Stone?"
- "Anh ấy học ở đâu?" → "Where does he study?"
- "Cây đũa thần của Dumbledore làm từ gì?" → "What is Dumbledore's wand made of?"
"""
        
        response = self.groq_client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.1,  # Low temperature for consistent translation
            max_tokens=200
        )
        
        translated = response.choices[0].message.content.strip()
        
        # Clean up any quotes or extra formatting
        translated = translated.strip('"\'')
        
        return translated
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get translation cache statistics."""
        try:
            keys = self.redis_client.keys(f"{self.CACHE_PREFIX}*")
            return {
                "cached_translations": len(keys),
                "cache_prefix": self.CACHE_PREFIX,
                "cache_ttl_hours": self.CACHE_TTL / 3600
            }
        except Exception as e:
            return {"error": str(e)}
    
    def clear_cache(self) -> int:
        """Clear all translation cache. Returns number of keys deleted."""
        try:
            keys = self.redis_client.keys(f"{self.CACHE_PREFIX}*")
            if keys:
                return self.redis_client.delete(*keys)
            return 0
        except Exception as e:
            self.logger.error(f"Cache clear error: {e}")
            return 0

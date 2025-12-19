"""
Configuration settings for QdrantRAG.

This module provides centralized configuration management using Pydantic settings
with environment variable support and validation.
"""

from typing import Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # Ollama Configuration (Local LLM)
    ollama_host: str = Field("http://localhost:11434", env="OLLAMA_HOST")
    ollama_model: str = Field("phi3:mini", env="OLLAMA_MODEL")
    
    # FastEmbed Configuration (Local Embeddings)
    dense_embedding_model: str = Field("sentence-transformers/all-MiniLM-L6-v2", env="DENSE_EMBEDDING_MODEL")
    sparse_embedding_model: str = Field("Qdrant/bm25", env="SPARSE_EMBEDDING_MODEL")
    late_interaction_model: str = Field("colbert-ir/colbertv2.0", env="LATE_INTERACTION_MODEL")
    
    # Qdrant Configuration
    qdrant_host: str = Field("localhost", env="QDRANT_HOST")
    qdrant_port: int = Field(6333, env="QDRANT_PORT")
    qdrant_collection_name: str = Field("hybrid_search_collection", env="QDRANT_COLLECTION_NAME")
    qdrant_api_key: Optional[str] = Field(None, env="QDRANT_API_KEY")
    
    # Redis Configuration (Optional)
    redis_host: str = Field("localhost", env="REDIS_HOST")
    redis_port: int = Field(6379, env="REDIS_PORT")
    redis_password: Optional[str] = Field(None, env="REDIS_PASSWORD")
    redis_db: int = Field(0, env="REDIS_DB")
    
    # MongoDB Configuration
    mongodb_host: str = Field("localhost", env="MONGODB_HOST")
    mongodb_port: int = Field(27017, env="MONGODB_PORT")
    mongodb_database: str = Field("qdrant_rag", env="MONGODB_DATABASE")
    
    # Application Configuration
    log_level: str = Field("INFO", env="LOG_LEVEL")
    max_search_results: int = Field(10, env="MAX_SEARCH_RESULTS")
    prefetch_limit: int = Field(20, env="PREFETCH_LIMIT")
    min_search_score: float = Field(0.3, env="MIN_SEARCH_SCORE")
    
    # Embedding Configuration
    max_tokens_per_chunk: int = Field(512, env="MAX_TOKENS_PER_CHUNK")
    chunk_overlap_tokens: int = Field(50, env="CHUNK_OVERLAP_TOKENS")
    batch_size: int = Field(32, env="BATCH_SIZE")
    
    # Advanced Chunking Strategy (Production)
    chunking_strategy: str = Field("semantic", env="CHUNKING_STRATEGY")  # fixed_size, sentence, semantic, hierarchical
    target_chunk_size: int = Field(500, env="TARGET_CHUNK_SIZE")  # Target words per chunk
    max_chunk_size: int = Field(750, env="MAX_CHUNK_SIZE")  # Hard limit
    min_chunk_size: int = Field(100, env="MIN_CHUNK_SIZE")  # Minimum viable chunk
    overlap_sentences: int = Field(2, env="OVERLAP_SENTENCES")  # Sentence overlap for context
    
    # Text Preprocessing (Production)
    preprocessing_strategy: str = Field("moderate", env="PREPROCESSING_STRATEGY")  # minimal, moderate, aggressive
    enable_deduplication: bool = Field(True, env="ENABLE_DEDUPLICATION")
    
    # Embedding Quality Monitoring (Production)
    enable_quality_monitoring: bool = Field(True, env="ENABLE_QUALITY_MONITORING")
    quality_alert_threshold: float = Field(0.1, env="QUALITY_ALERT_THRESHOLD")  # Alert if >10% anomalies
    
    # Response Generation
    max_response_tokens: int = Field(1000, env="MAX_RESPONSE_TOKENS")
    response_temperature: float = Field(0.1, env="RESPONSE_TEMPERATURE")
    max_sources_per_response: int = Field(5, env="MAX_SOURCES_PER_RESPONSE")
    
    # Conversation Configuration
    max_turn_memory: int = Field(5, env="MAX_TURN_MEMORY")
    
    # OpenRouter Configuration (Cloud LLM)
    openrouter_api_key: Optional[str] = Field(None, env="OPENROUTER_API_KEY")
    openrouter_model: str = Field("z-ai/glm-4.5-air:free", env="OPENROUTER_MODEL")
    openrouter_base_url: str = Field("https://openrouter.ai/api/v1", env="OPENROUTER_BASE_URL")
    
    # Groq Configuration (Cloud LLM - Fast inference)
    groq_api_key: Optional[str] = Field(None, env="GROQ_API_KEY")
    groq_model: str = Field("llama-3.1-8b-instant", env="GROQ_MODEL")
    
    # LLM Provider Selection: "ollama", "openrouter", or "groq"
    llm_provider: str = Field("groq", env="LLM_PROVIDER")
    
    # Development Settings
    debug: bool = Field(False, env="DEBUG")
    environment: str = Field("development", env="ENVIRONMENT")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        
    @field_validator("prefetch_limit")
    @classmethod
    def validate_prefetch_limit(cls, v):
        """Ensure prefetch limit is reasonable."""
        if not 5 <= v <= 100:
            raise ValueError("Prefetch limit must be between 5 and 100")
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v):
        """Ensure log level is valid."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in valid_levels:
            raise ValueError(f"Log level must be one of {valid_levels}")
        return v.upper()

    @field_validator("environment")
    @classmethod
    def validate_environment(cls, v):
        """Ensure environment is valid."""
        valid_envs = ["development", "staging", "production"]
        if v.lower() not in valid_envs:
            raise ValueError(f"Environment must be one of {valid_envs}")
        return v.lower()

    @property
    def qdrant_url(self) -> str:
        """Get the full Qdrant URL."""
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def redis_url(self) -> str:
        """Get the full Redis URL."""
        if self.redis_password:
            return (
                f"redis://:{self.redis_password}@{self.redis_host}:"
                f"{self.redis_port}/{self.redis_db}"
            )
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"

    @property
    def mongodb_url(self) -> str:
        """Get the full MongoDB URL."""
        return f"mongodb://{self.mongodb_host}:{self.mongodb_port}"

    @property
    def is_production(self) -> bool:
        """Check if running in production environment."""
        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        """Check if running in development environment."""
        return self.environment == "development"


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get the global settings instance."""
    return settings


def reload_settings() -> Settings:
    """Reload settings from environment variables."""
    global settings
    settings = Settings()
    return settings

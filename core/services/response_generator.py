"""
Intelligent response generation using Ollama with local LLM (phi3:mini).

This module provides advanced response generation capabilities using locally
running LLMs through Ollama, with structured output and quality analysis.
"""

from typing import List, Dict, Any, Optional
import ollama
import logging
import time
# import json
import re
# from datetime import datetime

from ..models.search_result import SearchResult, ResponseAnalysis
from ..config.settings import Settings


class ResponseGenerator:
    """Advanced response generation using Ollama with local LLM."""
    
    def __init__(self, settings: Settings):
        """Initialize response generator with Ollama."""
        self.settings = settings
        self.logger = logging.getLogger(__name__)
        
        # Ollama configuration
        self.ollama_host = settings.ollama_host
        self.model = settings.ollama_model
        
        # Response configuration
        self.max_sources = settings.max_sources_per_response
        self.temperature = settings.response_temperature
        self.max_tokens = settings.max_response_tokens
        
        # Initialize Ollama client
        self.client = ollama.Client(host=self.ollama_host)
        
        self.logger.info(f"Initialized Ollama response generator with model: {self.model}")
    
    async def generate_response(
        self,
        query: str,
        search_results: List[SearchResult],
        max_sources: Optional[int] = None,
        temperature: Optional[float] = None,
        custom_instructions: Optional[str] = None,
        original_query: Optional[str] = None,
        original_language: Optional[str] = None
    ) -> ResponseAnalysis:
        """Generate intelligent response with quality analysis using Ollama."""
        start_time = time.time()
        
        max_sources = max_sources or self.max_sources
        temperature = temperature or self.temperature
        
        if not search_results:
            return self._create_no_results_response(query, start_time)
        
        # Select top sources based on combined score
        top_sources = sorted(search_results, key=lambda x: x.combined_score, reverse=True)[:max_sources]
        
        self.logger.info(f"Generating response using {len(top_sources)} sources with {self.model}")
        
        # Build context from sources
        context = self._build_context(top_sources)
        
        # Create system prompt with response guidelines
        system_prompt = self._create_system_prompt(custom_instructions, original_language)
        
        # Create user prompt (include original query for terminology)
        user_prompt = self._create_user_prompt(query, context, original_query)
        
        try:
            # Generate response using Ollama
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                options={
                    "temperature": temperature,
                    "num_predict": self.max_tokens
                }
            )
            
            # Extract response content
            answer_text = response["message"]["content"]
            
            # Parse structured response
            parsed_response = self._parse_response(answer_text, top_sources)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Create ResponseAnalysis object
            result = ResponseAnalysis(
                answer=parsed_response["answer"],
                confidence_score=parsed_response["confidence"],
                source_coverage=parsed_response["source_coverage"],
                reasoning_steps=parsed_response["reasoning_steps"],
                sources_used=parsed_response["sources_used"],
                source_details=[result.get_source_info() for result in top_sources],
                limitations=parsed_response.get("limitations", ""),
                processing_time=processing_time,
                query=query,
                search_results_count=len(search_results),
                model_used=self.model,
                token_count=len(answer_text.split())
            )
            
            self.logger.info(
                f"Response generated in {processing_time:.3f}s, "
                f"confidence: {result.confidence_score:.3f}, "
                f"sources used: {len(result.sources_used)}"
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error generating response: {e}")
            return self._create_error_response(query, str(e), start_time)
    
    def _parse_response(self, response_text: str, sources: List[SearchResult]) -> Dict[str, Any]:
        """Parse the LLM response to extract structured information."""
        # Default values
        result = {
            "answer": response_text,
            "confidence": 0.7,
            "source_coverage": len(sources) / max(len(sources), 1),
            "reasoning_steps": [],
            "sources_used": [],
            "limitations": ""
        }
        
        # Try to extract confidence from response
        confidence_match = re.search(r'confidence[:\s]+(\d+(?:\.\d+)?)[%]?', response_text.lower())
        if confidence_match:
            conf_value = float(confidence_match.group(1))
            result["confidence"] = conf_value / 100 if conf_value > 1 else conf_value
        
        # Extract source references (e.g., "Source 1", "[1]", etc.)
        source_refs = re.findall(r'(?:source\s*|[\[\(])(\d+)(?:[\]\)])?', response_text.lower())
        if source_refs:
            result["sources_used"] = list(set(f"source_{ref}" for ref in source_refs))
        else:
            # Default to using all sources
            result["sources_used"] = [f"source_{i+1}" for i in range(len(sources))]
        
        # Extract reasoning steps if present
        lines = response_text.split('\n')
        reasoning_steps = []
        for line in lines:
            line = line.strip()
            if line and (line.startswith(('1.', '2.', '3.', '4.', '5.', '-', '•', '*'))):
                # Clean up the line
                clean_line = re.sub(r'^[\d\.\-\•\*]+\s*', '', line)
                if len(clean_line) > 10:  # Only add meaningful steps
                    reasoning_steps.append(clean_line)
        
        if reasoning_steps:
            result["reasoning_steps"] = reasoning_steps[:5]  # Limit to 5 steps
        else:
            # Create default reasoning steps
            result["reasoning_steps"] = [
                f"Analyzed {len(sources)} relevant sources",
                "Synthesized information across sources",
                "Generated comprehensive response"
            ]
        
        # Extract limitations if mentioned
        limitations_match = re.search(r'limitation[s]?[:\s]+(.*?)(?:\n|$)', response_text.lower())
        if limitations_match:
            result["limitations"] = limitations_match.group(1).strip()
        
        return result
    
    def _build_context(self, search_results: List[SearchResult]) -> str:
        """Build structured context from search results."""
        context_parts = []
        
        for i, result in enumerate(search_results, 1):
            # Get title if available
            title = result.metadata.get("title", "")
            title_str = f" - {title}" if title else ""
            
            context_parts.append(f"""[{i}]{title_str}
{result.content}
""")
        
        return "\n".join(context_parts)
    
    def _create_system_prompt(self, custom_instructions: Optional[str] = None, original_language: Optional[str] = None) -> str:
        """Create comprehensive system prompt for response generation."""
        # Determine response language
        if original_language == "vietnamese":
            language_instruction = "\n7. IMPORTANT: You MUST respond in Vietnamese (Tiếng Việt) because the user asked in Vietnamese."
        else:
            language_instruction = ""
        
        base_prompt = f"""You are a helpful AI assistant. Your task is to answer the user's question using ONLY the provided context.

    STRICT RULES:
    1. Use ONLY information that is explicitly present in the provided context.
    2. If the context does NOT contain relevant information to answer the question, respond EXACTLY with this phrase and nothing else:
    "Tôi không có thông tin về điều đó trong cơ sở dữ liệu." (if responding in Vietnamese)
    OR "I don't have information about that in my knowledge base." (if responding in English)
    3. NEVER add extra explanations, repeat the question, or describe what the context does or does not contain.
    4. NEVER make up information or use external/general knowledge.
    5. When answering, be concise and natural — 2–4 sentences is usually sufficient.
    6. NEVER mention sources, document IDs, scores, titles, or refer to the context itself.{language_instruction}

    Answer directly and naturally based solely on the context."""
        
        if custom_instructions:
            base_prompt += f"\n\nAdditional instructions: {custom_instructions}"
        
        return base_prompt
    
    def _create_user_prompt(self, query: str, context: str, original_query: Optional[str] = None) -> str:
        """Create structured user prompt with query and context."""
        # If there's an original query (e.g., Vietnamese), include it so LLM uses correct terminology
        if original_query and original_query != query:
            return f"""Context:
{context}

Question (translated for search): {query}
Original question from user: {original_query}

Answer the question briefly and directly based on the context above.
IMPORTANT: Use the exact terminology from the user's original question. For example, if the user asked about "chim cú" (owl), respond using "chim cú", not "chim ưng" (hawk)."""
        else:
            return f"""Context:
{context}

Question: {query}

Answer the question briefly and directly based on the context above."""
    
    def _create_no_results_response(self, query: str, start_time: float) -> ResponseAnalysis:
        """Create response when no search results are available."""
        processing_time = time.time() - start_time
        
        return ResponseAnalysis(
            answer="I apologize, but I couldn't find any relevant information to answer your question. This could be because the query didn't match any documents in the knowledge base, or the search criteria were too restrictive.",
            confidence_score=0.0,
            source_coverage=0.0,
            reasoning_steps=[
                "No search results were returned for the query",
                "Cannot provide an answer without source material",
                "Suggesting query refinement or broader search terms"
            ],
            sources_used=[],
            source_details=[],
            limitations="No relevant sources found in the knowledge base for this query.",
            processing_time=processing_time,
            query=query,
            search_results_count=0,
            model_used=self.model
        )
    
    def _create_error_response(self, query: str, error_message: str, start_time: float) -> ResponseAnalysis:
        """Create response when an error occurs during generation."""
        processing_time = time.time() - start_time
        
        return ResponseAnalysis(
            answer="I encountered an error while generating a response to your question. Please try again or rephrase your query.",
            confidence_score=0.0,
            source_coverage=0.0,
            reasoning_steps=[
                "Error occurred during response generation",
                f"Error details: {error_message}",
                "Unable to complete analysis"
            ],
            sources_used=[],
            source_details=[],
            limitations=f"Response generation failed due to technical error: {error_message}",
            processing_time=processing_time,
            query=query,
            search_results_count=0,
            model_used=self.model
        )
    
    def generate_summary(self, search_results: List[SearchResult], max_length: int = 200) -> str:
        """Generate a brief summary of search results."""
        if not search_results:
            return "No results found."
        
        # Extract key information
        total_results = len(search_results)
        avg_score = sum(r.combined_score for r in search_results) / total_results
        top_score = max(r.combined_score for r in search_results)
        
        # Get source types
        source_types = set(str(r.result_type) for r in search_results)
        
        # Create summary
        summary = f"Found {total_results} results with average relevance of {avg_score:.2f}. "
        summary += f"Top result scored {top_score:.2f}. "
        summary += f"Results include: {', '.join(source_types)}."
        
        return summary[:max_length]
    
    def validate_response_quality(self, response: ResponseAnalysis) -> Dict[str, Any]:
        """Validate and assess response quality."""
        quality_metrics = {
            "overall_quality": "good",
            "issues": [],
            "recommendations": []
        }
        
        # Check confidence level
        if response.confidence_score < 0.3:
            quality_metrics["issues"].append("Low confidence score")
            quality_metrics["recommendations"].append("Consider gathering more sources")
        
        # Check source usage
        if response.source_coverage < 0.5:
            quality_metrics["issues"].append("Low source coverage")
            quality_metrics["recommendations"].append("Utilize more available sources")
        
        # Check answer length
        if len(response.answer.split()) < 20:
            quality_metrics["issues"].append("Answer may be too brief")
            quality_metrics["recommendations"].append("Provide more detailed explanation")
        
        # Check reasoning steps
        if len(response.reasoning_steps) < 2:
            quality_metrics["issues"].append("Insufficient reasoning detail")
            quality_metrics["recommendations"].append("Include more reasoning steps")
        
        # Determine overall quality
        if len(quality_metrics["issues"]) == 0:
            quality_metrics["overall_quality"] = "excellent"
        elif len(quality_metrics["issues"]) <= 2:
            quality_metrics["overall_quality"] = "good"
        else:
            quality_metrics["overall_quality"] = "needs_improvement"
        
        return quality_metrics
    
    def check_ollama_status(self) -> Dict[str, Any]:
        """Check if Ollama is running and the model is available."""
        try:
            # List available models
            models = self.client.list()
            # Handle both old and new Ollama API formats
            models_list = models.get("models", []) if isinstance(models, dict) else getattr(models, 'models', [])
            available_models = []
            for m in models_list:
                if isinstance(m, dict):
                    available_models.append(m.get("name", m.get("model", "")))
                else:
                    # Handle object-style response
                    available_models.append(getattr(m, 'model', getattr(m, 'name', str(m))))
            
            model_available = any(self.model in m for m in available_models)
            
            return {
                "status": "healthy",
                "ollama_host": self.ollama_host,
                "target_model": self.model,
                "model_available": model_available,
                "available_models": available_models
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "ollama_host": self.ollama_host,
                "target_model": self.model
            }

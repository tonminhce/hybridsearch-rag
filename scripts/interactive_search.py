#!/usr/bin/env python3
"""
Interactive search interface for QdrantRAG with Hybrid Search.

This script provides a command-line interface for searching documents
and generating responses using hybrid search with ColBERT reranking.
"""

import sys
import asyncio
import logging
from pathlib import Path
from typing import Optional, Dict, Any

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.config.settings import Settings
from core.database.qdrant_client import QdrantManager
from core.database.document_store import DocumentStore
from core.services.embedding_service import EmbeddingService
from core.services.search_engine import HybridSearchEngine
from core.services.response_generator import ResponseGenerator
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich.syntax import Syntax
from rich.markdown import Markdown


class InteractiveSearchInterface:
    """Interactive search interface with rich console output."""
    
    def __init__(self):
        """Initialize the search interface."""
        self.console = Console()
        self.settings = Settings()
        
        # Initialize services
        self.console.print("🔌 Initializing services...")
        self.embedding_service = EmbeddingService(self.settings)
        self.qdrant_manager = QdrantManager(self.settings)
        self.qdrant_manager.set_embedding_service(self.embedding_service)
        self.document_store = DocumentStore(self.qdrant_manager, self.settings)
        self.search_engine = HybridSearchEngine(
            self.qdrant_manager, 
            self.embedding_service, 
            self.settings
        )
        self.response_generator = ResponseGenerator(self.settings)
        
        # Search configuration
        self.current_filters = {}
        self.search_limit = 10
        self.prefetch_limit = self.settings.prefetch_limit
    
    def display_welcome(self):
        """Display welcome message and system status."""
        self.console.print(Panel.fit(
            "[bold blue]QdrantRAG Interactive Search[/bold blue]\n"
            "[cyan]Hybrid Search with ColBERT Reranking[/cyan]\n\n"
            "Commands:\n"
            "• [cyan]search <query>[/cyan] - Hybrid search with reranking\n"
            "• [cyan]ask <question>[/cyan] - Get AI-generated answers (phi3:mini)\n"
            "• [cyan]config[/cyan] - Configure search settings\n"
            "• [cyan]stats[/cyan] - Show database statistics\n"
            "• [cyan]models[/cyan] - Show model information\n"
            "• [cyan]help[/cyan] - Show detailed help\n"
            "• [cyan]quit[/cyan] - Exit the application",
            border_style="blue"
        ))
    
    async def check_system_status(self) -> bool:
        """Check if all systems are ready."""
        try:
            # Check Qdrant connection
            if not self.qdrant_manager.health_check():
                self.console.print("[red]❌ Cannot connect to Qdrant database[/red]")
                return False
            
            # Check collection
            collection_info = self.qdrant_manager.get_collection_info()
            if not collection_info:
                self.console.print("[yellow]⚠️  Collection not found, will be created on first ingestion[/yellow]")
            
            # Check Ollama
            ollama_status = self.response_generator.check_ollama_status()
            
            # Display status
            status_table = Table(title="System Status")
            status_table.add_column("Component", style="cyan")
            status_table.add_column("Status", style="green")
            
            status_table.add_row("Qdrant Database", "✅ Connected")
            
            if collection_info:
                points_count = collection_info.points_count if hasattr(collection_info, 'points_count') else 0
                status_table.add_row("Collection", f"✅ Ready ({points_count} points)")
            else:
                status_table.add_row("Collection", "⚠️ Not created yet")
            
            status_table.add_row("FastEmbed (Dense)", f"✅ {self.settings.dense_embedding_model}")
            status_table.add_row("FastEmbed (Sparse)", f"✅ {self.settings.sparse_embedding_model}")
            status_table.add_row("FastEmbed (ColBERT)", f"✅ {self.settings.late_interaction_model}")
            
            if ollama_status["status"] == "healthy":
                if ollama_status["model_available"]:
                    status_table.add_row("Ollama LLM", f"✅ {self.settings.ollama_model}")
                else:
                    status_table.add_row("Ollama LLM", f"⚠️ Model not found: {self.settings.ollama_model}")
                    self.console.print(f"[yellow]Run: ollama pull {self.settings.ollama_model}[/yellow]")
            else:
                status_table.add_row("Ollama LLM", f"❌ Not connected: {ollama_status.get('error', 'Unknown')}")
            
            self.console.print(status_table)
            return True
            
        except Exception as e:
            self.console.print(f"[red]❌ System check failed: {e}[/red]")
            return False
    
    async def search_documents(self, query: str) -> None:
        """Search documents using hybrid search with ColBERT reranking."""
        try:
            self.console.print(f"\n🔍 Hybrid Search: [bold]{query}[/bold]")
            self.console.print("   [dim]Stage 1: Dense + Sparse prefetch → Stage 2: ColBERT rerank[/dim]")
            
            # Perform hybrid search with reranking
            results = await self.search_engine.search(
                query=query,
                limit=self.search_limit,
                prefetch_limit=self.prefetch_limit,
                filters=self.current_filters if self.current_filters else None
            )
            
            if not results:
                self.console.print("[yellow]No results found[/yellow]")
                return
            
            # Display results
            self.console.print(f"\n📊 Found {len(results)} results (reranked by ColBERT):")
            
            for i, result in enumerate(results, 1):
                # Create result panel
                metadata_items = []
                for key, value in result.metadata.items():
                    if key in ["title", "author", "category", "source"]:
                        metadata_items.append(f"{key}: {value}")
                
                metadata_str = " | ".join(metadata_items) if metadata_items else "No metadata"
                
                content_preview = result.content[:300] + "..." if len(result.content) > 300 else result.content
                
                panel_content = f"""[bold]Content:[/bold]
{content_preview}

[bold]Metadata:[/bold] {metadata_str}
[bold]Score:[/bold] {result.combined_score:.4f} (ColBERT reranked) | [bold]Type:[/bold] {result.result_type}"""
                
                self.console.print(Panel(
                    panel_content,
                    title=f"Result {i} (Rank {result.rank})",
                    border_style="green" if i <= 3 else "blue"
                ))
            
        except Exception as e:
            self.console.print(f"[red]❌ Search failed: {e}[/red]")
            import traceback
            traceback.print_exc()
    
    async def ask_question(self, question: str) -> None:
        """Ask a question and get an AI-generated response using Ollama."""
        try:
            self.console.print(f"\n🤔 Question: [bold]{question}[/bold]")
            self.console.print("🔍 Searching with hybrid search + ColBERT reranking...")
            
            # Search for relevant documents
            search_results = await self.search_engine.search(
                query=question,
                limit=self.settings.max_sources_per_response,
                prefetch_limit=self.prefetch_limit,
                filters=self.current_filters if self.current_filters else None
            )
            
            if not search_results:
                self.console.print("[yellow]No relevant information found[/yellow]")
                return
            
            self.console.print(f"📚 Found {len(search_results)} relevant sources")
            self.console.print(f"🧠 Generating response with {self.settings.ollama_model}...")
            
            # Generate response
            response = await self.response_generator.generate_response(
                query=question,
                search_results=search_results
            )
            
            # Display response
            self.console.print("\n" + "="*80)
            self.console.print(Panel(
                Markdown(response.answer),
                title=f"🤖 AI Response ({self.settings.ollama_model})",
                border_style="green"
            ))
            
            # Display analysis
            analysis_table = Table(title="Response Analysis")
            analysis_table.add_column("Metric", style="cyan")
            analysis_table.add_column("Value", style="green")
            
            analysis_table.add_row("Confidence", f"{response.confidence_score:.2f}")
            analysis_table.add_row("Source Coverage", f"{response.source_coverage:.2f}")
            analysis_table.add_row("Sources Used", str(len(response.sources_used)))
            analysis_table.add_row("Processing Time", f"{response.processing_time:.2f}s")
            analysis_table.add_row("Model", response.model_used)
            
            self.console.print(analysis_table)
            
            # Show reasoning if requested
            if Confirm.ask("Show detailed reasoning?", default=False):
                reasoning_content = "\n".join([f"{i+1}. {step}" for i, step in enumerate(response.reasoning_steps)])
                self.console.print(Panel(
                    reasoning_content,
                    title="🧠 Reasoning Steps",
                    border_style="blue"
                ))
            
            # Show sources if requested
            if Confirm.ask("Show source details?", default=False):
                for i, source_detail in enumerate(response.source_details, 1):
                    source_content = f"""ID: {source_detail.get('id', 'N/A')}
Type: {source_detail.get('type', 'N/A')}
Score: {source_detail.get('score', 0):.4f}"""
                    
                    if 'title' in source_detail:
                        source_content += f"\nTitle: {source_detail['title']}"
                    if 'author' in source_detail:
                        source_content += f"\nAuthor: {source_detail['author']}"
                    
                    self.console.print(Panel(
                        source_content,
                        title=f"Source {i}",
                        border_style="cyan"
                    ))
            
            # Show limitations if any
            if response.limitations:
                self.console.print(Panel(
                    response.limitations,
                    title="⚠️ Limitations",
                    border_style="yellow"
                ))
            
        except Exception as e:
            self.console.print(f"[red]❌ Question processing failed: {e}[/red]")
            import traceback
            traceback.print_exc()

    def show_models(self) -> None:
        """Display information about the models in use."""
        model_info = self.embedding_service.get_model_info()
        search_info = self.search_engine.get_search_info()
        
        self.console.print("\n📦 Model Information")
        
        model_table = Table(title="Embedding Models (FastEmbed)")
        model_table.add_column("Type", style="cyan")
        model_table.add_column("Model", style="green")
        model_table.add_column("Dimension", style="yellow")
        
        model_table.add_row("Dense", model_info["dense_model"], str(model_info["dense_dimension"]))
        model_table.add_row("Sparse (BM25)", model_info["sparse_model"], "Sparse")
        model_table.add_row("Late Interaction", model_info["late_interaction_model"], str(model_info["late_interaction_dimension"]))
        
        self.console.print(model_table)
        
        llm_table = Table(title="Language Model (Ollama)")
        llm_table.add_column("Setting", style="cyan")
        llm_table.add_column("Value", style="green")
        
        llm_table.add_row("Model", self.settings.ollama_model)
        llm_table.add_row("Host", self.settings.ollama_host)
        llm_table.add_row("Temperature", str(self.settings.response_temperature))
        llm_table.add_row("Max Tokens", str(self.settings.max_response_tokens))
        
        self.console.print(llm_table)
        
        # Show search pipeline
        self.console.print("\n🔍 Search Pipeline:")
        for stage in search_info["stages"]:
            self.console.print(f"   → {stage}")

    def configure_search(self) -> None:
        """Configure search settings."""
        self.console.print("\n⚙️ Search Configuration")

        config_table = Table(title="Current Settings")
        config_table.add_column("Setting", style="cyan")
        config_table.add_column("Value", style="green")

        config_table.add_row("Search Limit", str(self.search_limit))
        config_table.add_row("Prefetch Limit", str(self.prefetch_limit))
        config_table.add_row("Active Filters", str(len(self.current_filters)))

        self.console.print(config_table)

        # Configuration options
        while True:
            choice = Prompt.ask(
                "\nWhat would you like to configure?",
                choices=["limit", "prefetch", "filters", "reset", "done"],
                default="done"
            )

            if choice == "limit":
                new_limit = Prompt.ask("Enter search limit", default=str(self.search_limit))
                try:
                    self.search_limit = int(new_limit)
                    self.console.print(f"✅ Search limit set to {self.search_limit}")
                except ValueError:
                    self.console.print("[red]❌ Invalid number[/red]")

            elif choice == "prefetch":
                new_prefetch = Prompt.ask("Enter prefetch limit", default=str(self.prefetch_limit))
                try:
                    self.prefetch_limit = int(new_prefetch)
                    self.console.print(f"✅ Prefetch limit set to {self.prefetch_limit}")
                except ValueError:
                    self.console.print("[red]❌ Invalid number[/red]")

            elif choice == "filters":
                self.configure_filters()

            elif choice == "reset":
                self.search_limit = 10
                self.prefetch_limit = self.settings.prefetch_limit
                self.current_filters = {}
                self.console.print("✅ Settings reset to defaults")

            else:  # done
                break

    def configure_filters(self) -> None:
        """Configure search filters."""
        self.console.print("\n🔧 Filter Configuration")
        
        if self.current_filters:
            self.console.print("Current filters:")
            for key, value in self.current_filters.items():
                self.console.print(f"  • {key}: {value}")
        
        while True:
            action = Prompt.ask(
                "Action",
                choices=["add", "remove", "clear", "done"],
                default="done"
            )
            
            if action == "add":
                key = Prompt.ask("Filter key (e.g., category, author)")
                value = Prompt.ask("Filter value")
                self.current_filters[key] = value
                self.console.print(f"✅ Added filter: {key} = {value}")
            
            elif action == "remove":
                if not self.current_filters:
                    self.console.print("[yellow]No filters to remove[/yellow]")
                    continue
                key = Prompt.ask("Filter key to remove", choices=list(self.current_filters.keys()))
                del self.current_filters[key]
                self.console.print(f"✅ Removed filter: {key}")
            
            elif action == "clear":
                self.current_filters = {}
                self.console.print("✅ All filters cleared")
            
            else:  # done
                break

    def show_stats(self) -> None:
        """Show database statistics."""
        try:
            collection_info = self.qdrant_manager.get_collection_info()
            
            if not collection_info:
                self.console.print("[yellow]No collection found[/yellow]")
                return
            
            stats_table = Table(title="Database Statistics")
            stats_table.add_column("Metric", style="cyan")
            stats_table.add_column("Value", style="green")
            
            stats_table.add_row("Collection Name", self.settings.qdrant_collection_name)
            stats_table.add_row("Total Points", str(collection_info.points_count if hasattr(collection_info, 'points_count') else 'N/A'))
            stats_table.add_row("Vectors Config", "Hybrid (Dense + Sparse + ColBERT)")
            
            self.console.print(stats_table)
            
            # Show cache stats
            cache_stats = self.embedding_service.get_cache_stats()
            if cache_stats.get("cache_enabled", True):
                cache_table = Table(title="Embedding Cache")
                cache_table.add_column("Metric", style="cyan")
                cache_table.add_column("Value", style="green")
                
                cache_table.add_row("Cache Size", str(cache_stats.get("size", 0)))
                cache_table.add_row("Max Size", str(cache_stats.get("max_size", 10000)))
                cache_table.add_row("TTL (hours)", str(cache_stats.get("ttl_hours", 24)))
                
                self.console.print(cache_table)
            
        except Exception as e:
            self.console.print(f"[red]❌ Failed to get stats: {e}[/red]")

    def show_help(self) -> None:
        """Show detailed help."""
        help_text = """
[bold]QdrantRAG Interactive Search - Help[/bold]

[cyan]Search Commands:[/cyan]
  search <query>    Perform hybrid search with ColBERT reranking
                    Example: search vector database optimization
  
  ask <question>    Ask a question and get AI-generated answer
                    Example: ask What is hybrid search?

[cyan]Configuration:[/cyan]
  config            Open configuration menu
  models            Show information about embedding and LLM models
  stats             Show database statistics

[cyan]General:[/cyan]
  help              Show this help message
  quit              Exit the application

[cyan]Search Architecture:[/cyan]
  1. Dense Embedding (all-MiniLM-L6-v2) - Captures semantic meaning
  2. Sparse Embedding (BM25) - Keyword matching
  3. ColBERT Reranking - Late interaction for precise scoring

[cyan]Tips:[/cyan]
  • Use natural language queries for best semantic matching
  • Add filters to narrow down results (config → filters)
  • Adjust prefetch limit for speed vs accuracy tradeoff
"""
        self.console.print(Panel(help_text, title="Help", border_style="blue"))

    async def run(self) -> None:
        """Run the interactive search interface."""
        self.display_welcome()
        
        if not await self.check_system_status():
            return
        
        while True:
            try:
                # Get user input
                user_input = Prompt.ask("\n[bold cyan]>[/bold cyan]").strip()
                
                if not user_input:
                    continue
                
                # Parse command
                parts = user_input.split(maxsplit=1)
                command = parts[0].lower()
                args = parts[1] if len(parts) > 1 else ""
                
                if command in ["quit", "exit", "q"]:
                    self.console.print("[blue]👋 Goodbye![/blue]")
                    break
                
                elif command == "search":
                    if not args:
                        self.console.print("[yellow]Please provide a search query[/yellow]")
                        continue
                    await self.search_documents(args)
                
                elif command == "ask":
                    if not args:
                        self.console.print("[yellow]Please provide a question[/yellow]")
                        continue
                    await self.ask_question(args)
                
                elif command == "config":
                    self.configure_search()
                
                elif command == "models":
                    self.show_models()
                
                elif command == "stats":
                    self.show_stats()
                
                elif command == "help":
                    self.show_help()
                
                else:
                    # Treat as search query
                    await self.search_documents(user_input)
                    
            except KeyboardInterrupt:
                self.console.print("\n[blue]👋 Goodbye![/blue]")
                break
            except Exception as e:
                self.console.print(f"[red]❌ Error: {e}[/red]")


async def main():
    """Main entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    interface = InteractiveSearchInterface()
    await interface.run()


if __name__ == "__main__":
    asyncio.run(main())

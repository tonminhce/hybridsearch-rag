#!/usr/bin/env python3
"""
Database setup script for QdrantRAG with Hybrid Search.

This script initializes the Qdrant database, creates collections with
multi-vector configuration for dense, sparse, and late interaction embeddings.
"""

import sys
import os
import logging
import argparse
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.config.settings import Settings
from core.database.qdrant_client import QdrantManager
from core.services.embedding_service import EmbeddingService
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich.table import Table


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('setup_database.log')
        ]
    )


def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Setup QdrantRAG database with Hybrid Search")
    parser.add_argument(
        "--reset", 
        action="store_true", 
        help="Reset existing collection (WARNING: This will delete all data)"
    )
    parser.add_argument(
        "--log-level", 
        default="INFO", 
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Set logging level"
    )
    parser.add_argument(
        "--check-only", 
        action="store_true",
        help="Only check database status without making changes"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    # Initialize console for rich output
    console = Console()
    
    console.print(Panel.fit(
        "[bold blue]QdrantRAG Database Setup[/bold blue]\n"
        "[cyan]Hybrid Search with ColBERT Reranking[/cyan]\n"
        "Initializing multi-vector database configuration...",
        border_style="blue"
    ))
    
    try:
        # Load settings
        console.print("📋 Loading configuration...")
        settings = Settings()
        
        # Display configuration
        config_table = Table(title="Database Configuration")
        config_table.add_column("Setting", style="cyan")
        config_table.add_column("Value", style="green")
        
        config_table.add_row("Qdrant Host", settings.qdrant_host)
        config_table.add_row("Qdrant Port", str(settings.qdrant_port))
        config_table.add_row("Collection Name", settings.qdrant_collection_name)
        config_table.add_row("Dense Model", settings.dense_embedding_model)
        config_table.add_row("Sparse Model", settings.sparse_embedding_model)
        config_table.add_row("ColBERT Model", settings.late_interaction_model)
        config_table.add_row("Environment", settings.environment)
        
        console.print(config_table)
        
        # Initialize embedding service to get model dimensions
        console.print("\n🧠 Loading FastEmbed models (this may take a moment on first run)...")
        embedding_service = EmbeddingService(settings)
        
        model_info = embedding_service.get_model_info()
        
        dim_table = Table(title="Embedding Dimensions")
        dim_table.add_column("Model Type", style="cyan")
        dim_table.add_column("Dimension", style="green")
        
        dim_table.add_row("Dense", str(model_info["dense_dimension"]))
        dim_table.add_row("Sparse (BM25)", "Variable (sparse)")
        dim_table.add_row("Late Interaction (ColBERT)", str(model_info["late_interaction_dimension"]))
        
        console.print(dim_table)
        
        # Initialize Qdrant manager with embedding service
        console.print("\n🔌 Connecting to Qdrant...")
        qdrant_manager = QdrantManager(settings)
        qdrant_manager.set_embedding_service(embedding_service)
        
        # Health check
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Checking Qdrant connection...", total=None)
            
            if not qdrant_manager.health_check():
                console.print("[red]❌ Failed to connect to Qdrant![/red]")
                console.print("Please ensure Qdrant is running and accessible.")
                console.print("You can start it with: docker-compose up -d qdrant")
                return 1
            
            progress.update(task, description="✅ Qdrant connection successful")
        
        # Check if collection exists
        collection_info = qdrant_manager.get_collection_info()
        collection_exists = collection_info is not None
        
        if args.check_only:
            status_table = Table(title="Database Status")
            status_table.add_column("Component", style="cyan")
            status_table.add_column("Status", style="green")
            
            status_table.add_row("Qdrant Connection", "✅ Connected")
            if collection_exists:
                points_count = collection_info.points_count if hasattr(collection_info, 'points_count') else 0
                status_table.add_row("Collection", f"✅ Exists ({points_count} points)")
            else:
                status_table.add_row("Collection", "❌ Not found")
            
            console.print(status_table)
            return 0
        
        # Handle collection reset
        if args.reset and collection_exists:
            console.print("\n[yellow]⚠️  Reset requested - this will delete all existing data![/yellow]")
            confirm = console.input("Are you sure? Type 'yes' to confirm: ")
            
            if confirm.lower() == 'yes':
                console.print("🗑️  Deleting existing collection...")
                if qdrant_manager.delete_collection():
                    console.print("[green]✅ Collection deleted successfully[/green]")
                    collection_exists = False
                else:
                    console.print("[red]❌ Failed to delete collection[/red]")
                    return 1
            else:
                console.print("Reset cancelled.")
                return 0
        
        # Create collection if it doesn't exist
        if not collection_exists:
            console.print("\n🏗️  Creating new collection with hybrid search configuration...")
            
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console
            ) as progress:
                task = progress.add_task("Creating multi-vector collection...", total=None)
                
                qdrant_manager.initialize_collection()
                
                progress.update(task, description="✅ Collection created successfully")
            
            # Create payload indexes for common metadata fields
            console.print("📊 Creating payload indexes...")
            
            indexes_to_create = [
                ("metadata.category", "keyword"),
                ("metadata.author", "keyword"),
                ("metadata.source", "keyword"),
                ("metadata.language", "keyword"),
                ("metadata.document_type", "keyword"),
                ("document_type", "keyword"),
                ("parent_document_id", "keyword")
            ]
            
            for field_name, field_type in indexes_to_create:
                try:
                    qdrant_manager.create_payload_index(field_name, field_type)
                    console.print(f"  ✅ Created index for {field_name}")
                except Exception as e:
                    console.print(f"  ⚠️  Failed to create index for {field_name}: {e}")
        
        else:
            points_count = collection_info.points_count if hasattr(collection_info, 'points_count') else 0
            console.print(f"\n✅ Collection already exists with {points_count} points")
        
        # Final status check
        final_info = qdrant_manager.get_collection_info()
        
        summary_table = Table(title="Setup Summary")
        summary_table.add_column("Metric", style="cyan")
        summary_table.add_column("Value", style="green")
        
        summary_table.add_row("Collection Name", settings.qdrant_collection_name)
        
        if final_info:
            points_count = final_info.points_count if hasattr(final_info, 'points_count') else 0
            summary_table.add_row("Point Count", str(points_count))
        
        summary_table.add_row("Vector Types", "Dense + Sparse (BM25) + ColBERT")
        summary_table.add_row("Search Type", "Hybrid with Reranking")
        summary_table.add_row("Status", "✅ Ready for use")
        
        console.print(summary_table)
        
        console.print(Panel.fit(
            "[bold green]🎉 Database setup completed successfully![/bold green]\n"
            "You can now start ingesting documents with:\n"
            "[cyan]python scripts/ingest_documents.py --create-sample[/cyan]\n\n"
            "Or ingest your own documents:\n"
            "[cyan]python scripts/ingest_documents.py --data-path data/documents/[/cyan]",
            border_style="green"
        ))
        
        logger.info("Database setup completed successfully")
        return 0
        
    except Exception as e:
        console.print(f"\n[red]❌ Setup failed: {e}[/red]")
        logger.error(f"Setup failed: {e}", exc_info=True)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

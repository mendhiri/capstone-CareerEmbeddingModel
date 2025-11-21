"""
Build vector database for career embeddings
"""

import logging
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append('src')
sys.path.append('app')

from sentence_transformers import SentenceTransformer
from src.utils.vector_db import create_vector_database
from app.utils.data_utils import get_career_data_path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Build the vector database"""
    
    logger.info("🚀 Building Vector Database for Career Embeddings...")
    
    # Load model
    logger.info("📥 Loading embedding model...")
    
    model_path = "models/career-embedding"
    if Path(model_path).exists():
        model = SentenceTransformer(model_path)
        logger.info(f"✅ Loaded fine-tuned model from {model_path}")
    else:
        base_model = "sentence-transformers/all-MiniLM-L6-v2"
        model = SentenceTransformer(base_model)
        logger.info(f"📋 Using base model: {base_model}")
    
    # Get data path
    data_path = get_career_data_path()
    if not data_path:
        logger.error("❌ No career data found!")
        return
    
    logger.info(f"📊 Data source: {data_path}")
    
    # Create vector database
    logger.info("🔄 Building vector database...")
    vector_db = create_vector_database(
        data_path=data_path,
        model=model,
        force_rebuild=True  # Force rebuild to ensure fresh data
    )
    
    # Show status
    status = vector_db.get_status()
    stats = vector_db.get_statistics()
    
    logger.info("✅ Vector Database Built Successfully!")
    logger.info(f"📊 Total Jobs: {status['total_jobs']}")
    logger.info(f"📐 Embedding Dimension: {status['embedding_dim']}")
    logger.info(f"🤖 Model: {status['model_name']}")
    logger.info(f"🗂️ Categories: {len(stats.get('categories', {}))}")
    
    # Show categories
    categories = stats.get('categories', {})
    if categories:
        logger.info("📈 Job Categories:")
        for category, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  • {category}: {count} jobs")
    
    logger.info("🎉 Ready for semantic search!")

if __name__ == "__main__":
    main()
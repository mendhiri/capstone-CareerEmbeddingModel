"""
Career Embedding Explorer - Modular Dash Application with Vector Database
"""

import dash
import logging
import os
import sys
from sentence_transformers import SentenceTransformer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add app directory to Python path
sys.path.append(os.path.dirname(__file__))

# Add src directory to Python path for vector_db
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Import modular components
from layout.main import create_main_layout
from layout.styles import get_app_index_string
from callbacks.search import register_search_callbacks
from callbacks.visualization import register_visualization_callbacks
from utils.data_utils import load_real_career_data, get_career_data_path, get_job_statistics

# Import vector database
try:
    from src.utils.vector_db import CareerVectorDB, create_vector_database, search_jobs
except ImportError:
    logger.warning("Vector DB module not found, creating simple fallback")
    CareerVectorDB = None
    create_vector_database = None
    search_jobs = None

# Global variables
model = None
vector_db = None
app_stats = {'model_status': 'Unknown', 'total_jobs': 0, 'categories_count': 0}

def load_model():
    """Load the career embedding model"""
    global model
    
    logger.info("Loading career embedding model...")
    
    # Use SimCSE v4 model
    model_path = "models/career-embedding-simcse-v4"
    
    if os.path.exists(model_path):
        try:
            model = SentenceTransformer(model_path)
            logger.info(f"Loaded SimCSE v4 model from {model_path}")
            return "Fine-tuned SimCSE v4 Model"
        except Exception as e:
            logger.warning(f"Failed to load {model_path}: {e}")
    
    # Fallback to base model
    try:
        base_model = "sentence-transformers/all-MiniLM-L6-v2"
        model = SentenceTransformer(base_model)
        logger.info(f"Using base model: {base_model}")
        return "Base SentenceTransformer Model"
    except Exception as e:
        logger.error(f"Error loading any model: {e}")
        return "No Model Available"

def load_and_process_data():
    """Load and process career data using vector database"""
    global vector_db, app_stats
    
    logger.info("Setting up vector database...")
    
    # Try different data paths
    data_paths = [
        "src/data/raw/djinni.parquet",
        "src/data/processed/jobs_data.pkl",
        "src/data/processed/test_split.pkl"
    ]
    
    data_path = None
    for path in data_paths:
        if os.path.exists(path):
            data_path = path
            break
    
    if not data_path:
        logger.error("No career data found")
        return
    
    logger.info(f"Data source: {data_path}")
    
    # Create or load vector database with caching
    try:
        if create_vector_database:
            vector_db = create_vector_database(data_path, model, use_cache=True)
        else:
            # Simple fallback - load data directly
            vector_db = CareerVectorDB(data_path) if CareerVectorDB else None
            if vector_db:
                vector_db.generate_embeddings(model)
        
        if vector_db:
            # Get statistics
            db_stats = vector_db.get_statistics()
            app_stats.update({
                'total_jobs': db_stats['total_jobs'],
                'categories_count': db_stats.get('categories', 0)
            })
            
            logger.info(f"Vector database ready with {app_stats['total_jobs']} jobs")
            logger.info(f"Categories: {app_stats['categories_count']}")
        
    except Exception as e:
        logger.error(f"Error setting up vector database: {e}")
        vector_db = None

def semantic_search(query, top_k=5):
    """Perform semantic search using vector database with GPU optimization"""
    
    if not vector_db or model is None:
        logger.warning("Search not available - missing vector DB or model")
        return []
    
    try:
        import time
        start_time = time.time()
        
        # Use vector database search (optimized with GPU)
        if search_jobs:
            results = search_jobs(vector_db, query, model, top_k)
        else:
            results = vector_db.search(query, model, top_k)
        
        search_time = time.time() - start_time
        logger.info(f"Found {len(results)} results for query: '{query}' in {search_time:.3f}s")
        return results
        
    except Exception as e:
        logger.error(f"Error in semantic search: {e}")
        return []

def get_visualization_data(sample_size=1000):
    """Get sample data for visualization"""
    
    if not vector_db:
        return [], None
    
    try:
        sample_jobs, sample_embeddings = vector_db.get_random_samples(sample_size)
        logger.info(f"📊 Retrieved {len(sample_jobs)} jobs for visualization")
        return sample_jobs, sample_embeddings
        
    except Exception as e:
        logger.error(f"❌ Error getting visualization data: {e}")
        return [], None

def initialize_app():
    """Initialize the Dash application"""
    global model, app_stats
    
    logger.info("🚀 Initializing Career Embedding Explorer...")
    
    # Load model
    model_status = load_model()
    app_stats['model_status'] = model_status
    
    # Load and process data
    load_and_process_data()
    
    # Create Dash app
    app = dash.Dash(
        __name__, 
        title="Career Embedding Explorer",
        suppress_callback_exceptions=True
    )
    
    # Set custom HTML template
    app.index_string = get_app_index_string()
    # Create layout
    
    app.layout = create_main_layout(
        model_status=app_stats['model_status'],
        total_jobs=app_stats['total_jobs'],
        categories_count=app_stats['categories_count']
    )
    
    # Register callbacks
    register_search_callbacks(app, semantic_search)
    
    # Get visualization data
    viz_jobs, viz_embeddings = get_visualization_data(sample_size=1000)
    register_visualization_callbacks(app, model, viz_jobs, viz_embeddings)
    
    return app

def main():
    """Main function to run the application"""
    
    # Initialize app
    app = initialize_app()
    
    # Display startup info
    logger.info("🚀 Starting Career Embedding Explorer...")
    logger.info(f"📊 Model Status: {app_stats['model_status']}")
    logger.info(f"💼 Jobs Loaded: {app_stats['total_jobs']}")
    logger.info(f"📈 Categories: {app_stats['categories_count']}")
    logger.info("🌐 Open your browser at: http://127.0.0.1:8050")
    logger.info("✨ Ready for semantic job search!")
    
    if app_stats['total_jobs'] == 0:
        logger.warning("⚠️ Model or data not ready")
    
    # Run server
    app.run(
        debug=True, 
        host='127.0.0.1', 
        port=8050,
        dev_tools_hot_reload=False
    )

if __name__ == "__main__":
    main()
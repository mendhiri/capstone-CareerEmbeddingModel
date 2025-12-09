#!/usr/bin/env python3
"""
Create pre-computed embeddings cache for faster app startup
"""

import os
import pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_embeddings_cache():
    """Create embeddings cache from existing processed data."""
    
    # Load existing data and embeddings
    data_path = "src/data/raw/djinni.parquet"
    embeddings_path = "src/data/processed/finetuned_job_embeddings.npy"
    
    # Check if files exist
    if not os.path.exists(data_path):
        logger.error(f"Data file not found: {data_path}")
        return False
    
    if not os.path.exists(embeddings_path):
        logger.error(f"Embeddings file not found: {embeddings_path}")
        return False
    
    # Load data and embeddings
    logger.info("Loading career data...")
    data = pd.read_parquet(data_path)
    
    logger.info("Loading precomputed embeddings...")
    embeddings = np.load(embeddings_path)
    
    # Ensure data and embeddings match
    if len(data) != len(embeddings):
        logger.warning(f"Data length ({len(data)}) != embeddings length ({len(embeddings)})")
        # Truncate to smaller size
        min_size = min(len(data), len(embeddings))
        data = data.head(min_size)
        embeddings = embeddings[:min_size]
    
    # Create cache data
    cache_data = {
        'embeddings': embeddings,
        'data': data,
        'metadata': {
            'total_records': len(data),
            'embedding_dim': embeddings.shape[1],
            'categories': len(data['Primary Keyword'].unique()),
            'model_used': 'career-embedding-simcse-v4'
        }
    }
    
    # Save cache
    cache_path = "src/data/processed/embeddings_cache_djinni_career-embedding-simcse-v4.pkl"
    
    logger.info(f"Saving embeddings cache to {cache_path}...")
    with open(cache_path, 'wb') as f:
        pickle.dump(cache_data, f)
    
    logger.info(f"✅ Cache created successfully!")
    logger.info(f"   - Records: {len(data):,}")
    logger.info(f"   - Embeddings shape: {embeddings.shape}")
    logger.info(f"   - Categories: {len(data['Primary Keyword'].unique())}")
    logger.info(f"   - Cache file: {cache_path}")
    
    return True

if __name__ == "__main__":
    create_embeddings_cache()
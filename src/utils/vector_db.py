"""
Career Vector Database Implementation
Simple vector database for job embeddings and semantic search
"""

import os
import pickle
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import logging

logger = logging.getLogger(__name__)

class CareerVectorDB:
    """Simple vector database for career embeddings."""
    
    def __init__(self, data_path: str = None, embeddings_path: str = None):
        self.data = None
        self.embeddings = None
        self.metadata = {}
        
        if data_path and os.path.exists(data_path):
            self.load_data(data_path)
        
        if embeddings_path and os.path.exists(embeddings_path):
            self.load_embeddings(embeddings_path)
    
    def load_data(self, data_path: str):
        """Load career data from pickle file."""
        try:
            if data_path.endswith('.pkl'):
                self.data = pd.read_pickle(data_path)
            elif data_path.endswith('.parquet'):
                self.data = pd.read_parquet(data_path)
            else:
                self.data = pd.read_csv(data_path)
            
            logger.info(f"Loaded {len(self.data)} career records")
            return True
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return False
    
    def load_embeddings(self, embeddings_path: str):
        """Load precomputed embeddings."""
        try:
            if embeddings_path.endswith('.npy'):
                self.embeddings = np.load(embeddings_path)
            else:
                with open(embeddings_path, 'rb') as f:
                    self.embeddings = pickle.load(f)
            
            logger.info(f"Loaded embeddings shape: {self.embeddings.shape}")
            return True
        except Exception as e:
            logger.error(f"Error loading embeddings: {e}")
            return False
    
    def generate_embeddings(self, model: SentenceTransformer, text_column: str = 'combined_text', batch_size: int = 64):
        """Generate embeddings for the career data with optimized batching."""
        if self.data is None:
            logger.error("No data loaded")
            return False
        
        try:
            # Create combined text for embedding
            if 'combined_text' not in self.data.columns:
                self.data['combined_text'] = (
                    self.data['Position'].astype(str) + ": " + 
                    self.data['Long Description'].astype(str)
                )
            
            texts = self.data['combined_text'].tolist()
            
            # Optimized encoding with larger batch size and GPU
            self.embeddings = model.encode(
                texts, 
                batch_size=batch_size,  # Larger batch for GPU efficiency
                show_progress_bar=True, 
                convert_to_numpy=True,
                device='cuda' if model.device.type == 'cuda' else None
            )
            
            logger.info(f"Generated embeddings shape: {self.embeddings.shape}")
            return True
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            return False
    
    def search(self, query_text: str, model: SentenceTransformer, top_k: int = 10) -> List[Tuple]:
        """Search for similar jobs using semantic similarity with GPU optimization."""
        if self.embeddings is None or self.data is None:
            logger.error("No embeddings or data loaded")
            return []
        
        try:
            # Generate query embedding with GPU
            query_embedding = model.encode(
                [query_text], 
                convert_to_tensor=True,  # Keep on GPU
                show_progress_bar=False
            )
            
            # Convert embeddings to tensor for GPU computation
            import torch
            if torch.cuda.is_available():
                embeddings_tensor = torch.tensor(self.embeddings, device=query_embedding.device)
                
                # GPU-accelerated cosine similarity
                similarities = torch.nn.functional.cosine_similarity(
                    query_embedding, embeddings_tensor, dim=1
                ).cpu().numpy()
            else:
                # Fallback to CPU
                query_embedding = query_embedding.cpu().numpy()
                similarities = cosine_similarity(query_embedding, self.embeddings)[0]
            
            # Get top-k results
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            results = []
            for idx in top_indices:
                job_data = self.data.iloc[idx]
                results.append({
                    'index': int(idx),
                    'similarity': float(similarities[idx]),
                    'position': str(job_data.get('Position', 'Unknown Position')),
                    'company': str(job_data.get('Company Name', 'Unknown Company')),
                    'description': str(job_data.get('Long Description', ''))[:200] + "...",
                    'category': str(job_data.get('Primary Keyword', 'Unknown')),
                    'experience': str(job_data.get('Exp Years', 'Not specified'))
                })
            
            return results
        except Exception as e:
            logger.error(f"Error in search: {e}")
            return []
    
    def get_statistics(self):
        """Get database statistics."""
        if self.data is None:
            return {"status": "No data loaded", "total_jobs": 0, "categories": 0}
        
        stats = {
            "status": "Loaded",
            "total_jobs": len(self.data),
            "categories": len(self.data['Primary Keyword'].unique()) if 'Primary Keyword' in self.data.columns else 0,
            "embeddings_status": "Generated" if self.embeddings is not None else "Not generated"
        }
        return stats
    
    def save_embeddings(self, cache_path: str):
        """Save embeddings and data to cache file."""
        try:
            cache_data = {
                'embeddings': self.embeddings,
                'data': self.data,
                'metadata': self.metadata
            }
            
            import pickle
            with open(cache_path, 'wb') as f:
                pickle.dump(cache_data, f)
            
            logger.info(f"Saved embeddings cache to {cache_path}")
            return True
        except Exception as e:
            logger.error(f"Error saving embeddings cache: {e}")
            return False
    
    def load_embeddings_cache(self, cache_path: str):
        """Load embeddings and data from cache file."""
        try:
            import pickle
            with open(cache_path, 'rb') as f:
                cache_data = pickle.load(f)
            
            self.embeddings = cache_data['embeddings']
            self.data = cache_data['data']
            self.metadata = cache_data.get('metadata', {})
            
            logger.info(f"Loaded embeddings cache from {cache_path}")
            logger.info(f"Loaded {len(self.data)} records with embeddings shape: {self.embeddings.shape}")
            return True
        except Exception as e:
            logger.error(f"Error loading embeddings cache: {e}")
            return False

    def get_random_samples(self, sample_size: int = 1000):
        """Get random samples for visualization."""
        if self.data is None or self.embeddings is None:
            return [], None
        
        # Get random indices
        total_size = min(sample_size, len(self.data))
        random_indices = np.random.choice(len(self.data), total_size, replace=False)
        
        # Get sample data and embeddings
        sample_data = self.data.iloc[random_indices]
        sample_embeddings = self.embeddings[random_indices]
        
        # Format sample data
        sample_jobs = []
        for _, row in sample_data.iterrows():
            sample_jobs.append({
                'position': row.get('Position', 'Unknown'),
                'category': row.get('Primary Keyword', 'Unknown'),
                'description': str(row.get('Long Description', ''))[:100] + '...',
                'company': row.get('Company Name', 'Unknown')
            })
        
        return sample_jobs, sample_embeddings

def create_vector_database(data_path: str, model: SentenceTransformer, use_cache: bool = True) -> CareerVectorDB:
    """Create and initialize a vector database with caching support."""
    vector_db = CareerVectorDB()
    
    # Create cache filename based on data path and model name
    import hashlib
    import os
    
    data_name = os.path.basename(data_path).split('.')[0]
    model_name = getattr(model, 'model_name', 'unknown_model')
    if hasattr(model, '_modules') and 'model' in model._modules:
        model_name = model._modules['model'].name_or_path.split('/')[-1]
    
    cache_filename = f"embeddings_cache_{data_name}_{model_name}.pkl"
    cache_path = os.path.join("src/data/processed", cache_filename)
    
    # Try to load from cache first
    if use_cache and os.path.exists(cache_path):
        logger.info(f"Loading embeddings from cache: {cache_path}")
        if vector_db.load_embeddings_cache(cache_path):
            return vector_db
        else:
            logger.warning("Cache loading failed, generating new embeddings...")
    
    # Load data and generate embeddings
    if vector_db.load_data(data_path):
        logger.info("Generating embeddings (this may take a few minutes)...")
        if vector_db.generate_embeddings(model):
            # Save to cache for next time
            if use_cache:
                vector_db.save_embeddings(cache_path)
    
    return vector_db

def search_jobs(vector_db: CareerVectorDB, query: str, model: SentenceTransformer, top_k: int = 10) -> List[dict]:
    """Search for jobs in the vector database."""
    if vector_db is None:
        return []
    
    return vector_db.search(query, model, top_k)
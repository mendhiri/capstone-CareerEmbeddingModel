"""
Vector Database Utilities for Career Embedding Storage
Handles persistent storage and retrieval of job embeddings.
"""

import numpy as np
import pandas as pd
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class CareerVectorDB:
    """Persistent vector database for career embeddings"""
    
    def __init__(self, data_dir: str = "src/data/processed"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # File paths
        self.jobs_file = self.data_dir / "jobs_data.pkl"
        self.embeddings_file = self.data_dir / "job_embeddings.npy"
        self.metadata_file = self.data_dir / "vector_metadata.pkl"
        
        # Data containers
        self.jobs_data: List[Dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self.metadata: Dict = {}
        
    def exists(self) -> bool:
        """Check if vector database exists on disk"""
        return (
            self.jobs_file.exists() and 
            self.embeddings_file.exists() and 
            self.metadata_file.exists()
        )
    
    def get_status(self) -> Dict:
        """Get current status of vector database"""
        if not self.exists():
            return {
                "exists": False,
                "total_jobs": 0,
                "embedding_dim": 0,
                "model_name": "None",
                "created_at": "Never"
            }
        
        # Load metadata
        metadata = self._load_metadata()
        
        return {
            "exists": True,
            "total_jobs": metadata.get("total_jobs", 0),
            "embedding_dim": metadata.get("embedding_dim", 0),
            "model_name": metadata.get("model_name", "Unknown"),
            "created_at": metadata.get("created_at", "Unknown")
        }
    
    def build_database(self, df: pd.DataFrame, model: SentenceTransformer, force_rebuild: bool = False):
        """Build vector database from career dataframe"""
        
        if self.exists() and not force_rebuild:
            logger.info("✅ Vector database already exists. Use force_rebuild=True to rebuild.")
            return
        
        logger.info(f"🚀 Building vector database from {len(df)} jobs...")
        
        # Process jobs data
        jobs_data = []
        job_texts = []
        
        for idx, row in df.iterrows():
            # Create job entry
            job = {
                "id": idx,
                "title": str(row.get("Position", "")).strip(),
                "company": str(row.get("Company Name", "")).strip(),
                "description": str(row.get("Long Description", "")).strip(),
                "keywords": self._extract_keywords(row),
                "category": self._categorize_job(str(row.get("Position", "")))
            }
            
            # Skip empty jobs
            if not job["title"] or not job["description"]:
                continue
                
            jobs_data.append(job)
            
            # Create text for embedding
            text = f"{job['title']} - {job['description']}"
            job_texts.append(text)
        
        logger.info(f"📝 Processed {len(jobs_data)} valid jobs")
        
        # Generate embeddings
        logger.info("🔄 Generating embeddings...")
        embeddings = model.encode(
            job_texts, 
            show_progress_bar=True,
            batch_size=32  # Process in batches to manage memory
        )
        
        # Save to disk
        self._save_data(jobs_data, embeddings, model.get_sentence_embedding_dimension(), type(model).__name__)
        
        logger.info(f"✅ Vector database built with {len(jobs_data)} jobs and saved to {self.data_dir}")
        
    def load_database(self):
        """Load vector database from disk"""
        
        if not self.exists():
            raise FileNotFoundError("Vector database not found. Run build_database() first.")
        
        logger.info("📂 Loading vector database from disk...")
        
        # Load jobs data
        with open(self.jobs_file, 'rb') as f:
            self.jobs_data = pickle.load(f)
        
        # Load embeddings
        self.embeddings = np.load(self.embeddings_file)
        
        # Load metadata
        self.metadata = self._load_metadata()
        
        logger.info(f"✅ Loaded {len(self.jobs_data)} jobs with {self.embeddings.shape[1]}D embeddings")
        
    def semantic_search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Dict]:
        """Perform semantic search using pre-computed embeddings"""
        
        if self.embeddings is None:
            raise ValueError("Embeddings not loaded. Call load_database() first.")
        
        # Compute similarities
        similarities = cosine_similarity(query_embedding.reshape(1, -1), self.embeddings)[0]
        
        # Get top results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for rank, idx in enumerate(top_indices, 1):
            job = self.jobs_data[idx]
            
            result = {
                'rank': rank,
                'similarity': float(similarities[idx]),
                'id': job['id'],
                'title': job['title'],
                'company': job['company'],
                'description': job['description'],
                'keywords': job['keywords'],
                'category': job['category']
            }
            results.append(result)
        
        return results
    
    def get_random_samples(self, n: int = 1000) -> Tuple[List[Dict], np.ndarray]:
        """Get random sample of jobs and their embeddings for visualization"""
        
        if self.embeddings is None:
            raise ValueError("Embeddings not loaded. Call load_database() first.")
        
        total_jobs = len(self.jobs_data)
        n = min(n, total_jobs)  # Don't exceed available jobs
        
        # Random indices
        indices = np.random.choice(total_jobs, n, replace=False)
        
        # Sample jobs and embeddings
        sample_jobs = [self.jobs_data[i] for i in indices]
        sample_embeddings = self.embeddings[indices]
        
        return sample_jobs, sample_embeddings
    
    def get_statistics(self) -> Dict:
        """Get database statistics"""
        
        if not self.jobs_data:
            return {"total_jobs": 0, "categories": {}}
        
        # Count categories
        categories = {}
        for job in self.jobs_data:
            category = job.get('category', 'Other')
            categories[category] = categories.get(category, 0) + 1
        
        return {
            "total_jobs": len(self.jobs_data),
            "categories": categories
        }
    
    def _extract_keywords(self, row) -> List[str]:
        """Extract keywords from job posting"""
        keywords = []
        
        # From title
        title = str(row.get("Position", "")).lower()
        title_words = [w.strip() for w in title.split() if len(w.strip()) > 2]
        keywords.extend(title_words[:3])  # First 3 words from title
        
        # Common tech keywords
        description = str(row.get("Long Description", "")).lower()
        tech_keywords = [
            "python", "javascript", "react", "node", "django", "flask", 
            "sql", "mongodb", "aws", "docker", "kubernetes", "git",
            "machine learning", "ai", "data science", "backend", "frontend"
        ]
        
        for keyword in tech_keywords:
            if keyword in description:
                keywords.append(keyword)
        
        return list(set(keywords))  # Remove duplicates
    
    def _categorize_job(self, title: str) -> str:
        """Categorize job based on title"""
        title_lower = title.lower()
        
        if any(word in title_lower for word in ["data", "analyst", "science", "scientist"]):
            return "Data Science"
        elif any(word in title_lower for word in ["backend", "server", "api"]):
            return "Backend"
        elif any(word in title_lower for word in ["frontend", "react", "vue", "angular", "ui", "ux"]):
            return "Frontend"
        elif any(word in title_lower for word in ["full", "fullstack", "full-stack"]):
            return "Full Stack"
        elif any(word in title_lower for word in ["devops", "infrastructure", "cloud", "deploy"]):
            return "DevOps"
        elif any(word in title_lower for word in ["mobile", "android", "ios", "flutter", "react native"]):
            return "Mobile"
        elif any(word in title_lower for word in ["ml", "machine learning", "ai", "artificial intelligence"]):
            return "ML/AI"
        elif any(word in title_lower for word in ["manager", "lead", "senior", "principal"]):
            return "Leadership"
        else:
            return "Other"
    
    def _save_data(self, jobs_data: List[Dict], embeddings: np.ndarray, embedding_dim: int, model_name: str):
        """Save all data to disk"""
        
        # Save jobs data
        with open(self.jobs_file, 'wb') as f:
            pickle.dump(jobs_data, f)
        
        # Save embeddings
        np.save(self.embeddings_file, embeddings)
        
        # Save metadata
        metadata = {
            "total_jobs": len(jobs_data),
            "embedding_dim": embedding_dim,
            "model_name": model_name,
            "created_at": pd.Timestamp.now().isoformat()
        }
        
        with open(self.metadata_file, 'wb') as f:
            pickle.dump(metadata, f)
    
    def _load_metadata(self) -> Dict:
        """Load metadata from disk"""
        try:
            with open(self.metadata_file, 'rb') as f:
                return pickle.load(f)
        except:
            return {}


def create_vector_database(data_path: str, model: SentenceTransformer, force_rebuild: bool = False) -> CareerVectorDB:
    """Create or load vector database"""
    
    # Initialize vector DB
    vector_db = CareerVectorDB()
    
    # Check if exists
    status = vector_db.get_status()
    
    if status["exists"] and not force_rebuild:
        logger.info(f"📂 Loading existing vector database with {status['total_jobs']} jobs")
        vector_db.load_database()
        return vector_db
    
    # Load raw data
    logger.info(f"📊 Loading career data from {data_path}")
    
    if data_path.endswith('.parquet'):
        df = pd.read_parquet(data_path)
    elif data_path.endswith('.csv'):
        df = pd.read_csv(data_path)
    else:
        raise ValueError("Unsupported file format. Use .parquet or .csv")
    
    # Build database
    vector_db.build_database(df, model, force_rebuild)
    vector_db.load_database()
    
    return vector_db


def search_jobs(vector_db: CareerVectorDB, query: str, model: SentenceTransformer, top_k: int = 10) -> List[Dict]:
    """Search jobs using vector database"""
    
    # Encode query
    query_embedding = model.encode([query])
    
    # Search
    results = vector_db.semantic_search(query_embedding, top_k)
    
    return results
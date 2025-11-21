"""
Career data utilities for Dash app with Vector Database support
"""

import pandas as pd
import numpy as np
import logging
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
import sys
import os

# Add src to path to import vector_db
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

logger = logging.getLogger(__name__)

def load_real_career_data():
    """Load real career data from Djinni dataset"""
    
    # Try multiple possible locations
    possible_paths = [
        "src/data/raw/djinni.parquet",
        "../src/data/raw/djinni.parquet",
        "../../src/data/raw/djinni.parquet"
    ]
    
    for path_str in possible_paths:
        path = Path(path_str)
        if path.exists():
            logger.info(f"📊 Loading career data from: {path}")
            try:
                df = pd.read_parquet(path)
                logger.info(f"✅ Loaded {len(df)} job postings")
                
                # Basic data cleaning
                original_len = len(df)
                
                if 'Position' in df.columns:
                    df = df.dropna(subset=['Position'])
                    df = df[df['Position'].str.len() > 3]
                    
                if 'Long Description' in df.columns:
                    df = df.dropna(subset=['Long Description'])
                    df = df[df['Long Description'].str.len() > 50]
                    
                logger.info(f"📊 After cleaning: {len(df)}/{original_len} valid jobs")
                return df
                
            except Exception as e:
                logger.error(f"❌ Error loading {path}: {e}")
                continue
    
    logger.error("❌ No career data found!")
    return pd.DataFrame()

def get_career_data_path() -> Optional[str]:
    """Get the path to career data file"""
    
    possible_paths = [
        "src/data/raw/djinni.parquet",
        "../src/data/raw/djinni.parquet", 
        "../../src/data/raw/djinni.parquet"
    ]
    
    for path_str in possible_paths:
        if Path(path_str).exists():
            return path_str
    
    return None

def normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names for consistent access"""
    
    # Column mapping for different data sources
    column_mapping = {
        'Position': 'position',
        'position': 'position',
        'Company Name': 'company', 
        'company': 'company',
        'Long Description': 'description',
        'description': 'description'
    }
    
    # Rename columns
    df_normalized = df.copy()
    for old_col, new_col in column_mapping.items():
        if old_col in df_normalized.columns:
            df_normalized = df_normalized.rename(columns={old_col: new_col})
    
    return df_normalized

def get_job_statistics(jobs_data: List[Dict]) -> Dict[str, Any]:
    """Get statistics from jobs data (works with vector DB format)"""
    
    if not jobs_data:
        return {
            'total_jobs': 0,
            'categories': {},
            'top_companies': {},
            'avg_description_length': 0
        }
    
    # Count categories
    categories = {}
    companies = {}
    description_lengths = []
    
    for job in jobs_data:
        # Categories
        category = job.get('category', 'Other')
        categories[category] = categories.get(category, 0) + 1
        
        # Companies
        company = job.get('company', 'Unknown')
        companies[company] = companies.get(company, 0) + 1
        
        # Description length
        desc_len = len(job.get('description', ''))
        description_lengths.append(desc_len)
    
    # Top companies (limit to top 10)
    top_companies = dict(sorted(companies.items(), key=lambda x: x[1], reverse=True)[:10])
    
    return {
        'total_jobs': len(jobs_data),
        'categories': categories,
        'top_companies': top_companies,
        'avg_description_length': np.mean(description_lengths) if description_lengths else 0
    }

def create_example_queries() -> List[Dict[str, str]]:
    """Create example search queries for the UI"""
    
    return [
        {
            "label": "Python Developer",
            "query": "Python developer backend API Django Flask",
            "description": "Backend Python development roles"
        },
        {
            "label": "Frontend React",
            "query": "React frontend JavaScript TypeScript UI/UX", 
            "description": "Frontend React development positions"
        },
        {
            "label": "Data Science",
            "query": "data scientist machine learning analytics pandas",
            "description": "Data science and analytics roles"
        },
        {
            "label": "DevOps Engineer", 
            "query": "DevOps Docker Kubernetes AWS cloud infrastructure",
            "description": "DevOps and infrastructure positions"
        },
        {
            "label": "Full Stack",
            "query": "full stack developer React Node.js MongoDB",
            "description": "Full stack development roles"
        },
        {
            "label": "ML Engineer",
            "query": "machine learning engineer AI TensorFlow PyTorch",
            "description": "Machine learning engineering positions"
        },
        {
            "label": "Mobile Developer",
            "query": "mobile app developer React Native Flutter iOS Android",
            "description": "Mobile application development"
        },
        {
            "label": "Senior Lead",
            "query": "senior lead developer technical manager team",
            "description": "Senior and leadership positions"
        }
    ]

def format_job_result(job_data: Dict, similarity: float, rank: int) -> Dict[str, Any]:
    """Format job data for display in UI"""
    
    # Determine similarity badge color
    if similarity >= 0.7:
        badge_color = "success"
        badge_text = "Excellent Match"
    elif similarity >= 0.5:
        badge_color = "warning" 
        badge_text = "Good Match"
    else:
        badge_color = "secondary"
        badge_text = "Fair Match"
    
    # Get full description for display
    description = job_data.get('description', '')
    
    return {
        'rank': rank,
        'similarity': similarity,
        'similarity_percent': int(similarity * 100),
        'badge_color': badge_color,
        'badge_text': badge_text,
        'title': job_data.get('title', 'Unknown Position'),
        'company': job_data.get('company', 'Unknown Company'),
        'description': description,
        'category': job_data.get('category', 'Other'),
        'keywords': job_data.get('keywords', []),
        'id': job_data.get('id', 0)
    }

# Legacy function for backward compatibility
def process_real_jobs_for_search(df: pd.DataFrame, sample_size: Optional[int] = None) -> List[Dict]:
    """Legacy function - now just loads basic job data without vector processing"""
    
    logger.warning("⚠️ Using legacy process_real_jobs_for_search - consider using vector database instead")
    
    if df.empty:
        return []
    
    # Normalize columns
    df_norm = normalize_dataframe_columns(df)
    
    # Sample if requested
    if sample_size and len(df_norm) > sample_size:
        df_norm = df_norm.sample(n=sample_size, random_state=42)
    
    jobs = []
    for idx, row in df_norm.iterrows():
        job = {
            'id': idx,
            'title': str(row.get('position', 'Unknown')).strip(),
            'company': str(row.get('company', 'Unknown')).strip(), 
            'description': str(row.get('description', '')).strip(),
            'keywords': [],
            'category': 'Other'
        }
        
        if job['title'] and job['description'] and len(job['description']) > 50:
            jobs.append(job)
    
    return jobs
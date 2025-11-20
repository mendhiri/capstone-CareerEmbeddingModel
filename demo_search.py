"""
Career Embedding Search Demo
Test semantic search with fine-tuned model and real data
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def load_fine_tuned_model():
    """Load fine-tuned model or fallback to base"""
    fine_tuned_path = "models/career-embedding"
    base_model = "sentence-transformers/all-MiniLM-L6-v2"
    
    if os.path.exists(fine_tuned_path):
        try:
            model = SentenceTransformer(fine_tuned_path)
            print(f"✅ Loaded fine-tuned model from {fine_tuned_path}")
            return model, "Fine-tuned Career Model"
        except Exception as e:
            print(f"❌ Error loading fine-tuned model: {e}")
    
    try:
        model = SentenceTransformer(base_model)
        print(f"📋 Using base model: {base_model}")
        return model, "Base SentenceTransformer"
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, "No Model"

def load_career_data():
    """Load real career data"""
    data_path = "src/data/raw/djinni.parquet"
    try:
        df = pd.read_parquet(data_path)
        print(f"📊 Loaded {len(df)} job postings")
        
        # Clean data
        if 'Position' in df.columns and 'Long Description' in df.columns:
            df = df.dropna(subset=['Position', 'Long Description'])
            df = df[df['Position'].str.len() > 3]
            df = df[df['Long Description'].str.len() > 50]
            print(f"📋 After cleaning: {len(df)} valid jobs")
        
        return df
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return pd.DataFrame()

def process_jobs(df, sample_size=50):
    """Process jobs for search"""
    if df.empty:
        return []
    
    # Sample for demo
    sample_df = df.sample(n=min(sample_size, len(df)), random_state=42)
    
    jobs = []
    for idx, row in sample_df.iterrows():
        title = str(row.get('Position', '')).strip()
        description = str(row.get('Long Description', '')).strip() 
        company = str(row.get('Company Name', 'Unknown Company')).strip()
        
        if title and description and len(description) > 50:
            jobs.append({
                'id': idx,
                'title': title,
                'company': company, 
                'description': description[:300] + "..." if len(description) > 300 else description
            })
    
    return jobs

def search_jobs(query, jobs, model, top_k=5):
    """Semantic search for jobs"""
    if not jobs or not model:
        return []
    
    # Create job texts
    job_texts = [f"{job['title']} - {job['description']}" for job in jobs]
    
    # Compute embeddings
    print("⏳ Computing embeddings...")
    job_embeddings = model.encode(job_texts, show_progress_bar=True)
    query_embedding = model.encode([query])
    
    # Find similar jobs
    similarities = cosine_similarity(query_embedding, job_embeddings)[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = []
    for i, idx in enumerate(top_indices):
        job = jobs[idx]
        results.append({
            'rank': i + 1,
            'similarity': similarities[idx],
            'title': job['title'],
            'company': job['company'],
            'description': job['description']
        })
    
    return results

def main():
    print("🎯 Career Embedding Search Demo")
    print("=" * 50)
    
    # Load model
    model, model_status = load_fine_tuned_model()
    if not model:
        print("❌ No model available")
        return
    
    # Load data
    df = load_career_data()
    if df.empty:
        print("❌ No data available")
        return
    
    # Process jobs
    jobs = process_jobs(df, sample_size=100)
    if not jobs:
        print("❌ No jobs processed")
        return
    
    print(f"📊 Model: {model_status}")
    print(f"💼 Jobs: {len(jobs)} processed from {len(df)} total")
    print("=" * 50)
    
    # Interactive search
    while True:
        try:
            query = input("\\n🔍 Enter search query (or 'quit' to exit): ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not query:
                continue
            
            print(f"\\n🎯 Searching for: '{query}'")
            results = search_jobs(query, jobs, model, top_k=5)
            
            if not results:
                print("😔 No results found")
                continue
            
            print(f"\\n📋 Top {len(results)} Results:")
            print("-" * 70)
            
            for result in results:
                print(f"\\n#{result['rank']} | ✨ {result['similarity']:.1%} Match")
                print(f"🏢 {result['title']}")
                print(f"🏢 {result['company']}")
                print(f"📄 {result['description'][:200]}...")
                
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\\n👋 Thanks for using Career Embedding Search!")

if __name__ == "__main__":
    main()
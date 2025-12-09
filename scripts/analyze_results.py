#!/usr/bin/env python
"""
Quick analysis of fine-tuning results.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import pickle

def main():
    print('=== COMPREHENSIVE FINE-TUNING ANALYSIS ===')
    
    # Load test data
    test_df = pd.read_pickle('src/data/processed/test_split.pkl')
    print(f'Test data: {len(test_df)} samples')
    print(f'Categories: {test_df["Primary Keyword"].nunique()}')
    
    # Load embeddings
    base_embeddings = np.load('src/data/processed/base_job_embeddings.npy')
    ft_embeddings = np.load('src/data/processed/finetuned_job_embeddings.npy')
    
    print(f'Base embeddings: {base_embeddings.shape}')
    print(f'Fine-tuned embeddings: {ft_embeddings.shape}')
    
    # Test Python jobs clustering
    python_mask = test_df['Primary Keyword'] == 'Python'
    python_count = python_mask.sum()
    
    if python_count > 1:
        python_indices = test_df[python_mask].head(20).index
        
        python_base = base_embeddings[python_indices]
        python_ft = ft_embeddings[python_indices]
        
        base_sim = cosine_similarity(python_base).mean()
        ft_sim = cosine_similarity(python_ft).mean()
        
        print(f'\\nPYTHON JOBS CLUSTERING ({python_count} total jobs):')
        print(f'Base model avg similarity: {base_sim:.4f}')
        print(f'Fine-tuned model avg similarity: {ft_sim:.4f}')
        print(f'Improvement: {ft_sim - base_sim:+.4f}')
    
    # Test top categories
    top_categories = test_df['Primary Keyword'].value_counts().head(5)
    print(f'\\nTOP CATEGORIES ANALYSIS:')
    
    for cat, count in top_categories.items():
        if count >= 5:  # Need at least 5 samples
            cat_mask = test_df['Primary Keyword'] == cat
            cat_indices = test_df[cat_mask].head(10).index
            
            base_cat = base_embeddings[cat_indices]
            ft_cat = ft_embeddings[cat_indices]
            
            base_sim = cosine_similarity(base_cat).mean()
            ft_sim = cosine_similarity(ft_cat).mean()
            
            print(f'{cat:15s}: {base_sim:.3f} → {ft_sim:.3f} ({ft_sim-base_sim:+.3f})')
    
    # Overall embedding similarity change
    base_flat = base_embeddings.flatten()
    ft_flat = ft_embeddings.flatten()
    
    overall_corr = np.corrcoef(base_flat, ft_flat)[0, 1]
    
    print(f'\\nOVERALL ANALYSIS:')
    print(f'Base-Finetuned correlation: {overall_corr:.4f}')
    
    if overall_corr > 0.95:
        print('✓ Good preservation of semantic structure')
    elif overall_corr > 0.8:
        print('⚠ Moderate changes in embedding space')
    else:
        print('❌ Significant embedding space reorganization')
    
    print('\\n✅ Fine-tuning analysis completed successfully!')

if __name__ == "__main__":
    main()
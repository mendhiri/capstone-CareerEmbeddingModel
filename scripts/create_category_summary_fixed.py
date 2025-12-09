#!/usr/bin/env python3
"""
Create category changes summary plot including SimCSE v4 model.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def create_category_changes_summary():
    """Create comprehensive category changes summary with all three models."""
    print("Creating category changes summary with SimCSE v4 model...")
    
    # Load test data
    test_data = pd.read_pickle("src/data/processed/test_split.pkl")
    
    # Sample for analysis
    sample_size = min(1000, len(test_data))
    sample_indices = np.random.choice(len(test_data), sample_size, replace=False)
    test_data = test_data.iloc[sample_indices].reset_index(drop=True)
    
    # Prepare job texts
    job_texts = []
    for _, row in test_data.iterrows():
        position = str(row['Position']).strip()
        description = str(row['Long Description']).strip()[:200]
        job_text = f"{position}: {description}"
        job_texts.append(job_text)
    
    # Load models and generate embeddings
    print("Generating embeddings from all models...")
    
    base_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    base_embeddings = base_model.encode(job_texts, show_progress_bar=True, convert_to_numpy=True)
    
    ft_model = SentenceTransformer('models/finetuned_model')
    ft_embeddings = ft_model.encode(job_texts, show_progress_bar=True, convert_to_numpy=True)
    
    simcse_model = SentenceTransformer('models/career-embedding-simcse-v4')
    simcse_embeddings = simcse_model.encode(job_texts, show_progress_bar=True, convert_to_numpy=True)
    
    # Analyze category performance
    categories = test_data['Primary Keyword'].values
    unique_categories = test_data['Primary Keyword'].unique()
    
    def calculate_avg_intra_similarity(embeddings, categories):
        """Calculate average intra-category similarity."""
        similarities = {}
        for category in unique_categories:
            cat_mask = test_data['Primary Keyword'] == category
            if cat_mask.sum() < 5:
                continue
            cat_embeddings = embeddings[cat_mask]
            
            # Calculate pairwise similarities
            sims = []
            for i in range(len(cat_embeddings)):
                for j in range(i+1, len(cat_embeddings)):
                    sim = np.dot(cat_embeddings[i], cat_embeddings[j]) / (
                        np.linalg.norm(cat_embeddings[i]) * np.linalg.norm(cat_embeddings[j])
                    )
                    sims.append(sim)
            
            if sims:
                similarities[category] = np.mean(sims)
        
        return similarities
    
    # Calculate similarities for all models
    base_similarities = calculate_avg_intra_similarity(base_embeddings, categories)
    ft_similarities = calculate_avg_intra_similarity(ft_embeddings, categories)
    simcse_similarities = calculate_avg_intra_similarity(simcse_embeddings, categories)
    
    # Get common categories
    common_categories = set(base_similarities.keys()) & set(ft_similarities.keys()) & set(simcse_similarities.keys())
    
    # Prepare data for plotting
    plot_data = []
    for category in common_categories:
        if test_data['Primary Keyword'].value_counts()[category] >= 10:  # Only categories with enough samples
            plot_data.append({
                'Category': category,
                'Baseline': base_similarities[category],
                'Fine-tuned': ft_similarities[category],
                'SimCSE v4': simcse_similarities[category],
                'Sample Count': test_data['Primary Keyword'].value_counts()[category]
            })
    
    # Sort by baseline similarity
    plot_data.sort(key=lambda x: x['Baseline'], reverse=True)
    
    # Take top 12 categories for better visualization
    plot_data = plot_data[:12]
    
    # Create the plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    
    # Plot 1: Similarity comparison
    categories_list = [item['Category'] for item in plot_data]
    baseline_vals = [item['Baseline'] for item in plot_data]
    finetuned_vals = [item['Fine-tuned'] for item in plot_data]
    simcse_vals = [item['SimCSE v4'] for item in plot_data]
    
    x = np.arange(len(categories_list))
    width = 0.25
    
    # Using inferno colormap colors
    bars1 = ax1.bar(x - width, baseline_vals, width, label='Baseline', color='#440154', alpha=0.8)
    bars2 = ax1.bar(x, finetuned_vals, width, label='Fine-tuned', color='#31688e', alpha=0.8)
    bars3 = ax1.bar(x + width, simcse_vals, width, label='SimCSE v4', color='#fde725', alpha=0.8)
    
    ax1.set_xlabel('Job Categories')
    ax1.set_ylabel('Average Intra-Category Similarity')
    ax1.set_title('Intra-Category Similarity by Model', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories_list, rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    
    # Plot 2: Improvement comparison (without legend as requested)
    ft_improvements = [finetuned_vals[i] - baseline_vals[i] for i in range(len(baseline_vals))]
    simcse_improvements = [simcse_vals[i] - baseline_vals[i] for i in range(len(baseline_vals))]
    
    bars4 = ax2.bar(x - width/2, ft_improvements, width, color='#31688e', alpha=0.8)
    bars5 = ax2.bar(x + width/2, simcse_improvements, width, color='#fde725', alpha=0.8)
    
    ax2.set_xlabel('Job Categories')
    ax2.set_ylabel('Improvement over Baseline')
    ax2.set_title('Model Improvements vs Baseline', fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories_list, rotation=45, ha='right')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars4:
        height = bar.get_height()
        ax2.annotate(f'{height:+.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3 if height >= 0 else -15), textcoords="offset points",
                    ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)
    
    for bar in bars5:
        height = bar.get_height()
        ax2.annotate(f'{height:+.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3 if height >= 0 else -15), textcoords="offset points",
                    ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)
    
    plt.suptitle('Three-Model Category Performance Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save the plot
    output_dir = "experiments/comprehensive_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    plot_path = f"{output_dir}/category_changes_summary.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Category changes summary saved: {plot_path}")
    
    # Print summary statistics
    print("\nSUMMARY STATISTICS:")
    print(f"Analyzed {len(plot_data)} job categories")
    
    avg_baseline = np.mean(baseline_vals)
    avg_finetuned = np.mean(finetuned_vals)
    avg_simcse = np.mean(simcse_vals)
    
    print("Average similarities:")
    print(f"  Baseline  : {avg_baseline:.3f}")
    print(f"  Fine-tuned: {avg_finetuned:.3f} ({avg_finetuned-avg_baseline:+.3f})")
    print(f"  SimCSE v4 : {avg_simcse:.3f} ({avg_simcse-avg_baseline:+.3f})")
    
    # Best improvements
    ft_best_idx = np.argmax(ft_improvements)
    simcse_best_idx = np.argmax(simcse_improvements)
    
    print("\nBest improvements:")
    print(f"  Fine-tuned: {categories_list[ft_best_idx]} ({ft_improvements[ft_best_idx]:+.3f})")
    print(f"  SimCSE v4 : {categories_list[simcse_best_idx]} ({simcse_improvements[simcse_best_idx]:+.3f})")
    
    return plot_data

if __name__ == "__main__":
    results = create_category_changes_summary()
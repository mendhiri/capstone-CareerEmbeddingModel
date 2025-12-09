#!/usr/bin/env python3
"""
Comprehensive evaluation and visualization of fine-tuned embeddings.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from scipy.spatial.distance import cosine
from scipy.stats import spearmanr, pearsonr
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# from src.utils.visualization import create_embedding_visualization
from sentence_transformers import SentenceTransformer

class ComprehensiveEvaluator:
    """Comprehensive evaluation of baseline, fine-tuned, and SimCSE v4 embeddings."""
    
    def __init__(self):
        self.data_dir = "src/data/processed"
        self.results_dir = "experiments/comprehensive_analysis"
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Load data and embeddings
        self.load_data()
        
    def load_data(self):
        """Load test data and generate embeddings from all three models."""
        print("Loading data and generating embeddings from all models...")
        
        # Load test data
        self.test_data = pd.read_pickle(f"{self.data_dir}/test_split.pkl")
        print(f"Test data: {len(self.test_data)} samples")
        
        # Sample for evaluation (to manage computation time)
        sample_size = min(1000, len(self.test_data))
        sample_indices = np.random.choice(len(self.test_data), sample_size, replace=False)
        self.test_data = self.test_data.iloc[sample_indices].reset_index(drop=True)
        
        # Prepare job texts
        job_texts = []
        for _, row in self.test_data.iterrows():
            position = str(row['Position']).strip()
            description = str(row['Long Description']).strip()[:200]
            job_text = f"{position}: {description}"
            job_texts.append(job_text)
        
        # Load models and generate embeddings
        print("Generating embeddings from baseline model...")
        base_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.base_embeddings = base_model.encode(job_texts, show_progress_bar=True, convert_to_numpy=True)
        
        print("Generating embeddings from fine-tuned model...")
        ft_model = SentenceTransformer('models/finetuned_model')
        self.finetuned_embeddings = ft_model.encode(job_texts, show_progress_bar=True, convert_to_numpy=True)
        
        print("Generating embeddings from SimCSE v4 model...")
        simcse_model = SentenceTransformer('models/career-embedding-simcse-v4')
        self.simcse_embeddings = simcse_model.encode(job_texts, show_progress_bar=True, convert_to_numpy=True)
        
        print(f"Baseline embeddings shape: {self.base_embeddings.shape}")
        print(f"Fine-tuned embeddings shape: {self.finetuned_embeddings.shape}")
        print(f"SimCSE v4 embeddings shape: {self.simcse_embeddings.shape}")
        
        # Get categories
        self.categories = self.test_data['Primary Keyword'].values
        self.unique_categories = self.test_data['Primary Keyword'].unique()
        print(f"Categories: {len(self.unique_categories)}")
        
    def analyze_intra_category_similarity(self):
        """Analyze similarity within job categories for all three models."""
        print("\n=== INTRA-CATEGORY SIMILARITY ANALYSIS ===")
        
        results = {}
        
        for category in self.unique_categories[:10]:  # Top 10 categories
            cat_indices = self.test_data['Primary Keyword'] == category
            if cat_indices.sum() < 5:  # Skip small categories
                continue
                
            cat_base_emb = self.base_embeddings[cat_indices]
            cat_ft_emb = self.finetuned_embeddings[cat_indices]
            cat_simcse_emb = self.simcse_embeddings[cat_indices]
            
            # Calculate average pairwise similarity
            base_sim = self._avg_pairwise_similarity(cat_base_emb)
            ft_sim = self._avg_pairwise_similarity(cat_ft_emb)
            simcse_sim = self._avg_pairwise_similarity(cat_simcse_emb)
            
            ft_improvement = ft_sim - base_sim
            simcse_improvement = simcse_sim - base_sim
            
            results[category] = {
                'base_similarity': base_sim,
                'finetuned_similarity': ft_sim,
                'simcse_similarity': simcse_sim,
                'ft_improvement': ft_improvement,
                'simcse_improvement': simcse_improvement,
                'sample_count': cat_indices.sum()
            }
            
            print(f"{category:15} ({cat_indices.sum():3d}): Base {base_sim:.3f} | FT {ft_sim:.3f} ({ft_improvement:+.3f}) | SimCSE {simcse_sim:.3f} ({simcse_improvement:+.3f})")
        
        return results
    
    def _avg_pairwise_similarity(self, embeddings):
        """Calculate average pairwise cosine similarity."""
        if len(embeddings) < 2:
            return 0.0
            
        similarities = []
        for i in range(len(embeddings)):
            for j in range(i+1, len(embeddings)):
                sim = 1 - cosine(embeddings[i], embeddings[j])
                similarities.append(sim)
        
        return np.mean(similarities)
    
    def analyze_clustering_quality(self):
        """Analyze clustering quality using silhouette score for all three models."""
        print("\n=== CLUSTERING QUALITY ANALYSIS ===")
        
        # Encode categories as numbers
        unique_cats = list(self.unique_categories)
        cat_labels = [unique_cats.index(cat) for cat in self.categories]
        
        # Calculate silhouette scores
        base_silhouette = silhouette_score(self.base_embeddings, cat_labels)
        ft_silhouette = silhouette_score(self.finetuned_embeddings, cat_labels)
        simcse_silhouette = silhouette_score(self.simcse_embeddings, cat_labels)
        
        ft_improvement = ft_silhouette - base_silhouette
        simcse_improvement = simcse_silhouette - base_silhouette
        
        print(f"Baseline model silhouette score: {base_silhouette:.4f}")
        print(f"Fine-tuned silhouette score: {ft_silhouette:.4f} ({ft_improvement:+.4f})")
        print(f"SimCSE v4 silhouette score: {simcse_silhouette:.4f} ({simcse_improvement:+.4f})")
        
        return {
            'base_silhouette': base_silhouette,
            'finetuned_silhouette': ft_silhouette,
            'simcse_silhouette': simcse_silhouette,
            'ft_improvement': ft_improvement,
            'simcse_improvement': simcse_improvement
        }
    
    def analyze_embedding_correlation(self):
        """Analyze correlation between base and fine-tuned embeddings."""
        print("\n=== EMBEDDING CORRELATION ANALYSIS ===")
        
        # Calculate correlation for each embedding dimension
        correlations = []
        for i in range(self.base_embeddings.shape[1]):
            corr, _ = pearsonr(self.base_embeddings[:, i], self.finetuned_embeddings[:, i])
            correlations.append(corr)
        
        avg_corr = np.mean(correlations)
        min_corr = np.min(correlations)
        max_corr = np.max(correlations)
        
        print(f"Average dimension correlation: {avg_corr:.4f}")
        print(f"Min correlation: {min_corr:.4f}")
        print(f"Max correlation: {max_corr:.4f}")
        
        # Overall embedding correlation
        base_flat = self.base_embeddings.flatten()
        ft_flat = self.finetuned_embeddings.flatten()
        overall_corr, _ = pearsonr(base_flat, ft_flat)
        
        print(f"Overall embedding correlation: {overall_corr:.4f}")
        
        return {
            'avg_dimension_correlation': avg_corr,
            'min_correlation': min_corr,
            'max_correlation': max_corr,
            'overall_correlation': overall_corr,
            'dimension_correlations': correlations
        }
    
    def create_dimensionality_reduction_plot(self):
        """Create t-SNE and PCA visualization plots for all three models."""
        print("\n=== CREATING DIMENSIONALITY REDUCTION PLOTS ===")
        
        # Use all available data (already sampled in load_data)
        sample_size = len(self.test_data)
        sample_base = self.base_embeddings
        sample_ft = self.finetuned_embeddings
        sample_simcse = self.simcse_embeddings
        sample_categories = self.categories
        
        # t-SNE for all three models
        print("Computing t-SNE for all models...")
        perplexity = min(30, sample_size // 4)
        
        print("  - Baseline model t-SNE...")
        tsne1 = TSNE(n_components=2, random_state=42, perplexity=perplexity)
        base_tsne = tsne1.fit_transform(sample_base)
        
        print("  - Fine-tuned model t-SNE...")
        tsne2 = TSNE(n_components=2, random_state=42, perplexity=perplexity)
        ft_tsne = tsne2.fit_transform(sample_ft)
        
        print("  - SimCSE v4 model t-SNE...")
        tsne3 = TSNE(n_components=2, random_state=42, perplexity=perplexity)
        simcse_tsne = tsne3.fit_transform(sample_simcse)
        
        # Create interactive plots with Plotly
        self._create_interactive_plots(
            base_tsne, ft_tsne, simcse_tsne, 
            sample_categories, sample_size
        )
        
        return {
            'sample_size': sample_size,
            'perplexity': perplexity
        }
    
    def _create_interactive_plots(self, base_tsne, ft_tsne, simcse_tsne, categories, sample_size):
        """Create interactive Plotly visualizations for three models."""
        
        # Create subplot figure
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=('Baseline Model', 'Fine-tuned Model', 'SimCSE v4 Model'),
            specs=[[{"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}]]
        )
        
        # Get top categories for coloring
        cat_counts = pd.Series(categories).value_counts()
        top_cats = cat_counts.head(10).index.tolist()
        
        colors = px.colors.sequential.Inferno
        
        for i, cat in enumerate(top_cats):
            cat_mask = categories == cat
            color = colors[i % len(colors)]
            
            if cat_mask.sum() == 0:
                continue
            
            # t-SNE plots for all three models
            fig.add_trace(
                go.Scatter(
                    x=base_tsne[cat_mask, 0], y=base_tsne[cat_mask, 1],
                    mode='markers', name=f'{cat}',
                    marker=dict(color=color, opacity=0.7, size=6),
                    legendgroup=cat, showlegend=True
                ),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=ft_tsne[cat_mask, 0], y=ft_tsne[cat_mask, 1],
                    mode='markers', name=f'{cat}',
                    marker=dict(color=color, opacity=0.7, size=6),
                    legendgroup=cat, showlegend=False
                ),
                row=1, col=2
            )
            
            fig.add_trace(
                go.Scatter(
                    x=simcse_tsne[cat_mask, 0], y=simcse_tsne[cat_mask, 1],
                    mode='markers', name=f'{cat}',
                    marker=dict(color=color, opacity=0.7, size=6),
                    legendgroup=cat, showlegend=False
                ),
                row=1, col=3
            )
        
        fig.update_layout(
            title=f'Three-Model t-SNE Comparison (Sample: {sample_size} jobs)',
            height=600, width=1800
        )
        
        # Save plot
        plot_path = f"{self.results_dir}/embedding_space_comparison.html"
        fig.write_html(plot_path)
        print(f"Interactive plot saved: {plot_path}")
    
    def create_similarity_heatmap(self):
        """Create similarity heatmap between categories."""
        print("\n=== CREATING CATEGORY SIMILARITY HEATMAP ===")
        
        # Get top 15 categories
        top_categories = self.test_data['Primary Keyword'].value_counts().head(15).index.tolist()
        
        # Calculate average embeddings for each category
        base_category_embeddings = []
        ft_category_embeddings = []
        simcse_category_embeddings = []
        
        for cat in top_categories:
            cat_indices = self.test_data['Primary Keyword'] == cat
            base_avg = np.mean(self.base_embeddings[cat_indices], axis=0)
            ft_avg = np.mean(self.finetuned_embeddings[cat_indices], axis=0)
            simcse_avg = np.mean(self.simcse_embeddings[cat_indices], axis=0)
            
            base_category_embeddings.append(base_avg)
            ft_category_embeddings.append(ft_avg)
            simcse_category_embeddings.append(simcse_avg)
        
        base_category_embeddings = np.array(base_category_embeddings)
        ft_category_embeddings = np.array(ft_category_embeddings)
        simcse_category_embeddings = np.array(simcse_category_embeddings)
        
        # Calculate similarity matrices
        base_sim_matrix = self._calculate_similarity_matrix(base_category_embeddings)
        ft_sim_matrix = self._calculate_similarity_matrix(ft_category_embeddings)
        simcse_sim_matrix = self._calculate_similarity_matrix(simcse_category_embeddings)
        
        # Create heatmaps
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(30, 8))
        
        sns.heatmap(base_sim_matrix, xticklabels=top_categories, yticklabels=top_categories,
                   annot=True, fmt='.2f', cmap='inferno', ax=ax1)
        ax1.set_title('Baseline Model - Category Similarity')
        ax1.tick_params(axis='x', rotation=45)
        ax1.tick_params(axis='y', rotation=0)
        
        sns.heatmap(ft_sim_matrix, xticklabels=top_categories, yticklabels=top_categories,
                   annot=True, fmt='.2f', cmap='inferno', ax=ax2)
        ax2.set_title('Fine-tuned Model - Category Similarity')
        ax2.tick_params(axis='x', rotation=45)
        ax2.tick_params(axis='y', rotation=0)
        
        sns.heatmap(simcse_sim_matrix, xticklabels=top_categories, yticklabels=top_categories,
                   annot=True, fmt='.2f', cmap='inferno', ax=ax3)
        ax3.set_title('SimCSE v4 Model - Category Similarity')
        ax3.tick_params(axis='x', rotation=45)
        ax3.tick_params(axis='y', rotation=0)
        
        plt.tight_layout()
        
        heatmap_path = f"{self.results_dir}/category_similarity_heatmap.png"
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Heatmap saved: {heatmap_path}")
        
        return {
            'base_similarity_matrix': base_sim_matrix,
            'finetuned_similarity_matrix': ft_sim_matrix,
            'simcse_similarity_matrix': simcse_sim_matrix,
            'categories': top_categories
        }
    
    def _calculate_similarity_matrix(self, embeddings):
        """Calculate pairwise cosine similarity matrix."""
        n = len(embeddings)
        sim_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                sim_matrix[i, j] = 1 - cosine(embeddings[i], embeddings[j])
        
        return sim_matrix
    
    def run_comprehensive_evaluation(self):
        """Run all evaluations and create visualizations."""
        print("="*60)
        print("COMPREHENSIVE EVALUATION: BASELINE vs FINE-TUNED vs SIMCSE v4")
        print("="*60)
        
        results = {}
        
        # 1. Intra-category similarity analysis
        results['intra_category'] = self.analyze_intra_category_similarity()
        
        # 2. Clustering quality analysis
        results['clustering'] = self.analyze_clustering_quality()
        
        # 3. Embedding correlation analysis
        results['correlation'] = self.analyze_embedding_correlation()
        
        # 4. Dimensionality reduction plots
        results['dimensionality_reduction'] = self.create_dimensionality_reduction_plot()
        
        # 5. Category similarity heatmap
        results['category_similarity'] = self.create_similarity_heatmap()
        
        # Save comprehensive results
        import json
        results_file = f"{self.results_dir}/comprehensive_evaluation_results.json"
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_to_json_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, dict):
                return {key: convert_to_json_serializable(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_json_serializable(item) for item in obj]
            else:
                return obj
        
        json_results = convert_to_json_serializable(results)
        
        with open(results_file, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"\n✅ Comprehensive evaluation completed!")
        print(f"📊 Results saved to: {self.results_dir}/")
        print(f"📈 Interactive plots: {self.results_dir}/embedding_space_comparison.html")
        print(f"🔥 Heatmap: {self.results_dir}/category_similarity_heatmap.png")
        print(f"📄 Full results: {results_file}")
        
        return results

if __name__ == "__main__":
    evaluator = ComprehensiveEvaluator()
    results = evaluator.run_comprehensive_evaluation()
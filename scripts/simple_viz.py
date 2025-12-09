#!/usr/bin/env python3
"""
Simple visualization generator for fine-tuning results.
Creates static images only, no interactive dashboards.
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
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class SimpleVisualizer:
    """Simple visualization generator for embedding analysis."""
    
    def __init__(self):
        self.data_dir = "src/data/processed"
        self.output_dir = "figure/analysis/simple_viz"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Load data
        self.load_data()
        
    def load_data(self):
        """Load test data and embeddings."""
        print("📊 Loading data...")
        
        # Load test data and embeddings
        self.test_data = pd.read_pickle(f"{self.data_dir}/test_split.pkl")
        self.base_embeddings = np.load(f"{self.data_dir}/base_job_embeddings.npy")
        self.finetuned_embeddings = np.load(f"{self.data_dir}/finetuned_job_embeddings.npy")
        
        print(f"   • Test data: {len(self.test_data)} samples")
        print(f"   • Embeddings shape: {self.base_embeddings.shape}")
        
        # Get categories
        self.categories = self.test_data['Primary Keyword'].values
        self.unique_categories = self.test_data['Primary Keyword'].unique()
        
    def create_tsne_comparison(self):
        """Create t-SNE comparison plot."""
        print("🎨 Creating t-SNE visualization...")
        
        # Sample data for visualization (1500 points max)
        sample_size = min(1500, len(self.test_data))
        sample_indices = np.random.choice(len(self.test_data), sample_size, replace=False)
        
        sample_base = self.base_embeddings[sample_indices]
        sample_ft = self.finetuned_embeddings[sample_indices]
        sample_categories = self.categories[sample_indices]
        
        # Get top 8 categories for coloring
        cat_counts = pd.Series(sample_categories).value_counts()
        top_cats = cat_counts.head(8).index.tolist()
        
        # Create color mapping
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F']
        cat_colors = {}
        for i, cat in enumerate(top_cats):
            cat_colors[cat] = colors[i]
        
        # Compute t-SNE
        print("   • Computing t-SNE for base model...")
        tsne1 = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
        base_tsne = tsne1.fit_transform(sample_base)
        
        print("   • Computing t-SNE for fine-tuned model...")
        tsne2 = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
        ft_tsne = tsne2.fit_transform(sample_ft)
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # Plot base model
        for cat in top_cats:
            mask = sample_categories == cat
            if mask.sum() > 0:
                ax1.scatter(base_tsne[mask, 0], base_tsne[mask, 1], 
                           c=cat_colors[cat], label=f'{cat} ({mask.sum()})', 
                           alpha=0.6, s=20)
        
        ax1.set_title('Base Model - t-SNE', fontsize=14, fontweight='bold')
        ax1.set_xlabel('t-SNE 1')
        ax1.set_ylabel('t-SNE 2')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
        
        # Plot fine-tuned model
        for cat in top_cats:
            mask = sample_categories == cat
            if mask.sum() > 0:
                ax2.scatter(ft_tsne[mask, 0], ft_tsne[mask, 1], 
                           c=cat_colors[cat], label=f'{cat} ({mask.sum()})', 
                           alpha=0.6, s=20)
        
        ax2.set_title('Fine-tuned Model - t-SNE', fontsize=14, fontweight='bold')
        ax2.set_xlabel('t-SNE 1')
        ax2.set_ylabel('t-SNE 2')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
        
        plt.suptitle(f'Embedding Space Comparison (Sample: {sample_size} jobs)', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save
        plot_path = f"{self.output_dir}/tsne_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Saved: {plot_path}")
        
    def create_category_analysis(self):
        """Create category-wise similarity analysis."""
        print("📈 Creating category analysis...")
        
        # Calculate intra-category similarities
        top_categories = self.test_data['Primary Keyword'].value_counts().head(12).index.tolist()
        
        results = []
        for category in top_categories:
            cat_indices = self.test_data['Primary Keyword'] == category
            if cat_indices.sum() < 5:
                continue
                
            cat_base_emb = self.base_embeddings[cat_indices]
            cat_ft_emb = self.finetuned_embeddings[cat_indices]
            
            # Calculate average pairwise similarity
            base_sim = self._avg_pairwise_similarity(cat_base_emb)
            ft_sim = self._avg_pairwise_similarity(cat_ft_emb)
            
            results.append({
                'Category': category,
                'Base': base_sim,
                'Finetuned': ft_sim,
                'Change': ft_sim - base_sim,
                'Sample_Count': cat_indices.sum()
            })
        
        df = pd.DataFrame(results)
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Before vs After
        x = np.arange(len(df))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, df['Base'], width, label='Base Model', 
                       color='lightcoral', alpha=0.8)
        bars2 = ax1.bar(x + width/2, df['Finetuned'], width, label='Fine-tuned Model', 
                       color='skyblue', alpha=0.8)
        
        ax1.set_xlabel('Job Categories')
        ax1.set_ylabel('Intra-category Similarity')
        ax1.set_title('Base vs Fine-tuned: Category Similarity')
        ax1.set_xticks(x)
        ax1.set_xticklabels(df['Category'], rotation=45, ha='right')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        # Plot 2: Change magnitude
        colors = ['green' if c > 0 else 'red' for c in df['Change']]
        bars = ax2.bar(df['Category'], df['Change'], color=colors, alpha=0.7)
        
        ax2.set_xlabel('Job Categories')
        ax2.set_ylabel('Change in Similarity')
        ax2.set_title('Fine-tuning Impact by Category')
        ax2.tick_params(axis='x', rotation=45)
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax2.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, (bar, change) in enumerate(zip(bars, df['Change'])):
            height = bar.get_height()
            ax2.annotate(f'{change:+.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3 if height > 0 else -15),
                        textcoords="offset points",
                        ha='center', va='bottom' if height > 0 else 'top', 
                        fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        
        # Save
        plot_path = f"{self.output_dir}/category_analysis.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Saved: {plot_path}")
        
        return df
        
    def _avg_pairwise_similarity(self, embeddings):
        """Calculate average pairwise cosine similarity."""
        if len(embeddings) < 2:
            return 0.0
            
        from scipy.spatial.distance import cosine
        similarities = []
        n_samples = min(50, len(embeddings))  # Limit for speed
        sample_indices = np.random.choice(len(embeddings), n_samples, replace=False)
        sample_emb = embeddings[sample_indices]
        
        for i in range(len(sample_emb)):
            for j in range(i+1, len(sample_emb)):
                sim = 1 - cosine(sample_emb[i], sample_emb[j])
                similarities.append(sim)
        
        return np.mean(similarities)
    
    def create_performance_summary(self):
        """Create overall performance summary plot."""
        print("📊 Creating performance summary...")
        
        # Calculate metrics
        unique_cats = list(self.unique_categories)
        cat_labels = [unique_cats.index(cat) for cat in self.categories]
        
        base_silhouette = silhouette_score(self.base_embeddings, cat_labels)
        ft_silhouette = silhouette_score(self.finetuned_embeddings, cat_labels)
        
        # Overall correlation
        base_flat = self.base_embeddings.flatten()
        ft_flat = self.finetuned_embeddings.flatten()
        from scipy.stats import pearsonr
        overall_corr, _ = pearsonr(base_flat, ft_flat)
        
        # Create summary plot
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Silhouette scores
        models = ['Base Model', 'Fine-tuned Model']
        scores = [base_silhouette, ft_silhouette]
        colors = ['lightcoral', 'skyblue']
        
        bars = ax1.bar(models, scores, color=colors, alpha=0.8)
        ax1.set_ylabel('Silhouette Score')
        ax1.set_title('Clustering Quality Comparison')
        ax1.grid(axis='y', alpha=0.3)
        
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax1.annotate(f'{score:.4f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Improvement metrics
        improvement = ft_silhouette - base_silhouette
        metrics = ['Silhouette\nImprovement', 'Overall\nCorrelation']
        values = [improvement, overall_corr]
        colors = ['green' if improvement > 0 else 'red', 'blue']
        
        bars = ax2.bar(metrics, values, color=colors, alpha=0.7)
        ax2.set_ylabel('Score')
        ax2.set_title('Key Metrics')
        ax2.grid(axis='y', alpha=0.3)
        
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax2.annotate(f'{value:.4f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontweight='bold')
        
        # Plot 3: Sample distribution
        cat_counts = self.test_data['Primary Keyword'].value_counts().head(10)
        ax3.pie(cat_counts.values, labels=cat_counts.index, autopct='%1.1f%%', startangle=90)
        ax3.set_title('Test Data Distribution (Top 10 Categories)')
        
        # Plot 4: Summary text
        ax4.text(0.1, 0.8, f'📊 EVALUATION SUMMARY', fontsize=16, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.1, 0.7, f'Test Samples: {len(self.test_data):,}', fontsize=12, transform=ax4.transAxes)
        ax4.text(0.1, 0.6, f'Categories: {len(self.unique_categories)}', fontsize=12, transform=ax4.transAxes)
        ax4.text(0.1, 0.5, f'Embedding Dim: {self.base_embeddings.shape[1]}', fontsize=12, transform=ax4.transAxes)
        
        ax4.text(0.1, 0.35, f'🎯 KEY RESULTS:', fontsize=14, fontweight='bold', transform=ax4.transAxes)
        
        status = "✅ IMPROVED" if improvement > 0 else "❌ DEGRADED"
        ax4.text(0.1, 0.25, f'Clustering: {status}', fontsize=12, transform=ax4.transAxes)
        ax4.text(0.1, 0.15, f'Improvement: {improvement:+.1%}', fontsize=12, transform=ax4.transAxes)
        ax4.text(0.1, 0.05, f'Space Correlation: {overall_corr:.1%}', fontsize=12, transform=ax4.transAxes)
        
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        ax4.axis('off')
        
        plt.suptitle('Fine-tuning Evaluation Summary', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save
        plot_path = f"{self.output_dir}/performance_summary.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Saved: {plot_path}")
        
        return {
            'base_silhouette': base_silhouette,
            'ft_silhouette': ft_silhouette,
            'improvement': improvement,
            'correlation': overall_corr
        }
    
    def run_all_visualizations(self):
        """Generate all static visualizations."""
        print("="*50)
        print("🎨 GENERATING STATIC VISUALIZATIONS")
        print("="*50)
        
        # 1. t-SNE comparison
        self.create_tsne_comparison()
        
        # 2. Category analysis
        category_df = self.create_category_analysis()
        
        # 3. Performance summary
        summary = self.create_performance_summary()
        
        print("\n" + "="*50)
        print("✅ ALL VISUALIZATIONS COMPLETED!")
        print("="*50)
        print(f"📁 Output directory: {self.output_dir}/")
        print("📊 Generated files:")
        print(f"   • tsne_comparison.png - Embedding space visualization")
        print(f"   • category_analysis.png - Category-wise similarity analysis")
        print(f"   • performance_summary.png - Overall performance metrics")
        
        print(f"\n🎯 Quick Results:")
        print(f"   • Silhouette Score: {summary['base_silhouette']:.4f} → {summary['ft_silhouette']:.4f}")
        print(f"   • Improvement: {summary['improvement']:+.1%}")
        print(f"   • Space Correlation: {summary['correlation']:.1%}")
        
        return summary, category_df

if __name__ == "__main__":
    visualizer = SimpleVisualizer()
    summary, category_df = visualizer.run_all_visualizations()
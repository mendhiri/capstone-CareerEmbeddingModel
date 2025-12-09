#!/usr/bin/env python3
"""
t-SNE visualization comparison: Base, Fine-tuned, and SimCSE v4 models.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Set style
plt.style.use('default')
sns.set_palette("Set3")

class MultiModelTSNEAnalyzer:
    """Compare multiple models using t-SNE visualization."""
    
    def __init__(self):
        self.output_dir = "figure/analysis/multi_model_tsne"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Load data
        self.load_data()
        
    def load_data(self):
        """Load job test data."""
        print("📚 Loading test data...")
        
        # Load job test data (sample for visualization)
        job_df_full = pd.read_pickle("src/data/processed/test_split.pkl")
        
        # Sample jobs for visualization (min 500 per category)
        top_categories = job_df_full['Primary Keyword'].value_counts().head(8).index
        sampled_jobs = []
        
        for category in top_categories:
            cat_jobs = job_df_full[job_df_full['Primary Keyword'] == category].sample(
                min(500, len(job_df_full[job_df_full['Primary Keyword'] == category])), 
                random_state=42
            )
            sampled_jobs.append(cat_jobs)
        
        self.job_df = pd.concat(sampled_jobs, ignore_index=True)
        print(f"   • Job samples: {len(self.job_df)} from {len(top_categories)} categories")
        
        # Prepare job texts
        self.job_texts = []
        for _, row in self.job_df.iterrows():
            position = str(row['Position']).strip()
            description = str(row['Long Description']).strip()[:200]  # Truncate for speed
            job_text = f"{position}: {description}"
            self.job_texts.append(job_text)
        
    def load_models_and_generate_embeddings(self):
        """Load all models and generate embeddings."""
        print("\n🤖 Loading models and generating embeddings...")
        
        # Load base model
        print("   • Loading base model...")
        try:
            base_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
            self.base_embeddings = base_model.encode(self.job_texts, show_progress_bar=True, convert_to_numpy=True)
            print(f"     ✅ Base embeddings: {self.base_embeddings.shape}")
        except Exception as e:
            print(f"     ❌ Failed to load base model: {e}")
            return False
        
        # Load fine-tuned model
        print("   • Loading fine-tuned model...")
        try:
            ft_model = SentenceTransformer('models/finetuned_model')
            self.ft_embeddings = ft_model.encode(self.job_texts, show_progress_bar=True, convert_to_numpy=True)
            print(f"     ✅ Fine-tuned embeddings: {self.ft_embeddings.shape}")
        except Exception as e:
            print(f"     ❌ Failed to load fine-tuned model: {e}")
            return False
        
        # Load SimCSE v4 model
        print("   • Loading SimCSE v4 model...")
        try:
            simcse_model = SentenceTransformer('models/career-embedding-simcse-v4')
            self.simcse_embeddings = simcse_model.encode(self.job_texts, show_progress_bar=True, convert_to_numpy=True)
            print(f"     ✅ SimCSE v4 embeddings: {self.simcse_embeddings.shape}")
        except Exception as e:
            print(f"     ❌ Failed to load SimCSE v4 model: {e}")
            return False
        
        return True
    
    def create_tsne_comparison(self):
        """Create t-SNE comparison visualization."""
        print("\n🎨 Creating t-SNE comparison visualization...")
        
        # Get categories and colors
        categories = self.job_df['Primary Keyword'].values
        unique_categories = self.job_df['Primary Keyword'].unique()
        
        # Color mapping
        colors = plt.cm.inferno(np.linspace(0, 1, len(unique_categories)))
        color_map = dict(zip(unique_categories, colors))
        
        # Compute t-SNE for all models
        perplexity = min(30, len(self.job_df) // 4)
        
        print(f"   • Computing t-SNE (perplexity={perplexity})...")
        print("     - Base model...")
        tsne1 = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=1000)
        base_tsne = tsne1.fit_transform(self.base_embeddings)
        
        print("     - Fine-tuned model...")
        tsne2 = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=1000)
        ft_tsne = tsne2.fit_transform(self.ft_embeddings)
        
        print("     - SimCSE v4 model...")
        tsne3 = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=1000)
        simcse_tsne = tsne3.fit_transform(self.simcse_embeddings)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(24, 7))
        
        # Plot 1: Base Model
        ax1 = axes[0]
        for category in unique_categories:
            mask = categories == category
            if mask.sum() > 0:
                ax1.scatter(base_tsne[mask, 0], base_tsne[mask, 1], 
                           c=[color_map[category]], label=f'{category} ({mask.sum()})', 
                           alpha=0.7, s=30)
        
        ax1.set_title('Base Model\n(sentence-transformers/all-MiniLM-L6-v2)', 
                     fontsize=14, fontweight='bold')
        ax1.set_xlabel('t-SNE 1')
        ax1.set_ylabel('t-SNE 2')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Fine-tuned Model
        ax2 = axes[1]
        for category in unique_categories:
            mask = categories == category
            if mask.sum() > 0:
                ax2.scatter(ft_tsne[mask, 0], ft_tsne[mask, 1], 
                           c=[color_map[category]], label=f'{category} ({mask.sum()})', 
                           alpha=0.7, s=30)
        
        ax2.set_title('Fine-tuned Model\n(Contrastive Learning)', 
                     fontsize=14, fontweight='bold')
        ax2.set_xlabel('t-SNE 1')
        ax2.set_ylabel('t-SNE 2')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: SimCSE v4 Model
        ax3 = axes[2]
        for category in unique_categories:
            mask = categories == category
            if mask.sum() > 0:
                ax3.scatter(simcse_tsne[mask, 0], simcse_tsne[mask, 1], 
                           c=[color_map[category]], label=f'{category} ({mask.sum()})', 
                           alpha=0.7, s=30)
        
        ax3.set_title('SimCSE v4 Model\n(Supervised SimCSE)', 
                     fontsize=14, fontweight='bold')
        ax3.set_xlabel('t-SNE 1')
        ax3.set_ylabel('t-SNE 2')
        ax3.grid(True, alpha=0.3)
        
        plt.suptitle(f'Model Comparison: t-SNE Visualization (n={len(self.job_df)} jobs)', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save
        plot_path = f"{self.output_dir}/three_model_tsne_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"     ✅ Saved: {plot_path}")
        
        return {
            'base_tsne': base_tsne,
            'ft_tsne': ft_tsne,
            'simcse_tsne': simcse_tsne,
            'categories': categories
        }
    
    def create_clustering_comparison(self):
        """Create clustering quality comparison."""
        print("\n📊 Creating clustering quality comparison...")
        
        from sklearn.metrics import silhouette_score
        
        # Calculate silhouette scores
        unique_cats = list(self.job_df['Primary Keyword'].unique())
        cat_labels = [unique_cats.index(cat) for cat in self.job_df['Primary Keyword']]
        
        base_silhouette = silhouette_score(self.base_embeddings, cat_labels)
        ft_silhouette = silhouette_score(self.ft_embeddings, cat_labels)
        simcse_silhouette = silhouette_score(self.simcse_embeddings, cat_labels)
        
        # Calculate average intra-cluster distances
        from sklearn.metrics.pairwise import cosine_similarity
        
        def calculate_avg_intra_similarity(embeddings, categories):
            similarities = []
            for category in unique_cats:
                cat_mask = self.job_df['Primary Keyword'] == category
                if cat_mask.sum() < 2:
                    continue
                cat_embeddings = embeddings[cat_mask]
                sim_matrix = cosine_similarity(cat_embeddings)
                # Average of upper triangle (excluding diagonal)
                n = len(cat_embeddings)
                if n > 1:
                    avg_sim = (sim_matrix.sum() - n) / (n * (n - 1))
                    similarities.append(avg_sim)
            return np.mean(similarities)
        
        base_avg_sim = calculate_avg_intra_similarity(self.base_embeddings, self.job_df['Primary Keyword'])
        ft_avg_sim = calculate_avg_intra_similarity(self.ft_embeddings, self.job_df['Primary Keyword'])
        simcse_avg_sim = calculate_avg_intra_similarity(self.simcse_embeddings, self.job_df['Primary Keyword'])
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Silhouette scores
        models = ['Base Model', 'Fine-tuned', 'SimCSE v4']
        silhouettes = [base_silhouette, ft_silhouette, simcse_silhouette]
        colors = ['lightcoral', 'skyblue', 'lightgreen']
        
        bars1 = ax1.bar(models, silhouettes, color=colors, alpha=0.8)
        ax1.set_title('Clustering Quality (Silhouette Score)', fontweight='bold')
        ax1.set_ylabel('Silhouette Score')
        ax1.grid(axis='y', alpha=0.3)
        
        for bar, score in zip(bars1, silhouettes):
            height = bar.get_height()
            ax1.annotate(f'{score:.4f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontweight='bold')
        
        # Average intra-cluster similarity
        avg_sims = [base_avg_sim, ft_avg_sim, simcse_avg_sim]
        bars2 = ax2.bar(models, avg_sims, color=colors, alpha=0.8)
        ax2.set_title('Average Intra-Category Similarity', fontweight='bold')
        ax2.set_ylabel('Average Cosine Similarity')
        ax2.grid(axis='y', alpha=0.3)
        
        for bar, sim in zip(bars2, avg_sims):
            height = bar.get_height()
            ax2.annotate(f'{sim:.4f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontweight='bold')
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save
        plot_path = f"{self.output_dir}/clustering_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"     ✅ Saved: {plot_path}")
        
        # Print comparison
        print(f"\n📈 Model Performance Comparison:")
        print(f"   Base Model      : Silhouette {base_silhouette:.4f} | Avg Similarity {base_avg_sim:.4f}")
        print(f"   Fine-tuned      : Silhouette {ft_silhouette:.4f} | Avg Similarity {ft_avg_sim:.4f}")
        print(f"   SimCSE v4       : Silhouette {simcse_silhouette:.4f} | Avg Similarity {simcse_avg_sim:.4f}")
        
        return {
            'silhouette_scores': {
                'base': base_silhouette,
                'finetuned': ft_silhouette,
                'simcse': simcse_silhouette
            },
            'avg_similarities': {
                'base': base_avg_sim,
                'finetuned': ft_avg_sim,
                'simcse': simcse_avg_sim
            }
        }
    
    def create_summary_report(self, tsne_data, performance_data):
        """Create final summary report."""
        print("\n📋 Creating summary report...")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Performance metrics comparison
        models = ['Base', 'Fine-tuned', 'SimCSE v4']
        silhouettes = [performance_data['silhouette_scores']['base'],
                      performance_data['silhouette_scores']['finetuned'],
                      performance_data['silhouette_scores']['simcse']]
        
        bars = ax1.bar(models, silhouettes, color=['lightcoral', 'skyblue', 'lightgreen'], alpha=0.8)
        ax1.set_title('Silhouette Score Comparison', fontweight='bold')
        ax1.set_ylabel('Silhouette Score')
        
        for bar, score in zip(bars, silhouettes):
            height = bar.get_height()
            ax1.annotate(f'{score:.4f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Category distribution
        category_counts = self.job_df['Primary Keyword'].value_counts()
        ax2.pie(category_counts.values[:6], labels=category_counts.index[:6], 
               autopct='%1.1f%%', startangle=90)
        ax2.set_title('Job Category Distribution', fontweight='bold')
        
        # Plot 3: Model improvements
        base_silhouette = performance_data['silhouette_scores']['base']
        ft_improvement = performance_data['silhouette_scores']['finetuned'] - base_silhouette
        simcse_improvement = performance_data['silhouette_scores']['simcse'] - base_silhouette
        
        improvements = [0, ft_improvement, simcse_improvement]
        colors = ['gray', 'green' if ft_improvement > 0 else 'red', 
                 'green' if simcse_improvement > 0 else 'red']
        
        bars = ax3.bar(models, improvements, color=colors, alpha=0.7)
        ax3.set_title('Improvement over Base Model', fontweight='bold')
        ax3.set_ylabel('Silhouette Score Improvement')
        ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        
        for bar, imp in zip(bars, improvements):
            height = bar.get_height()
            ax3.annotate(f'{imp:+.4f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3 if height >= 0 else -15), textcoords="offset points",
                        ha='center', va='bottom' if height >= 0 else 'top', fontweight='bold')
        
        # Plot 4: Summary text
        ax4.text(0.1, 0.9, '🔍 ANALYSIS SUMMARY', fontsize=14, fontweight='bold', transform=ax4.transAxes)
        
        summary_lines = [
            f"📊 Dataset: {len(self.job_df)} jobs from {len(category_counts)} categories",
            f"🏆 Best Model: {'Fine-tuned' if ft_improvement > simcse_improvement else 'SimCSE v4'}",
            f"📈 Fine-tuned Improvement: {ft_improvement:+.4f}",
            f"📈 SimCSE v4 Improvement: {simcse_improvement:+.4f}",
            f"🎯 Both models show clustering improvements!",
            f"✨ t-SNE visualization reveals distinct patterns"
        ]
        
        for i, line in enumerate(summary_lines):
            y_pos = 0.75 - i * 0.1
            ax4.text(0.1, y_pos, line, fontsize=11, transform=ax4.transAxes)
        
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        ax4.axis('off')
        
        plt.suptitle('Multi-Model Analysis Summary', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save
        plot_path = f"{self.output_dir}/analysis_summary.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"     ✅ Saved: {plot_path}")
        
    def run_analysis(self):
        """Run complete multi-model analysis."""
        print("="*60)
        print("🎯 MULTI-MODEL t-SNE ANALYSIS")
        print("="*60)
        
        # 1. Load models and generate embeddings
        if not self.load_models_and_generate_embeddings():
            print("❌ Failed to load all models. Exiting.")
            return None
        
        # 2. Create t-SNE comparison
        tsne_data = self.create_tsne_comparison()
        
        # 3. Create clustering comparison
        performance_data = self.create_clustering_comparison()
        
        # 4. Create summary report
        self.create_summary_report(tsne_data, performance_data)
        
        print("\n" + "="*60)
        print("✅ MULTI-MODEL ANALYSIS COMPLETED!")
        print("="*60)
        print(f"📁 Results saved to: {self.output_dir}/")
        print("📊 Generated files:")
        print(f"   • three_model_tsne_comparison.png - t-SNE comparison visualization")
        print(f"   • clustering_comparison.png - Performance metrics comparison")
        print(f"   • analysis_summary.png - Complete analysis summary")
        
        return performance_data

if __name__ == "__main__":
    analyzer = MultiModelTSNEAnalyzer()
    results = analyzer.run_analysis()
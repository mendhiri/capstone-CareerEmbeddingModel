#!/usr/bin/env python3
"""
Comprehensive Career Embedding Evaluation System

Implements multiple evaluation metrics for Content-Based Filtering (CBF) encoder systems:
1. Retrieval Quality Metrics (MRR, Hit Rate@K, AUC)
2. Cosine Similarity Gap Analysis
3. Semantic Textual Similarity (STS) Evaluation
4. Embedding Quality Assessment

Based on evaluation requirements for CBF-encoder systems.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import spearmanr, pearsonr
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

class ComprehensiveEmbeddingEvaluator:
    """
    Comprehensive evaluation system for career embedding models.
    
    Implements multiple metrics essential for CBF-encoder evaluation:
    - Retrieval quality metrics
    - Similarity gap analysis
    - STS-style correlation metrics
    - Ranking performance assessment
    """
    
    def __init__(self, model: SentenceTransformer, career_data: pd.DataFrame):
        self.model = model
        self.career_data = career_data
        self.embeddings = None
        self.results = {}
        
    def encode_dataset(self, show_progress=True):
        """Encode entire dataset for evaluation."""
        print("🔄 Encoding career dataset...")
        texts = [f"{row['Position']} - {str(row['Long Description'])[:200]}" 
                for _, row in self.career_data.iterrows()]
        
        self.embeddings = self.model.encode(texts, show_progress_bar=show_progress)
        print(f"✅ Encoded {len(self.embeddings)} job descriptions")
        
    def create_evaluation_pairs(self, n_pairs: int = 1000) -> Dict:
        """
        Create evaluation pairs for retrieval metrics.
        
        Returns:
            Dict with positive and negative pairs for evaluation
        """
        print(f"🎯 Creating {n_pairs} evaluation pairs...")
        
        # Group by position similarity for positive pairs
        position_groups = {}
        for idx, row in self.career_data.iterrows():
            # Extract key terms from position
            position_clean = row['Position'].lower()
            key_terms = set(position_clean.split()[:3])  # First 3 words
            key = frozenset(key_terms)
            
            if key not in position_groups:
                position_groups[key] = []
            position_groups[key].append(idx)
        
        # Create positive pairs (same position type)
        positive_pairs = []
        for group_indices in position_groups.values():
            if len(group_indices) >= 2:
                # Take pairs within same group
                for i in range(min(len(group_indices), 5)):
                    for j in range(i + 1, min(len(group_indices), 5)):
                        if len(positive_pairs) < n_pairs // 2:
                            positive_pairs.append({
                                'query_idx': group_indices[i],
                                'target_idx': group_indices[j],
                                'label': 1,
                                'query_text': self.career_data.iloc[group_indices[i]]['Position'],
                                'target_text': self.career_data.iloc[group_indices[j]]['Position']
                            })
        
        # Create negative pairs (different position types)
        negative_pairs = []
        group_list = [g for g in position_groups.values() if len(g) > 0]
        
        while len(negative_pairs) < n_pairs // 2 and len(group_list) >= 2:
            # Random pairs from different groups
            i, j = np.random.choice(len(group_list), 2, replace=False)
            
            if len(group_list[i]) > 0 and len(group_list[j]) > 0:
                idx1 = np.random.choice(group_list[i])
                idx2 = np.random.choice(group_list[j])
                
                negative_pairs.append({
                    'query_idx': idx1,
                    'target_idx': idx2,
                    'label': 0,
                    'query_text': self.career_data.iloc[idx1]['Position'],
                    'target_text': self.career_data.iloc[idx2]['Position']
                })
        
        all_pairs = positive_pairs + negative_pairs
        np.random.shuffle(all_pairs)
        
        print(f"✅ Created {len(positive_pairs)} positive + {len(negative_pairs)} negative pairs")
        return {
            'pairs': all_pairs,
            'positive_pairs': positive_pairs,
            'negative_pairs': negative_pairs
        }
    
    def evaluate_cosine_similarity_gap(self, pairs_data: Dict) -> Dict:
        """
        🎯 Cosine Similarity Gap Analysis
        
        Computes gap between positive and negative pair similarities.
        Larger gap = better embedding quality.
        """
        print("🎯 Evaluating Cosine Similarity Gap...")
        
        positive_similarities = []
        negative_similarities = []
        
        for pair in pairs_data['pairs']:
            query_emb = self.embeddings[pair['query_idx']]
            target_emb = self.embeddings[pair['target_idx']]
            
            similarity = cosine_similarity([query_emb], [target_emb])[0, 0]
            
            if pair['label'] == 1:  # Positive pair
                positive_similarities.append(similarity)
            else:  # Negative pair
                negative_similarities.append(similarity)
        
        # Calculate statistics
        pos_mean = np.mean(positive_similarities)
        neg_mean = np.mean(negative_similarities)
        similarity_gap = pos_mean - neg_mean
        
        pos_std = np.std(positive_similarities)
        neg_std = np.std(negative_similarities)
        
        results = {
            'positive_similarity_mean': pos_mean,
            'negative_similarity_mean': neg_mean,
            'similarity_gap': similarity_gap,
            'positive_similarity_std': pos_std,
            'negative_similarity_std': neg_std,
            'positive_similarities': positive_similarities,
            'negative_similarities': negative_similarities
        }
        
        print(f"📊 Positive pairs similarity: {pos_mean:.4f} ± {pos_std:.4f}")
        print(f"📊 Negative pairs similarity: {neg_mean:.4f} ± {neg_std:.4f}")
        print(f"📈 Similarity Gap: {similarity_gap:.4f} (higher is better)")
        
        return results
    
    def evaluate_retrieval_metrics(self, pairs_data: Dict, k_values: List[int] = [1, 3, 5, 10]) -> Dict:
        """
        🎯 Retrieval Quality Metrics: MRR, Hit Rate@K, AUC
        """
        print("🎯 Evaluating Retrieval Metrics (MRR, Hit@K, AUC)...")
        
        # Prepare data for retrieval evaluation
        query_indices = []
        target_similarities = []
        labels = []
        
        for pair in pairs_data['pairs']:
            query_idx = pair['query_idx']
            target_idx = pair['target_idx']
            label = pair['label']
            
            query_emb = self.embeddings[query_idx]
            target_emb = self.embeddings[target_idx]
            
            similarity = cosine_similarity([query_emb], [target_emb])[0, 0]
            
            query_indices.append(query_idx)
            target_similarities.append(similarity)
            labels.append(label)
        
        # Convert to numpy arrays
        similarities = np.array(target_similarities)
        labels = np.array(labels)
        
        # Calculate AUC
        try:
            auc_score = roc_auc_score(labels, similarities)
        except:
            auc_score = 0.5
        
        # For MRR and Hit@K, we need to simulate ranking scenarios
        # Group by query and calculate metrics
        query_groups = {}
        for i, (query_idx, sim, label) in enumerate(zip(query_indices, similarities, labels)):
            if query_idx not in query_groups:
                query_groups[query_idx] = []
            query_groups[query_idx].append((sim, label, i))
        
        # Calculate MRR and Hit@K
        reciprocal_ranks = []
        hit_at_k = {k: [] for k in k_values}
        
        for query_idx, items in query_groups.items():
            if len(items) < 2:  # Need at least 2 items for ranking
                continue
                
            # Sort by similarity (descending)
            items_sorted = sorted(items, key=lambda x: x[0], reverse=True)
            
            # Find first relevant item rank (label=1)
            first_relevant_rank = None
            for rank, (sim, label, _) in enumerate(items_sorted, 1):
                if label == 1:
                    first_relevant_rank = rank
                    break
            
            if first_relevant_rank is not None:
                reciprocal_ranks.append(1.0 / first_relevant_rank)
                
                # Hit@K calculation
                for k in k_values:
                    hit_at_k[k].append(1.0 if first_relevant_rank <= k else 0.0)
            else:
                reciprocal_ranks.append(0.0)
                for k in k_values:
                    hit_at_k[k].append(0.0)
        
        # Calculate final metrics
        mrr = np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0
        hit_rates = {k: np.mean(hit_at_k[k]) if hit_at_k[k] else 0.0 for k in k_values}
        
        results = {
            'auc': auc_score,
            'mrr': mrr,
            'hit_rates': hit_rates,
            'num_queries': len(query_groups)
        }
        
        print(f"📊 AUC Score: {auc_score:.4f}")
        print(f"📊 Mean Reciprocal Rank (MRR): {mrr:.4f}")
        for k, hit_rate in hit_rates.items():
            print(f"📊 Hit Rate@{k}: {hit_rate:.4f}")
        
        return results
    
    def evaluate_sts_style_correlation(self, n_samples: int = 500) -> Dict:
        """
        🧪 Semantic Textual Similarity (STS) Evaluation
        
        Evaluates embedding quality using correlation with semantic similarity.
        """
        print("🧪 Evaluating STS-style Correlation...")
        
        # Create similarity pairs with heuristic gold labels
        sample_indices = np.random.choice(len(self.career_data), 
                                        min(n_samples, len(self.career_data)), 
                                        replace=False)
        
        predicted_similarities = []
        gold_similarities = []
        
        for i in range(len(sample_indices)):
            for j in range(i + 1, min(i + 10, len(sample_indices))):  # Limit pairs
                idx1, idx2 = sample_indices[i], sample_indices[j]
                
                # Compute embedding similarity
                emb1 = self.embeddings[idx1]
                emb2 = self.embeddings[idx2]
                pred_sim = cosine_similarity([emb1], [emb2])[0, 0]
                
                # Compute heuristic gold similarity
                job1 = self.career_data.iloc[idx1]
                job2 = self.career_data.iloc[idx2]
                
                # Heuristic: based on position title overlap
                pos1_words = set(job1['Position'].lower().split())
                pos2_words = set(job2['Position'].lower().split())
                
                jaccard_sim = len(pos1_words & pos2_words) / len(pos1_words | pos2_words) if pos1_words | pos2_words else 0
                
                predicted_similarities.append(pred_sim)
                gold_similarities.append(jaccard_sim)
        
        # Calculate correlations
        spearman_corr, spearman_p = spearmanr(predicted_similarities, gold_similarities)
        pearson_corr, pearson_p = pearsonr(predicted_similarities, gold_similarities)
        
        results = {
            'spearman_correlation': spearman_corr,
            'spearman_p_value': spearman_p,
            'pearson_correlation': pearson_corr,
            'pearson_p_value': pearson_p,
            'n_pairs': len(predicted_similarities),
            'predicted_similarities': predicted_similarities,
            'gold_similarities': gold_similarities
        }
        
        print(f"📊 Spearman Correlation: {spearman_corr:.4f} (p={spearman_p:.4f})")
        print(f"📊 Pearson Correlation: {pearson_corr:.4f} (p={pearson_p:.4f})")
        print(f"📊 Evaluated {len(predicted_similarities)} similarity pairs")
        
        return results
    
    def run_comprehensive_evaluation(self, n_pairs: int = 2000) -> Dict:
        """
        Run complete evaluation pipeline.
        """
        print("🚀 Starting Comprehensive Career Embedding Evaluation")
        print("=" * 60)
        
        # Encode dataset if not already done
        if self.embeddings is None:
            self.encode_dataset()
        
        # Create evaluation pairs
        pairs_data = self.create_evaluation_pairs(n_pairs)
        
        # Run all evaluations
        print("\n" + "=" * 60)
        similarity_gap_results = self.evaluate_cosine_similarity_gap(pairs_data)
        
        print("\n" + "=" * 60)
        retrieval_results = self.evaluate_retrieval_metrics(pairs_data)
        
        print("\n" + "=" * 60)
        sts_results = self.evaluate_sts_style_correlation()
        
        # Combine all results
        self.results = {
            'similarity_gap': similarity_gap_results,
            'retrieval_metrics': retrieval_results,
            'sts_correlation': sts_results,
            'dataset_info': {
                'total_jobs': len(self.career_data),
                'embedding_dim': self.embeddings.shape[1],
                'evaluation_pairs': n_pairs
            }
        }
        
        return self.results
    
    def create_visualization_report(self, save_dir: str = "figure/evaluation_report"):
        """
        Create comprehensive visualization report.
        """
        print(f"\n📊 Creating visualization report in {save_dir}...")
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # 1. Similarity Gap Histogram
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        sim_gap = self.results['similarity_gap']
        plt.hist(sim_gap['positive_similarities'], bins=30, alpha=0.7, 
                label=f"Positive (μ={sim_gap['positive_similarity_mean']:.3f})", color='green')
        plt.hist(sim_gap['negative_similarities'], bins=30, alpha=0.7,
                label=f"Negative (μ={sim_gap['negative_similarity_mean']:.3f})", color='red')
        plt.xlabel('Cosine Similarity')
        plt.ylabel('Frequency')
        plt.title(f'Similarity Distribution (Gap: {sim_gap["similarity_gap"]:.3f})')
        plt.legend()
        
        # 2. Retrieval Metrics Bar Chart
        plt.subplot(2, 2, 2)
        retrieval = self.results['retrieval_metrics']
        metrics = ['AUC', 'MRR'] + [f'Hit@{k}' for k in retrieval['hit_rates'].keys()]
        values = [retrieval['auc'], retrieval['mrr']] + list(retrieval['hit_rates'].values())
        
        bars = plt.bar(metrics, values, color=['blue', 'orange'] + ['purple'] * len(retrieval['hit_rates']))
        plt.ylabel('Score')
        plt.title('Retrieval Quality Metrics')
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        # 3. STS Correlation Scatter Plot
        plt.subplot(2, 2, 3)
        sts = self.results['sts_correlation']
        plt.scatter(sts['gold_similarities'], sts['predicted_similarities'], alpha=0.6)
        plt.xlabel('Gold Similarity (Heuristic)')
        plt.ylabel('Predicted Similarity (Model)')
        plt.title(f'STS Correlation (ρ={sts["spearman_correlation"]:.3f})')
        
        # Add trend line
        z = np.polyfit(sts['gold_similarities'], sts['predicted_similarities'], 1)
        p = np.poly1d(z)
        plt.plot(sts['gold_similarities'], p(sts['gold_similarities']), "r--", alpha=0.8)
        
        # 4. Summary Metrics Table
        plt.subplot(2, 2, 4)
        plt.axis('tight')
        plt.axis('off')
        
        # Create summary table
        summary_data = [
            ['Metric', 'Value', 'Interpretation'],
            ['Similarity Gap', f"{sim_gap['similarity_gap']:.4f}", 'Higher is better'],
            ['AUC Score', f"{retrieval['auc']:.4f}", '0.5=random, 1.0=perfect'],
            ['MRR', f"{retrieval['mrr']:.4f}", 'Mean reciprocal rank'],
            ['Hit@5', f"{retrieval['hit_rates'][5]:.4f}", 'Recall at rank 5'],
            ['Spearman ρ', f"{sts['spearman_correlation']:.4f}", 'Rank correlation'],
            ['Total Jobs', f"{self.results['dataset_info']['total_jobs']:,}", 'Dataset size']
        ]
        
        table = plt.table(cellText=summary_data[1:], colLabels=summary_data[0],
                         cellLoc='center', loc='center', 
                         bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        
        plt.tight_layout()
        plt.savefig(save_path / "comprehensive_evaluation.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save detailed results
        with open(save_path / "evaluation_results.json", 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            results_serializable = self._make_serializable(self.results)
            json.dump(results_serializable, f, indent=2)
        
        print(f"✅ Evaluation report saved to: {save_path}")
        
    def _make_serializable(self, obj):
        """Convert numpy arrays to lists for JSON serialization."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(v) for v in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        else:
            return obj
    
    def print_summary_report(self):
        """Print comprehensive summary of evaluation results."""
        print("\n" + "🎯" * 20)
        print("📊 COMPREHENSIVE EVALUATION SUMMARY")
        print("🎯" * 20)
        
        results = self.results
        
        print(f"\n📈 Dataset Information:")
        print(f"   Total jobs: {results['dataset_info']['total_jobs']:,}")
        print(f"   Embedding dimensions: {results['dataset_info']['embedding_dim']}")
        print(f"   Evaluation pairs: {results['dataset_info']['evaluation_pairs']:,}")
        
        print(f"\n🎯 Cosine Similarity Gap Analysis:")
        gap = results['similarity_gap']
        print(f"   Positive pairs similarity: {gap['positive_similarity_mean']:.4f} ± {gap['positive_similarity_std']:.4f}")
        print(f"   Negative pairs similarity: {gap['negative_similarity_mean']:.4f} ± {gap['negative_similarity_std']:.4f}")
        print(f"   🏆 Similarity Gap: {gap['similarity_gap']:.4f}")
        
        quality_assessment = "Excellent" if gap['similarity_gap'] > 0.4 else "Good" if gap['similarity_gap'] > 0.2 else "Fair"
        print(f"   📊 Quality Assessment: {quality_assessment}")
        
        print(f"\n🎯 Retrieval Quality Metrics:")
        retr = results['retrieval_metrics']
        print(f"   AUC Score: {retr['auc']:.4f}")
        print(f"   Mean Reciprocal Rank (MRR): {retr['mrr']:.4f}")
        for k, hit_rate in retr['hit_rates'].items():
            print(f"   Hit Rate@{k}: {hit_rate:.4f}")
        
        print(f"\n🧪 STS-style Correlation:")
        sts = results['sts_correlation']
        print(f"   Spearman Correlation: {sts['spearman_correlation']:.4f} (p={sts['spearman_p_value']:.4f})")
        print(f"   Pearson Correlation: {sts['pearson_correlation']:.4f} (p={sts['pearson_p_value']:.4f})")
        
        correlation_quality = "Strong" if abs(sts['spearman_correlation']) > 0.6 else "Moderate" if abs(sts['spearman_correlation']) > 0.3 else "Weak"
        print(f"   📊 Correlation Strength: {correlation_quality}")
        
        print(f"\n🏆 OVERALL ASSESSMENT:")
        
        # Calculate overall score
        overall_score = (
            gap['similarity_gap'] * 0.4 +  # 40% weight on similarity gap
            retr['auc'] * 0.3 +              # 30% weight on AUC
            abs(sts['spearman_correlation']) * 0.3  # 30% weight on correlation
        )
        
        overall_grade = "A" if overall_score > 0.7 else "B" if overall_score > 0.5 else "C" if overall_score > 0.3 else "D"
        
        print(f"   Overall Score: {overall_score:.4f}")
        print(f"   Overall Grade: {overall_grade}")
        print(f"   📊 Model Quality: {'Production Ready' if overall_score > 0.6 else 'Needs Improvement'}")
        
        return overall_score
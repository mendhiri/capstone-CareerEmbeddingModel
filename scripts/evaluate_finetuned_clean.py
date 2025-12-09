#!/usr/bin/env python3
"""
Fine-tuned Model Evaluation Script
Calculates STS, MRR, AUC, and Average Precision metrics
"""

import os
import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import spearmanr, pearsonr
import warnings
warnings.filterwarnings('ignore')

class FinetunedModelEvaluator:
    def __init__(self):
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_path = os.path.join(self.base_dir, "src", "data", "processed", "test_split.pkl")
        self.model_path = os.path.join(self.base_dir, "models", "career-embedding")
        self.results_dir = os.path.join(self.base_dir, "figure", "analysis")
        
        # Create results directory if it doesn't exist
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Load data and model
        self.load_data_and_model()
    
    def load_data_and_model(self):
        """Load test data and fine-tuned model."""
        print("Loading test data and fine-tuned model...")
        
        # Load test data
        try:
            self.test_data = pd.read_pickle(self.data_path)
            print(f"Loaded {len(self.test_data)} test samples")
        except Exception as e:
            print(f"Error loading test data: {e}")
            return False
        
        # Load fine-tuned model
        try:
            self.model = SentenceTransformer(self.model_path)
            print(f"Loaded fine-tuned model from {self.model_path}")
        except Exception as e:
            print(f"Error loading fine-tuned model: {e}")
            return False
        
        # Prepare job texts
        self.job_texts = []
        self.job_categories = []
        
        for _, row in self.test_data.iterrows():
            position = str(row['Position']).strip()
            description = str(row['Long Description']).strip()[:300]
            job_text = f"{position}: {description}"
            self.job_texts.append(job_text)
            self.job_categories.append(row['Primary Keyword'])
        
        print(f"Prepared {len(self.job_texts)} job texts for evaluation")
        
        # Generate embeddings
        print("Generating embeddings...")
        self.embeddings = self.model.encode(self.job_texts, show_progress_bar=True, convert_to_numpy=True)
        print(f"Embeddings shape: {self.embeddings.shape}")
        
        return True
    
    def calculate_sts_metrics(self):
        """Calculate Semantic Textual Similarity metrics."""
        print("\n=== CALCULATING STS METRICS ===")
        
        # Create similarity pairs from same categories
        similarity_scores = []
        similarity_labels = []
        
        # Get unique categories
        unique_categories = list(set(self.job_categories))
        
        for category in unique_categories[:15]:  # Limit to top 15 categories for computation
            cat_indices = [i for i, cat in enumerate(self.job_categories) if cat == category]
            
            if len(cat_indices) < 3:
                continue
                
            # Sample pairs within category (positive pairs)
            for i in range(min(10, len(cat_indices))):
                for j in range(i+1, min(i+6, len(cat_indices))):
                    idx1, idx2 = cat_indices[i], cat_indices[j]
                    sim = cosine_similarity([self.embeddings[idx1]], [self.embeddings[idx2]])[0][0]
                    similarity_scores.append(sim)
                    similarity_labels.append(1.0)  # Same category = high similarity
            
            # Sample pairs with different categories (negative pairs)
            other_categories = [c for c in unique_categories if c != category]
            for other_cat in other_categories[:3]:  # Limit other categories
                other_indices = [i for i, cat in enumerate(self.job_categories) if cat == other_cat]
                if len(other_indices) == 0:
                    continue
                    
                for i in range(min(5, len(cat_indices))):
                    for j in range(min(3, len(other_indices))):
                        idx1, idx2 = cat_indices[i], other_indices[j]
                        sim = cosine_similarity([self.embeddings[idx1]], [self.embeddings[idx2]])[0][0]
                        similarity_scores.append(sim)
                        similarity_labels.append(0.0)  # Different category = low similarity
        
        similarity_scores = np.array(similarity_scores)
        similarity_labels = np.array(similarity_labels)
        
        # Calculate correlations
        spearman_corr, spearman_p = spearmanr(similarity_scores, similarity_labels)
        pearson_corr, pearson_p = pearsonr(similarity_scores, similarity_labels)
        
        print(f"STS Spearman Correlation: {spearman_corr:.4f} (p={spearman_p:.6f})")
        print(f"STS Pearson Correlation: {pearson_corr:.4f} (p={pearson_p:.6f})")
        
        return {
            'spearman_correlation': float(spearman_corr),
            'spearman_p_value': float(spearman_p),
            'pearson_correlation': float(pearson_corr),
            'pearson_p_value': float(pearson_p),
            'num_pairs': int(len(similarity_scores))
        }
    
    def calculate_retrieval_metrics(self):
        """Calculate MRR, AUC, and Average Precision for retrieval tasks."""
        print("\n=== CALCULATING RETRIEVAL METRICS ===")
        
        # Use job-to-job retrieval task
        mrr_scores = []
        auc_scores = []
        ap_scores = []
        
        # Sample queries (limit for computation)
        np.random.seed(42)  # Set seed for reproducibility
        query_indices = np.random.choice(len(self.job_texts), min(100, len(self.job_texts)), replace=False)
        
        for query_idx in query_indices:
            query_embedding = self.embeddings[query_idx]
            query_category = self.job_categories[query_idx]
            
            # Calculate similarities with all other jobs
            similarities = cosine_similarity([query_embedding], self.embeddings)[0]
            
            # Remove self-similarity
            similarities[query_idx] = -1
            
            # Create relevance labels (1 for same category, 0 for different)
            relevance_labels = np.array([1 if cat == query_category else 0 for cat in self.job_categories])
            relevance_labels[query_idx] = 0  # Remove self
            
            # Skip if no relevant documents
            if np.sum(relevance_labels) == 0:
                continue
            
            # Sort by similarity (descending)
            sorted_indices = np.argsort(similarities)[::-1]
            sorted_relevance = relevance_labels[sorted_indices]
            sorted_similarities = similarities[sorted_indices]
            
            # Calculate MRR (Mean Reciprocal Rank)
            first_relevant_rank = None
            for rank, relevant in enumerate(sorted_relevance, 1):
                if relevant == 1:
                    first_relevant_rank = rank
                    break
            
            if first_relevant_rank is not None:
                mrr_scores.append(1.0 / first_relevant_rank)
            else:
                mrr_scores.append(0.0)
            
            # Calculate AUC and Average Precision
            if len(np.unique(sorted_relevance)) > 1:  # Need both positive and negative examples
                try:
                    auc = roc_auc_score(sorted_relevance, sorted_similarities)
                    auc_scores.append(auc)
                except:
                    pass
                
                try:
                    ap = average_precision_score(sorted_relevance, sorted_similarities)
                    ap_scores.append(ap)
                except:
                    pass
        
        # Calculate final metrics
        final_mrr = np.mean(mrr_scores) if mrr_scores else 0.0
        final_auc = np.mean(auc_scores) if auc_scores else 0.0
        final_ap = np.mean(ap_scores) if ap_scores else 0.0
        
        print(f"Mean Reciprocal Rank (MRR): {final_mrr:.4f}")
        print(f"Area Under Curve (AUC): {final_auc:.4f}")
        print(f"Average Precision: {final_ap:.4f}")
        
        return {
            'mrr': float(final_mrr),
            'auc': float(final_auc),
            'average_precision': float(final_ap),
            'num_queries': int(len(query_indices)),
            'valid_mrr_queries': int(len(mrr_scores)),
            'valid_auc_queries': int(len(auc_scores)),
            'valid_ap_queries': int(len(ap_scores))
        }
    
    def calculate_precision_at_k(self, k_values=[1, 5, 10]):
        """Calculate Precision@K for different K values."""
        print(f"\n=== CALCULATING PRECISION@K ===")
        
        precision_results = {f'precision_at_{k}': [] for k in k_values}
        
        # Sample queries
        np.random.seed(42)  # Set seed for reproducibility
        query_indices = np.random.choice(len(self.job_texts), min(100, len(self.job_texts)), replace=False)
        
        for query_idx in query_indices:
            query_embedding = self.embeddings[query_idx]
            query_category = self.job_categories[query_idx]
            
            # Calculate similarities
            similarities = cosine_similarity([query_embedding], self.embeddings)[0]
            similarities[query_idx] = -1  # Remove self
            
            # Sort by similarity
            sorted_indices = np.argsort(similarities)[::-1]
            
            # Calculate precision@k for each k
            for k in k_values:
                top_k_indices = sorted_indices[:k]
                top_k_categories = [self.job_categories[idx] for idx in top_k_indices]
                
                relevant_in_top_k = sum(1 for cat in top_k_categories if cat == query_category)
                precision_k = relevant_in_top_k / k
                precision_results[f'precision_at_{k}'].append(precision_k)
        
        # Calculate averages
        final_precision = {}
        for k in k_values:
            final_precision[f'precision_at_{k}'] = float(np.mean(precision_results[f'precision_at_{k}']))
            print(f"Precision@{k}: {final_precision[f'precision_at_{k}']:.4f}")
        
        return final_precision
    
    def run_comprehensive_evaluation(self):
        """Run all evaluation metrics."""
        print("="*60)
        print("FINE-TUNED MODEL EVALUATION")
        print("="*60)
        
        results = {}
        
        # 1. STS Metrics
        results['sts'] = self.calculate_sts_metrics()
        
        # 2. Retrieval Metrics  
        results['retrieval'] = self.calculate_retrieval_metrics()
        
        # 3. Precision@K
        results['precision_at_k'] = self.calculate_precision_at_k()
        
        # 4. Summary
        self.print_summary(results)
        
        # Save results
        results_file = os.path.join(self.results_dir, "finetuned_evaluation_results.json")
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to: {results_file}")
        
        return results
    
    def print_summary(self, results):
        """Print evaluation summary."""
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        
        print("\nSEMANTIC TEXTUAL SIMILARITY:")
        print(f"   Spearman Correlation: {results['sts']['spearman_correlation']:.4f}")
        print(f"   Pearson Correlation:  {results['sts']['pearson_correlation']:.4f}")
        print(f"   Number of pairs:      {results['sts']['num_pairs']}")
        
        print("\nRETRIEVAL PERFORMANCE:")
        print(f"   Mean Reciprocal Rank: {results['retrieval']['mrr']:.4f}")
        print(f"   Area Under Curve:     {results['retrieval']['auc']:.4f}")
        print(f"   Average Precision:    {results['retrieval']['average_precision']:.4f}")
        
        print("\nPRECISION METRICS:")
        for metric, value in results['precision_at_k'].items():
            print(f"   {metric.replace('_', ' ').title()}: {value:.4f}")
        
        print("\nPERFORMANCE ANALYSIS:")
        
        # Performance interpretation
        sts_performance = "Excellent" if results['sts']['spearman_correlation'] > 0.7 else \
                         "Good" if results['sts']['spearman_correlation'] > 0.5 else \
                         "Moderate" if results['sts']['spearman_correlation'] > 0.3 else "Poor"
        
        mrr_performance = "Excellent" if results['retrieval']['mrr'] > 0.8 else \
                         "Good" if results['retrieval']['mrr'] > 0.6 else \
                         "Moderate" if results['retrieval']['mrr'] > 0.4 else "Poor"
        
        print(f"   STS Performance:      {sts_performance}")
        print(f"   Retrieval Performance: {mrr_performance}")
        print(f"   Model Effectiveness:   {'High' if results['retrieval']['auc'] > 0.7 else 'Moderate'}")

if __name__ == "__main__":
    evaluator = FinetunedModelEvaluator()
    results = evaluator.run_comprehensive_evaluation()
#!/usr/bin/env python3
"""
Comprehensive Model Evaluation: NDCG@K and Recall@K
Evaluates three models: Baseline, Fine-tuned, and SimCSE v4
"""

import os
import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple
import logging
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NDCGRecallEvaluator:
    def __init__(self):
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_path = os.path.join(self.base_dir, "src", "data", "processed", "test_split.pkl")
        self.results_dir = os.path.join(self.base_dir, "figure", "analysis")
        
        # Model paths
        self.model_paths = {
            'baseline': 'sentence-transformers/all-MiniLM-L6-v2',
            'finetuned': 'models/career-embedding',
            'simcse_v4': 'models/career-embedding-simcse-v4'
        }
        
        # Create results directory
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Load test data
        self.load_test_data()
    
    def load_test_data(self):
        """Load test dataset for evaluation."""
        try:
            self.test_data = pd.read_pickle(self.data_path)
            logger.info(f"Loaded {len(self.test_data)} test samples")
            
            # Prepare job texts and categories
            self.job_texts = []
            self.job_categories = []
            
            for _, row in self.test_data.iterrows():
                position = str(row['Position']).strip()
                description = str(row['Long Description']).strip()[:300]
                job_text = f"{position}: {description}"
                self.job_texts.append(job_text)
                self.job_categories.append(row['Primary Keyword'])
            
            logger.info(f"Prepared {len(self.job_texts)} job texts for evaluation")
            
        except Exception as e:
            logger.error(f"Error loading test data: {e}")
            raise e
    
    def load_model(self, model_name: str) -> SentenceTransformer:
        """Load a specific model."""
        model_path = self.model_paths[model_name]
        
        try:
            if model_name == 'baseline':
                model = SentenceTransformer(model_path)
                logger.info(f"Loaded baseline model: {model_path}")
            else:
                if not os.path.exists(model_path):
                    logger.error(f"Model path not found: {model_path}")
                    return None
                model = SentenceTransformer(model_path)
                logger.info(f"Loaded {model_name} model from: {model_path}")
            
            return model
        except Exception as e:
            logger.error(f"Error loading {model_name} model: {e}")
            return None
    
    def calculate_dcg(self, relevance_scores: List[float], k: int) -> float:
        """Calculate Discounted Cumulative Gain at K."""
        dcg = 0.0
        for i in range(min(k, len(relevance_scores))):
            dcg += relevance_scores[i] / np.log2(i + 2)  # i+2 because log2(1) = 0
        return dcg
    
    def calculate_ndcg_at_k(self, relevance_scores: List[float], k: int) -> float:
        """Calculate Normalized DCG at K."""
        # Calculate DCG
        dcg = self.calculate_dcg(relevance_scores, k)
        
        # Calculate IDCG (Ideal DCG) - sort relevance scores in descending order
        ideal_relevance = sorted(relevance_scores, reverse=True)
        idcg = self.calculate_dcg(ideal_relevance, k)
        
        # Calculate NDCG
        if idcg == 0:
            return 0.0
        return dcg / idcg
    
    def calculate_recall_at_k(self, relevant_retrieved: int, total_relevant: int, k: int) -> float:
        """Calculate Recall at K."""
        if total_relevant == 0:
            return 0.0
        return relevant_retrieved / total_relevant
    
    def evaluate_model(self, model_name: str, k_values: List[int] = [1, 5, 10, 20]) -> Dict:
        """Evaluate a single model for NDCG@K and Recall@K."""
        logger.info(f"\n{'='*60}")
        logger.info(f"EVALUATING {model_name.upper()} MODEL")
        logger.info(f"{'='*60}")
        
        # Load model
        model = self.load_model(model_name)
        if model is None:
            return {}
        
        # Generate embeddings
        logger.info("Generating embeddings...")
        embeddings = model.encode(self.job_texts, show_progress_bar=True, convert_to_numpy=True)
        logger.info(f"Embeddings shape: {embeddings.shape}")
        
        # Evaluation metrics
        ndcg_scores = {f'ndcg_at_{k}': [] for k in k_values}
        recall_scores = {f'recall_at_{k}': [] for k in k_values}
        
        # Sample queries for evaluation (limit for computation efficiency)
        np.random.seed(42)
        query_indices = np.random.choice(len(self.job_texts), min(200, len(self.job_texts)), replace=False)
        
        logger.info(f"Evaluating on {len(query_indices)} queries...")
        
        for i, query_idx in enumerate(query_indices):
            if (i + 1) % 50 == 0:
                logger.info(f"Processed {i + 1}/{len(query_indices)} queries...")
            
            query_embedding = embeddings[query_idx]
            query_category = self.job_categories[query_idx]
            
            # Calculate similarities with all other jobs
            similarities = cosine_similarity([query_embedding], embeddings)[0]
            
            # Remove self-similarity
            similarities[query_idx] = -1
            
            # Create relevance labels (binary: 1 for same category, 0 for different)
            relevance_labels = np.array([1 if cat == query_category else 0 for cat in self.job_categories])
            relevance_labels[query_idx] = 0  # Remove self
            
            # Sort by similarity (descending)
            sorted_indices = np.argsort(similarities)[::-1]
            sorted_relevance = relevance_labels[sorted_indices]
            
            # Total relevant documents for this query
            total_relevant = np.sum(relevance_labels)
            
            # Skip if no relevant documents
            if total_relevant == 0:
                continue
            
            # Calculate metrics for each K
            for k in k_values:
                # Get top-k results
                top_k_relevance = sorted_relevance[:k]
                
                # NDCG@K calculation
                ndcg_k = self.calculate_ndcg_at_k(top_k_relevance.tolist(), k)
                ndcg_scores[f'ndcg_at_{k}'].append(ndcg_k)
                
                # Recall@K calculation
                relevant_retrieved = np.sum(top_k_relevance)
                recall_k = self.calculate_recall_at_k(relevant_retrieved, total_relevant, k)
                recall_scores[f'recall_at_{k}'].append(recall_k)
        
        # Calculate average scores
        results = {}
        
        for k in k_values:
            ndcg_key = f'ndcg_at_{k}'
            recall_key = f'recall_at_{k}'
            
            results[ndcg_key] = {
                'mean': float(np.mean(ndcg_scores[ndcg_key])),
                'std': float(np.std(ndcg_scores[ndcg_key])),
                'count': len(ndcg_scores[ndcg_key])
            }
            
            results[recall_key] = {
                'mean': float(np.mean(recall_scores[recall_key])),
                'std': float(np.std(recall_scores[recall_key])),
                'count': len(recall_scores[recall_key])
            }
        
        # Print results
        self.print_model_results(model_name, results, k_values)
        
        return results
    
    def print_model_results(self, model_name: str, results: Dict, k_values: List[int]):
        """Print evaluation results for a model."""
        logger.info(f"\nRESULTS FOR {model_name.upper()} MODEL:")
        logger.info("-" * 50)
        
        logger.info("\nNDCG@K Scores:")
        for k in k_values:
            ndcg = results[f'ndcg_at_{k}']
            logger.info(f"  NDCG@{k:2d}: {ndcg['mean']:.4f} (±{ndcg['std']:.4f})")
        
        logger.info("\nRecall@K Scores:")
        for k in k_values:
            recall = results[f'recall_at_{k}']
            logger.info(f"  Recall@{k:2d}: {recall['mean']:.4f} (±{recall['std']:.4f})")
    
    def run_comprehensive_evaluation(self, k_values: List[int] = [1, 5, 10, 20]) -> Dict:
        """Run evaluation on all three models."""
        logger.info("\n" + "="*80)
        logger.info("COMPREHENSIVE NDCG@K AND RECALL@K EVALUATION")
        logger.info("Models: Baseline, Fine-tuned, SimCSE v4")
        logger.info("="*80)
        
        all_results = {}
        
        # Evaluate each model
        for model_name in ['baseline', 'finetuned', 'simcse_v4']:
            try:
                model_results = self.evaluate_model(model_name, k_values)
                all_results[model_name] = model_results
            except Exception as e:
                logger.error(f"Error evaluating {model_name}: {e}")
                all_results[model_name] = {}
        
        # Generate comparison report
        self.generate_comparison_report(all_results, k_values)
        
        # Save results
        results_file = os.path.join(self.results_dir, "ndcg_recall_evaluation_results.json")
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        logger.info(f"\nResults saved to: {results_file}")
        
        return all_results
    
    def generate_comparison_report(self, all_results: Dict, k_values: List[int]):
        """Generate comparison report across models."""
        logger.info("\n" + "="*80)
        logger.info("MODEL COMPARISON REPORT")
        logger.info("="*80)
        
        # NDCG Comparison
        logger.info("\nNDCG@K COMPARISON:")
        logger.info("-" * 60)
        logger.info(f"{'Metric':<12} {'Baseline':<12} {'Fine-tuned':<12} {'SimCSE v4':<12}")
        logger.info("-" * 60)
        
        for k in k_values:
            metric = f"NDCG@{k}"
            baseline_score = all_results.get('baseline', {}).get(f'ndcg_at_{k}', {}).get('mean', 0)
            finetuned_score = all_results.get('finetuned', {}).get(f'ndcg_at_{k}', {}).get('mean', 0)
            simcse_score = all_results.get('simcse_v4', {}).get(f'ndcg_at_{k}', {}).get('mean', 0)
            
            logger.info(f"{metric:<12} {baseline_score:<12.4f} {finetuned_score:<12.4f} {simcse_score:<12.4f}")
        
        # Recall Comparison
        logger.info("\nRECALL@K COMPARISON:")
        logger.info("-" * 60)
        logger.info(f"{'Metric':<12} {'Baseline':<12} {'Fine-tuned':<12} {'SimCSE v4':<12}")
        logger.info("-" * 60)
        
        for k in k_values:
            metric = f"Recall@{k}"
            baseline_score = all_results.get('baseline', {}).get(f'recall_at_{k}', {}).get('mean', 0)
            finetuned_score = all_results.get('finetuned', {}).get(f'recall_at_{k}', {}).get('mean', 0)
            simcse_score = all_results.get('simcse_v4', {}).get(f'recall_at_{k}', {}).get('mean', 0)
            
            logger.info(f"{metric:<12} {baseline_score:<12.4f} {finetuned_score:<12.4f} {simcse_score:<12.4f}")
        
        # Performance Analysis
        logger.info("\nPERFORMANCE ANALYSIS:")
        logger.info("-" * 40)
        
        # Find best performing model for each metric
        for k in k_values:
            ndcg_scores = {
                'Baseline': all_results.get('baseline', {}).get(f'ndcg_at_{k}', {}).get('mean', 0),
                'Fine-tuned': all_results.get('finetuned', {}).get(f'ndcg_at_{k}', {}).get('mean', 0),
                'SimCSE v4': all_results.get('simcse_v4', {}).get(f'ndcg_at_{k}', {}).get('mean', 0)
            }
            
            recall_scores = {
                'Baseline': all_results.get('baseline', {}).get(f'recall_at_{k}', {}).get('mean', 0),
                'Fine-tuned': all_results.get('finetuned', {}).get(f'recall_at_{k}', {}).get('mean', 0),
                'SimCSE v4': all_results.get('simcse_v4', {}).get(f'recall_at_{k}', {}).get('mean', 0)
            }
            
            best_ndcg = max(ndcg_scores.items(), key=lambda x: x[1])
            best_recall = max(recall_scores.items(), key=lambda x: x[1])
            
            logger.info(f"Best NDCG@{k}: {best_ndcg[0]} ({best_ndcg[1]:.4f})")
            logger.info(f"Best Recall@{k}: {best_recall[0]} ({best_recall[1]:.4f})")
        
        logger.info("\n" + "="*80)

def main():
    """Main function to run the evaluation."""
    evaluator = NDCGRecallEvaluator()
    
    # Run comprehensive evaluation
    k_values = [1, 5, 10, 20]
    results = evaluator.run_comprehensive_evaluation(k_values)
    
    logger.info("\nEvaluation completed successfully!")
    return results

if __name__ == "__main__":
    main()
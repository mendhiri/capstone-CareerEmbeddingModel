"""
Comprehensive evaluation metrics for career embedding models.

Includes:
1. Semantic Textual Similarity (STS) metrics
2. Retrieval quality metrics for CBF evaluation
3. Cosine similarity analysis
4. Information retrieval metrics
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics.pairwise import cosine_similarity
import torch
from sentence_transformers import SentenceTransformer
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class CareerEmbeddingEvaluator:
    """Comprehensive evaluator for career embedding models."""
    
    def __init__(self):
        self.evaluation_results = {}
    
    def create_evaluation_dataset(
        self, 
        texts: List[str], 
        categories: List[str], 
        num_positive_pairs: int = 1000,
        num_negative_pairs: int = 1000
    ) -> Dict[str, Any]:
        """Create evaluation dataset with positive and negative pairs."""
        
        # Group texts by category
        category_groups = {}
        for text, category in zip(texts, categories):
            if category not in category_groups:
                category_groups[category] = []
            category_groups[category].append(text)
        
        positive_pairs = []
        negative_pairs = []
        
        # Create positive pairs (same category)
        for category, cat_texts in category_groups.items():
            if len(cat_texts) >= 2:
                # Sample positive pairs from same category
                category_pairs = min(num_positive_pairs // len(category_groups), len(cat_texts) // 2)
                for _ in range(category_pairs):
                    if len(cat_texts) >= 2:
                        idx1, idx2 = np.random.choice(len(cat_texts), 2, replace=False)
                        positive_pairs.append((cat_texts[idx1], cat_texts[idx2], 1, category))
        
        # Create negative pairs (different categories)
        categories_list = list(category_groups.keys())
        for _ in range(num_negative_pairs):
            if len(categories_list) >= 2:
                cat1, cat2 = np.random.choice(categories_list, 2, replace=False)
                if len(category_groups[cat1]) > 0 and len(category_groups[cat2]) > 0:
                    text1 = np.random.choice(category_groups[cat1])
                    text2 = np.random.choice(category_groups[cat2])
                    negative_pairs.append((text1, text2, 0, f"{cat1}_vs_{cat2}"))
        
        all_pairs = positive_pairs + negative_pairs
        np.random.shuffle(all_pairs)
        
        logger.info(f"Created evaluation dataset: {len(positive_pairs)} positive + {len(negative_pairs)} negative pairs")
        
        return {
            'pairs': all_pairs,
            'positive_count': len(positive_pairs),
            'negative_count': len(negative_pairs),
            'categories': categories_list
        }
    
    def calculate_sts_metrics(
        self, 
        model: SentenceTransformer, 
        evaluation_data: Dict[str, Any]
    ) -> Dict[str, float]:
        """Calculate Semantic Textual Similarity metrics."""
        
        pairs = evaluation_data['pairs']
        
        # Extract texts and labels
        texts1 = [pair[0] for pair in pairs]
        texts2 = [pair[1] for pair in pairs]
        labels = [pair[2] for pair in pairs]
        
        # Generate embeddings
        logger.info("Generating embeddings for STS evaluation...")
        embeddings1 = model.encode(texts1, convert_to_tensor=False)
        embeddings2 = model.encode(texts2, convert_to_tensor=False)
        
        # Calculate cosine similarities
        cosine_scores = []
        for emb1, emb2 in zip(embeddings1, embeddings2):
            cos_sim = cosine_similarity([emb1], [emb2])[0][0]
            cosine_scores.append(cos_sim)
        
        # Calculate correlations
        spearman_corr, spearman_p = spearmanr(labels, cosine_scores)
        pearson_corr, pearson_p = pearsonr(labels, cosine_scores)
        
        # Calculate similarity gaps
        positive_sims = [sim for sim, label in zip(cosine_scores, labels) if label == 1]
        negative_sims = [sim for sim, label in zip(cosine_scores, labels) if label == 0]
        
        similarity_gap = np.mean(positive_sims) - np.mean(negative_sims)
        
        return {
            'spearman_correlation': spearman_corr,
            'spearman_p_value': spearman_p,
            'pearson_correlation': pearson_corr,
            'pearson_p_value': pearson_p,
            'cosine_similarity_gap': similarity_gap,
            'positive_sim_mean': np.mean(positive_sims),
            'negative_sim_mean': np.mean(negative_sims),
            'positive_sim_std': np.std(positive_sims),
            'negative_sim_std': np.std(negative_sims)
        }
    
    def calculate_retrieval_metrics(
        self, 
        model: SentenceTransformer, 
        evaluation_data: Dict[str, Any],
        k_values: List[int] = [1, 3, 5, 10]
    ) -> Dict[str, Any]:
        """Calculate retrieval quality metrics for CBF evaluation."""
        
        pairs = evaluation_data['pairs']
        
        # Extract data
        queries = [pair[0] for pair in pairs]
        candidates = [pair[1] for pair in pairs]
        labels = [pair[2] for pair in pairs]
        
        # Generate embeddings
        logger.info("Generating embeddings for retrieval evaluation...")
        query_embeddings = model.encode(queries, convert_to_tensor=False)
        candidate_embeddings = model.encode(candidates, convert_to_tensor=False)
        
        # Calculate cosine similarities
        similarities = []
        for q_emb, c_emb in zip(query_embeddings, candidate_embeddings):
            sim = cosine_similarity([q_emb], [c_emb])[0][0]
            similarities.append(sim)
        
        # Calculate MRR (Mean Reciprocal Rank)
        mrr_scores = []
        for i, (sim, label) in enumerate(zip(similarities, labels)):
            if label == 1:  # Positive pair
                # Find rank among all candidates for this query
                query_sims = [similarities[j] for j in range(len(similarities)) if queries[j] == queries[i]]
                sorted_sims = sorted(query_sims, reverse=True)
                rank = sorted_sims.index(sim) + 1
                mrr_scores.append(1.0 / rank)
        
        mrr = np.mean(mrr_scores) if mrr_scores else 0.0
        
        # Calculate Hit Rate@K
        hit_rates = {}
        for k in k_values:
            hits = 0
            total = 0
            
            # Group by queries
            query_groups = {}
            for i, (query, sim, label) in enumerate(zip(queries, similarities, labels)):
                if query not in query_groups:
                    query_groups[query] = []
                query_groups[query].append((sim, label))
            
            for query, query_data in query_groups.items():
                # Sort by similarity
                query_data.sort(key=lambda x: x[0], reverse=True)
                
                # Check if any positive in top-k
                top_k = query_data[:k]
                has_positive = any(label == 1 for sim, label in top_k)
                
                hits += int(has_positive)
                total += 1
            
            hit_rates[f'hit_rate@{k}'] = hits / total if total > 0 else 0.0
        
        # Calculate AUC
        auc_score = roc_auc_score(labels, similarities) if len(set(labels)) > 1 else 0.0
        ap_score = average_precision_score(labels, similarities) if len(set(labels)) > 1 else 0.0
        
        return {
            'mrr': mrr,
            'auc': auc_score,
            'average_precision': ap_score,
            **hit_rates
        }
    
    def evaluate_model_comprehensive(
        self, 
        model: SentenceTransformer, 
        texts: List[str], 
        categories: List[str],
        model_name: str = "model"
    ) -> Dict[str, Any]:
        """Run comprehensive evaluation on a model."""
        
        logger.info(f"Starting comprehensive evaluation for {model_name}")
        
        # Create evaluation dataset
        eval_data = self.create_evaluation_dataset(texts, categories)
        
        # Calculate STS metrics
        sts_metrics = self.calculate_sts_metrics(model, eval_data)
        
        # Calculate retrieval metrics
        retrieval_metrics = self.calculate_retrieval_metrics(model, eval_data)
        
        # Combine all metrics
        all_metrics = {
            'model_name': model_name,
            'evaluation_size': len(eval_data['pairs']),
            **sts_metrics,
            **retrieval_metrics
        }
        
        logger.info(f"Evaluation completed for {model_name}")
        
        return all_metrics
    
    def compare_models(
        self, 
        base_model: SentenceTransformer,
        finetuned_model: SentenceTransformer,
        texts: List[str],
        categories: List[str]
    ) -> Dict[str, Any]:
        """Compare base and fine-tuned models."""
        
        logger.info("Comparing base and fine-tuned models...")
        
        # Evaluate both models
        base_results = self.evaluate_model_comprehensive(
            base_model, texts, categories, "base_model"
        )
        
        finetuned_results = self.evaluate_model_comprehensive(
            finetuned_model, texts, categories, "finetuned_model"
        )
        
        # Calculate improvements
        improvements = {}
        for key in base_results:
            if key not in ['model_name', 'evaluation_size'] and isinstance(base_results[key], (int, float)):
                base_val = base_results[key]
                ft_val = finetuned_results[key]
                
                if base_val != 0:
                    improvement = ((ft_val - base_val) / abs(base_val)) * 100
                    improvements[f'{key}_improvement_%'] = improvement
                    improvements[f'{key}_improvement_absolute'] = ft_val - base_val
        
        return {
            'base_model_results': base_results,
            'finetuned_model_results': finetuned_results,
            'improvements': improvements,
            'comparison_summary': self._create_comparison_summary(base_results, finetuned_results, improvements)
        }
    
    def _create_comparison_summary(
        self, 
        base_results: Dict[str, Any], 
        ft_results: Dict[str, Any], 
        improvements: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create a summary of model comparison."""
        
        key_metrics = [
            'spearman_correlation', 'pearson_correlation', 'cosine_similarity_gap',
            'mrr', 'auc', 'hit_rate@5'
        ]
        
        summary = {
            'overall_improvement': 0,
            'improved_metrics': 0,
            'degraded_metrics': 0,
            'key_improvements': {}
        }
        
        total_improvement = 0
        for metric in key_metrics:
            if f'{metric}_improvement_%' in improvements:
                improvement = improvements[f'{metric}_improvement_%']
                total_improvement += improvement
                
                if improvement > 0:
                    summary['improved_metrics'] += 1
                elif improvement < 0:
                    summary['degraded_metrics'] += 1
                
                summary['key_improvements'][metric] = {
                    'base': base_results.get(metric, 0),
                    'finetuned': ft_results.get(metric, 0),
                    'improvement_%': improvement
                }
        
        summary['overall_improvement'] = total_improvement / len(key_metrics)
        
        return summary


def load_and_evaluate_models(
    data_path: str,
    base_model_path: str,
    finetuned_model_path: str,
    output_path: str = None
) -> Dict[str, Any]:
    """Main function to load and evaluate models."""
    
    from src.embeddings.dataset import load_career_dataset
    from src.evaluation.metrics import CareerEmbeddingEvaluator
    from run_embed_simcse import extract_job_category
    
    # Load data
    logger.info("Loading career dataset for evaluation...")
    career_data = load_career_dataset(data_path)
    
    # Sample for evaluation (to manage computation)
    sample_size = min(5000, len(career_data['text']))
    indices = np.random.choice(len(career_data['text']), sample_size, replace=False)
    
    texts = [career_data['text'][i] for i in indices]
    categories = [extract_job_category(text) for text in texts]
    
    logger.info(f"Using {len(texts)} samples for evaluation")
    
    # Load models
    logger.info("Loading models...")
    base_model = SentenceTransformer(base_model_path)
    finetuned_model = SentenceTransformer(finetuned_model_path)
    
    # Evaluate
    evaluator = CareerEmbeddingEvaluator()
    results = evaluator.compare_models(base_model, finetuned_model, texts, categories)
    
    # Save results
    if output_path:
        import json
        output_file = Path(output_path) / "evaluation_results.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {output_file}")
    
    return results
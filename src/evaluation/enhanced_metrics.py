#!/usr/bin/env python3
"""
Enhanced Evaluation Framework for Career Embeddings

Provides comprehensive evaluation that correlates better with practical performance:
1. Semantic similarity tasks specific to career domain
2. Job clustering quality assessment
3. Real-world similarity benchmarks
4. Practical application metrics
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sentence_transformers import SentenceTransformer
from typing import Dict, List, Tuple, Optional
import json
from pathlib import Path

from ..embeddings.dataset import load_career_dataset


class CareerEmbeddingEvaluator:
    """Enhanced evaluator for career embeddings with practical metrics."""
    
    def __init__(self, model_path: str, data_path: str):
        self.model = SentenceTransformer(model_path)
        self.data_path = data_path
        self.career_data = load_career_dataset(data_path)
        
    def create_career_similarity_benchmarks(self) -> List[Dict]:
        """Create domain-specific similarity benchmarks."""
        
        benchmarks = [
            # Similar job titles
            {
                "text1": "Senior Python Developer",
                "text2": "Python Software Engineer",
                "expected_similarity": 0.85,
                "category": "job_title_similarity"
            },
            {
                "text1": "Frontend React Developer",
                "text2": "React.js Frontend Engineer", 
                "expected_similarity": 0.90,
                "category": "job_title_similarity"
            },
            {
                "text1": "DevOps Engineer",
                "text2": "Site Reliability Engineer",
                "expected_similarity": 0.75,
                "category": "job_title_similarity"
            },
            
            # Tech stack similarity
            {
                "text1": "Looking for Python Django developer with PostgreSQL",
                "text2": "Python developer needed, Django framework, PostgreSQL database",
                "expected_similarity": 0.80,
                "category": "tech_stack_similarity"
            },
            {
                "text1": "React TypeScript frontend developer",
                "text2": "Frontend engineer with React and TypeScript experience",
                "expected_similarity": 0.85,
                "category": "tech_stack_similarity"
            },
            
            # Different roles (should have lower similarity)
            {
                "text1": "Senior Python Backend Developer",
                "text2": "Junior Frontend Designer",
                "expected_similarity": 0.20,
                "category": "different_roles"
            },
            {
                "text1": "DevOps Kubernetes Engineer",
                "text2": "Mobile iOS Developer",
                "expected_similarity": 0.25,
                "category": "different_roles"
            },
            
            # Company culture similarity
            {
                "text1": "Startup environment, fast-paced, remote work",
                "text2": "Dynamic startup culture, work from home, agile development",
                "expected_similarity": 0.70,
                "category": "company_culture"
            },
            {
                "text1": "Large enterprise, corporate environment, office-based",
                "text2": "Small startup, flexible schedule, remote-first",
                "expected_similarity": 0.30,
                "category": "company_culture"
            }
        ]
        
        return benchmarks
        
    def evaluate_similarity_benchmarks(self, benchmarks: List[Dict]) -> Dict[str, float]:
        """Evaluate model on similarity benchmarks."""
        
        results = {
            "overall_accuracy": 0.0,
            "mae": 0.0,
            "mse": 0.0,
            "category_results": {}
        }
        
        all_errors = []
        category_errors = {}
        
        for benchmark in benchmarks:
            # Get embeddings
            emb1 = self.model.encode([benchmark["text1"]])[0]
            emb2 = self.model.encode([benchmark["text2"]])[0]
            
            # Calculate similarity
            actual_similarity = cosine_similarity([emb1], [emb2])[0][0]
            expected_similarity = benchmark["expected_similarity"]
            
            # Calculate error
            error = abs(actual_similarity - expected_similarity)
            all_errors.append(error)
            
            # Track by category
            category = benchmark["category"]
            if category not in category_errors:
                category_errors[category] = []
            category_errors[category].append(error)
            
            print(f"{category}: Expected {expected_similarity:.3f}, Got {actual_similarity:.3f}, Error {error:.3f}")
        
        # Overall metrics
        results["mae"] = np.mean(all_errors)
        results["mse"] = np.mean([e**2 for e in all_errors])
        results["overall_accuracy"] = 1.0 - results["mae"]  # Inverse of MAE
        
        # Category-specific metrics
        for category, errors in category_errors.items():
            results["category_results"][category] = {
                "mae": np.mean(errors),
                "count": len(errors),
                "accuracy": 1.0 - np.mean(errors)
            }
        
        return results
        
    def evaluate_job_clustering(self, sample_size: int = 1000) -> Dict[str, float]:
        """Evaluate how well embeddings cluster similar jobs."""
        
        # Sample data for clustering evaluation
        texts = self.career_data['text'][:sample_size]
        categories = [self._extract_simple_category(text) for text in texts]
        
        # Get embeddings
        print(f"Encoding {len(texts)} texts for clustering evaluation...")
        embeddings = self.model.encode(texts)
        
        # Perform clustering
        unique_categories = list(set(categories))
        n_clusters = min(len(unique_categories), 10)  # Limit clusters for practical evaluation
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(embeddings)
        
        # Convert category labels to numeric
        category_to_num = {cat: i for i, cat in enumerate(unique_categories)}
        true_labels = [category_to_num[cat] for cat in categories]
        
        # Calculate clustering metrics
        silhouette = silhouette_score(embeddings, cluster_labels)
        ari = adjusted_rand_score(true_labels, cluster_labels)
        
        # Calculate intra-cluster vs inter-cluster similarity
        intra_similarities = []
        inter_similarities = []
        
        for cluster_id in range(n_clusters):
            cluster_indices = np.where(cluster_labels == cluster_id)[0]
            if len(cluster_indices) > 1:
                # Intra-cluster similarities
                cluster_embeddings = embeddings[cluster_indices]
                cluster_sim_matrix = cosine_similarity(cluster_embeddings)
                # Get upper triangle (excluding diagonal)
                upper_triangle = cluster_sim_matrix[np.triu_indices_from(cluster_sim_matrix, k=1)]
                intra_similarities.extend(upper_triangle)
        
        # Inter-cluster similarities (sample pairs from different clusters)
        for i in range(min(500, len(embeddings))):  # Sample to avoid too many computations
            for j in range(i+1, min(500, len(embeddings))):
                if cluster_labels[i] != cluster_labels[j]:
                    sim = cosine_similarity([embeddings[i]], [embeddings[j]])[0][0]
                    inter_similarities.append(sim)
        
        return {
            "silhouette_score": silhouette,
            "adjusted_rand_index": ari,
            "intra_cluster_similarity_mean": np.mean(intra_similarities) if intra_similarities else 0,
            "inter_cluster_similarity_mean": np.mean(inter_similarities) if inter_similarities else 0,
            "separation_gap": (np.mean(intra_similarities) - np.mean(inter_similarities)) if intra_similarities and inter_similarities else 0,
            "n_clusters": n_clusters,
            "sample_size": sample_size
        }
        
    def evaluate_practical_scenarios(self) -> Dict[str, float]:
        """Evaluate on practical job matching scenarios."""
        
        scenarios = [
            {
                "query": "Python developer with Django experience",
                "candidates": [
                    "Senior Python Developer with Django and PostgreSQL",
                    "Python Software Engineer, Django framework, REST APIs",
                    "Frontend React Developer with JavaScript",
                    "Java Spring Boot Developer",
                    "DevOps Engineer with Kubernetes"
                ],
                "expected_order": [0, 1, 2, 3, 4]  # First two should be most similar
            },
            {
                "query": "React frontend engineer remote work",
                "candidates": [
                    "React.js Frontend Developer, remote position available",
                    "Frontend Engineer with React and TypeScript, work from home",
                    "Vue.js Frontend Developer, office-based",
                    "Backend Python Developer, remote",
                    "Mobile Android Developer"
                ],
                "expected_order": [0, 1, 3, 2, 4]
            }
        ]
        
        ranking_accuracies = []
        top3_precisions = []
        
        for scenario in scenarios:
            query_emb = self.model.encode([scenario["query"]])[0]
            candidate_embs = self.model.encode(scenario["candidates"])
            
            # Calculate similarities
            similarities = cosine_similarity([query_emb], candidate_embs)[0]
            
            # Get ranking (descending order of similarity)
            actual_ranking = np.argsort(similarities)[::-1]
            expected_ranking = scenario["expected_order"]
            
            # Calculate ranking accuracy (Spearman-like correlation)
            ranking_correlation = np.corrcoef(actual_ranking, expected_ranking)[0, 1]
            ranking_accuracies.append(ranking_correlation)
            
            # Calculate precision@3 (how many of top 3 are actually good)
            top3_actual = set(actual_ranking[:3])
            top3_expected = set(expected_ranking[:3])
            precision_at_3 = len(top3_actual & top3_expected) / 3
            top3_precisions.append(precision_at_3)
            
            print(f"Query: {scenario['query']}")
            print(f"Actual ranking: {actual_ranking}")
            print(f"Expected ranking: {expected_ranking}")
            print(f"Ranking correlation: {ranking_correlation:.3f}")
            print(f"Precision@3: {precision_at_3:.3f}")
            print()
        
        return {
            "mean_ranking_correlation": np.mean(ranking_accuracies),
            "mean_precision_at_3": np.mean(top3_precisions),
            "scenario_count": len(scenarios)
        }
        
    def _extract_simple_category(self, text: str) -> str:
        """Extract simple job category for clustering evaluation."""
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['frontend', 'react', 'vue', 'angular']):
            return 'frontend'
        elif any(word in text_lower for word in ['backend', 'api', 'server', 'python', 'java']):
            return 'backend'
        elif any(word in text_lower for word in ['devops', 'infrastructure', 'kubernetes', 'aws']):
            return 'devops'
        elif any(word in text_lower for word in ['mobile', 'android', 'ios', 'flutter']):
            return 'mobile'
        elif any(word in text_lower for word in ['data', 'analyst', 'scientist', 'ml', 'ai']):
            return 'data'
        else:
            return 'other'
    
    def run_comprehensive_evaluation(self) -> Dict:
        """Run all evaluation metrics."""
        
        print("=" * 60)
        print("COMPREHENSIVE CAREER EMBEDDING EVALUATION")
        print("=" * 60)
        
        results = {}
        
        # 1. Similarity benchmarks
        print("1. Evaluating similarity benchmarks...")
        benchmarks = self.create_career_similarity_benchmarks()
        similarity_results = self.evaluate_similarity_benchmarks(benchmarks)
        results["similarity_benchmarks"] = similarity_results
        
        print(f"Similarity Benchmark Results:")
        print(f"  Overall MAE: {similarity_results['mae']:.3f}")
        print(f"  Overall Accuracy: {similarity_results['overall_accuracy']:.3f}")
        print()
        
        # 2. Clustering evaluation
        print("2. Evaluating job clustering quality...")
        clustering_results = self.evaluate_job_clustering(sample_size=500)
        results["job_clustering"] = clustering_results
        
        print(f"Clustering Results:")
        print(f"  Silhouette Score: {clustering_results['silhouette_score']:.3f}")
        print(f"  Separation Gap: {clustering_results['separation_gap']:.3f}")
        print(f"  Intra-cluster Similarity: {clustering_results['intra_cluster_similarity_mean']:.3f}")
        print()
        
        # 3. Practical scenarios
        print("3. Evaluating practical job matching scenarios...")
        practical_results = self.evaluate_practical_scenarios()
        results["practical_scenarios"] = practical_results
        
        print(f"Practical Scenario Results:")
        print(f"  Mean Ranking Correlation: {practical_results['mean_ranking_correlation']:.3f}")
        print(f"  Mean Precision@3: {practical_results['mean_precision_at_3']:.3f}")
        print()
        
        # 4. Overall assessment
        overall_score = (
            similarity_results['overall_accuracy'] * 0.4 +
            (clustering_results['silhouette_score'] + 1) / 2 * 0.3 +  # Normalize silhouette to [0,1]
            practical_results['mean_ranking_correlation'] * 0.3
        )
        
        results["overall_assessment"] = {
            "composite_score": overall_score,
            "similarity_weight": 0.4,
            "clustering_weight": 0.3,
            "practical_weight": 0.3
        }
        
        print("=" * 60)
        print(f"OVERALL ASSESSMENT: {overall_score:.3f}")
        print("=" * 60)
        
        return results
    
    def save_evaluation_results(self, results: Dict, output_path: str):
        """Save evaluation results to file."""
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"Evaluation results saved to: {output_path}")


def compare_models(baseline_path: str, improved_path: str, data_path: str) -> Dict:
    """Compare baseline vs improved model performance."""
    
    print("COMPARING MODELS")
    print("=" * 60)
    
    # Evaluate baseline
    print("Evaluating baseline model...")
    baseline_evaluator = CareerEmbeddingEvaluator(baseline_path, data_path)
    baseline_results = baseline_evaluator.run_comprehensive_evaluation()
    
    print("\n" + "="*60 + "\n")
    
    # Evaluate improved model
    print("Evaluating improved model...")
    improved_evaluator = CareerEmbeddingEvaluator(improved_path, data_path)
    improved_results = improved_evaluator.run_comprehensive_evaluation()
    
    # Calculate improvements
    improvements = {
        "similarity_mae_improvement": baseline_results["similarity_benchmarks"]["mae"] - improved_results["similarity_benchmarks"]["mae"],
        "clustering_improvement": improved_results["job_clustering"]["silhouette_score"] - baseline_results["job_clustering"]["silhouette_score"],
        "practical_improvement": improved_results["practical_scenarios"]["mean_ranking_correlation"] - baseline_results["practical_scenarios"]["mean_ranking_correlation"],
        "overall_improvement": improved_results["overall_assessment"]["composite_score"] - baseline_results["overall_assessment"]["composite_score"]
    }
    
    comparison_results = {
        "baseline": baseline_results,
        "improved": improved_results,
        "improvements": improvements
    }
    
    print("=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    print(f"Similarity MAE Improvement: {improvements['similarity_mae_improvement']:.3f}")
    print(f"Clustering Score Improvement: {improvements['clustering_improvement']:.3f}")
    print(f"Practical Ranking Improvement: {improvements['practical_improvement']:.3f}")
    print(f"Overall Score Improvement: {improvements['overall_improvement']:.3f}")
    print("=" * 60)
    
    return comparison_results


if __name__ == "__main__":
    # Test the enhanced evaluator
    evaluator = CareerEmbeddingEvaluator(
        model_path="models/career-embedding-simcse-v4",
        data_path="src/data/raw/djinni.parquet"
    )
    
    results = evaluator.run_comprehensive_evaluation()
    evaluator.save_evaluation_results(results, "figure/analysis/v4/enhanced_evaluation_results.json")
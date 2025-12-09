"""
Extrinsic evaluation metrics for job retrieval, role similarity, and clustering quality.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, homogeneity_score, completeness_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')


class ExtrinsicEvaluator:
    """Extrinsic evaluation of embeddings through downstream tasks."""
    
    def __init__(self, embeddings: np.ndarray, job_df: pd.DataFrame):
        """
        Args:
            embeddings: Embedding matrix (n_samples, embedding_dim)
            job_df: DataFrame with job data
        """
        self.embeddings = embeddings
        self.job_df = job_df.reset_index(drop=True)
        
    def evaluate_job_retrieval(self, top_k_values: List[int] = [1, 5, 10]) -> Dict[str, float]:
        """
        Evaluate Position -> Long Description retrieval task.
        For each position, find how well we can retrieve the correct description.
        """
        
        # Create position and description embeddings separately
        position_texts = self.job_df['Position'].tolist()
        description_texts = self.job_df['Long Description'].tolist()
        
        # For simplicity, assume embeddings contain combined text
        # In practice, you'd encode positions and descriptions separately
        n_samples = len(position_texts)
        
        # Use cosine similarity for retrieval
        similarities = cosine_similarity(self.embeddings)
        
        results = {}
        
        for k in top_k_values:
            correct_retrievals = 0
            
            for i in range(n_samples):
                # Get top-k most similar jobs (excluding self)
                sim_scores = similarities[i]
                sim_scores[i] = -1  # Exclude self
                
                top_k_indices = np.argsort(sim_scores)[-k:][::-1]
                
                # Check if any top-k jobs have same Primary Keyword (proxy for relevance)
                query_keyword = self.job_df.iloc[i]['Primary Keyword']
                
                for idx in top_k_indices:
                    if self.job_df.iloc[idx]['Primary Keyword'] == query_keyword:
                        correct_retrievals += 1
                        break
            
            recall_at_k = correct_retrievals / n_samples
            results[f'recall@{k}'] = float(recall_at_k)
        
        return results
    
    def evaluate_role_similarity_search(self, sample_size: int = 1000) -> Dict[str, float]:
        """
        Evaluate role similarity search quality.
        For each job, check if nearest neighbors have similar roles.
        """
        
        # Sample jobs for efficiency
        if len(self.job_df) > sample_size:
            sample_indices = np.random.choice(len(self.job_df), sample_size, replace=False)
            sample_embeddings = self.embeddings[sample_indices]
            sample_df = self.job_df.iloc[sample_indices].reset_index(drop=True)
        else:
            sample_embeddings = self.embeddings
            sample_df = self.job_df
        
        # Find nearest neighbors
        nbrs = NearestNeighbors(n_neighbors=min(21, len(sample_df)), metric='cosine')
        nbrs.fit(sample_embeddings)
        
        distances, indices = nbrs.kneighbors(sample_embeddings)
        
        # Evaluate neighbor quality at different k values
        results = {}
        for k in [5, 10, 20]:
            if k >= len(sample_df):
                continue
                
            keyword_match_scores = []
            
            for i, neighbor_indices in enumerate(indices):
                query_keyword = sample_df.iloc[i]['Primary Keyword']
                
                # Check neighbors (excluding self at index 0)
                neighbor_keywords = [sample_df.iloc[neighbor_indices[j]]['Primary Keyword'] 
                                   for j in range(1, min(k+1, len(neighbor_indices)))]
                
                # Calculate percentage of neighbors with same keyword
                matches = sum(1 for kw in neighbor_keywords if kw == query_keyword)
                match_score = matches / len(neighbor_keywords) if neighbor_keywords else 0
                keyword_match_scores.append(match_score)
            
            results[f'keyword_match@{k}'] = float(np.mean(keyword_match_scores))
        
        return results
    
    def evaluate_clustering_quality(self, n_clusters: Optional[int] = None) -> Dict[str, float]:
        """
        Evaluate clustering quality using Primary Keywords as ground truth.
        """
        
        # Determine number of clusters
        if n_clusters is None:
            n_clusters = len(self.job_df['Primary Keyword'].unique())
        
        # Perform clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(self.embeddings)
        
        # Get ground truth labels
        true_labels = pd.Categorical(self.job_df['Primary Keyword']).codes
        
        # Compute clustering metrics
        results = {
            'adjusted_rand_score': float(adjusted_rand_score(true_labels, cluster_labels)),
            'normalized_mutual_info': float(normalized_mutual_info_score(true_labels, cluster_labels)),
            'homogeneity': float(homogeneity_score(true_labels, cluster_labels)),
            'completeness': float(completeness_score(true_labels, cluster_labels)),
        }
        
        # Add silhouette score if feasible
        if len(self.embeddings) < 10000:  # Avoid memory issues
            silhouette = silhouette_score(self.embeddings, cluster_labels)
            results['silhouette_score'] = float(silhouette)
        
        return results
    
    def evaluate_semantic_coherence(self, top_k: int = 10) -> Dict[str, float]:
        """
        Evaluate semantic coherence by checking if similar embeddings have similar job characteristics.
        """
        
        results = {}
        
        # Check position-level coherence
        position_coherence_scores = []
        
        for i in range(len(self.embeddings)):
            # Find nearest neighbors
            similarities = cosine_similarity(
                self.embeddings[i].reshape(1, -1), 
                self.embeddings
            )[0]
            
            # Exclude self
            similarities[i] = -1
            
            # Get top-k neighbors
            top_k_indices = np.argsort(similarities)[-top_k:][::-1]
            
            # Check if neighbors have similar position words
            query_position = str(self.job_df.iloc[i]['Position']).lower()
            query_words = set(query_position.split())
            
            coherence_scores = []
            for idx in top_k_indices:
                neighbor_position = str(self.job_df.iloc[idx]['Position']).lower()
                neighbor_words = set(neighbor_position.split())
                
                # Jaccard similarity
                intersection = len(query_words.intersection(neighbor_words))
                union = len(query_words.union(neighbor_words))
                jaccard = intersection / union if union > 0 else 0
                coherence_scores.append(jaccard)
            
            position_coherence_scores.append(np.mean(coherence_scores))
        
        results['position_coherence'] = float(np.mean(position_coherence_scores))
        
        return results


class RetrievalEvaluator:
    """Specialized evaluator for retrieval tasks."""
    
    def __init__(self, query_embeddings: np.ndarray, corpus_embeddings: np.ndarray,
                 query_df: pd.DataFrame, corpus_df: pd.DataFrame):
        """
        Args:
            query_embeddings: Query embeddings
            corpus_embeddings: Corpus embeddings to search in
            query_df: DataFrame with query data
            corpus_df: DataFrame with corpus data
        """
        self.query_embeddings = query_embeddings
        self.corpus_embeddings = corpus_embeddings
        self.query_df = query_df
        self.corpus_df = corpus_df
    
    def evaluate_retrieval_metrics(self, relevance_column: str = 'Primary Keyword',
                                 k_values: List[int] = [1, 5, 10]) -> Dict[str, float]:
        """
        Evaluate retrieval performance using standard IR metrics.
        
        Args:
            relevance_column: Column to determine relevance
            k_values: k values for recall@k and precision@k
        """
        
        # Compute similarity matrix
        similarities = cosine_similarity(self.query_embeddings, self.corpus_embeddings)
        
        results = {}
        
        for k in k_values:
            recall_scores = []
            precision_scores = []
            mrr_scores = []
            
            for i, query_sim in enumerate(similarities):
                # Get query relevance label
                query_label = self.query_df.iloc[i][relevance_column]
                
                # Find top-k most similar corpus items
                top_k_indices = np.argsort(query_sim)[-k:][::-1]
                
                # Find relevant corpus items for this query
                relevant_indices = self.corpus_df[self.corpus_df[relevance_column] == query_label].index.tolist()
                
                if not relevant_indices:
                    continue
                
                # Calculate metrics
                retrieved_relevant = len(set(top_k_indices).intersection(set(relevant_indices)))
                
                # Recall@k
                recall = retrieved_relevant / len(relevant_indices)
                recall_scores.append(recall)
                
                # Precision@k
                precision = retrieved_relevant / k
                precision_scores.append(precision)
                
                # MRR (Mean Reciprocal Rank)
                for rank, idx in enumerate(top_k_indices, 1):
                    if idx in relevant_indices:
                        mrr_scores.append(1.0 / rank)
                        break
                else:
                    mrr_scores.append(0.0)
            
            results[f'recall@{k}'] = float(np.mean(recall_scores)) if recall_scores else 0.0
            results[f'precision@{k}'] = float(np.mean(precision_scores)) if precision_scores else 0.0
            results[f'mrr@{k}'] = float(np.mean(mrr_scores)) if mrr_scores else 0.0
        
        return results


def run_extrinsic_evaluation(embeddings: np.ndarray, job_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Run comprehensive extrinsic evaluation.
    
    Args:
        embeddings: Embedding matrix
        job_df: DataFrame with job data
        
    Returns:
        Dictionary with all extrinsic metrics
    """
    
    evaluator = ExtrinsicEvaluator(embeddings, job_df)
    
    print("Running extrinsic evaluation...")
    
    results = {
        "job_retrieval": evaluator.evaluate_job_retrieval(),
        "role_similarity": evaluator.evaluate_role_similarity_search(),
        "clustering_quality": evaluator.evaluate_clustering_quality(),
        "semantic_coherence": evaluator.evaluate_semantic_coherence()
    }
    
    print("Extrinsic evaluation complete!")
    return results


def compare_retrieval_performance(base_embeddings: np.ndarray,
                                finetuned_embeddings: np.ndarray,
                                job_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """
    Compare retrieval performance between base and fine-tuned models.
    """
    
    print("Comparing retrieval performance...")
    
    base_results = run_extrinsic_evaluation(base_embeddings, job_df)
    finetuned_results = run_extrinsic_evaluation(finetuned_embeddings, job_df)
    
    return {
        "base_model": base_results,
        "finetuned_model": finetuned_results,
        "improvement": {
            metric: {
                sub_metric: finetuned_results[metric][sub_metric] - base_results[metric][sub_metric]
                for sub_metric in base_results[metric].keys()
                if isinstance(base_results[metric][sub_metric], (int, float))
            }
            for metric in base_results.keys()
        }
    }


if __name__ == "__main__":
    # Example usage
    test_df = pd.read_pickle("src/data/processed/test_split.pkl")
    base_embeddings = np.load("src/data/processed/base_embeddings.npy")
    
    results = run_extrinsic_evaluation(base_embeddings, test_df)
    print("Extrinsic Evaluation Results:", results)
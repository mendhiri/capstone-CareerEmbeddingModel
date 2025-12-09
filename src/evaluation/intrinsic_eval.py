"""
Intrinsic evaluation metrics for semantic structure analysis.
Includes STS correlation, intra/inter-cluster distances, and neighbor entropy.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import pdist, squareform
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')


class IntrinsicEvaluator:
    """Intrinsic evaluation of embedding quality."""
    
    def __init__(self, embeddings: np.ndarray, labels: List[str]):
        """
        Args:
            embeddings: Embedding matrix (n_samples, embedding_dim)
            labels: List of labels (e.g., Primary Keywords)
        """
        self.embeddings = embeddings
        self.labels = labels
        self.label_to_idx = {label: i for i, label in enumerate(set(labels))}
        self.unique_labels = list(set(labels))
        
    def compute_sts_correlation(self, similarity_pairs: List[Tuple[int, int, float]]) -> Dict[str, float]:
        """
        Compute STS-style correlation between cosine similarities and human judgments.
        
        Args:
            similarity_pairs: List of (idx1, idx2, human_score) tuples
        """
        if len(similarity_pairs) == 0:
            return {"spearman": 0.0, "pearson": 0.0}
            
        cosine_scores = []
        human_scores = []
        
        for idx1, idx2, human_score in similarity_pairs:
            if idx1 < len(self.embeddings) and idx2 < len(self.embeddings):
                cosine_score = cosine_similarity(
                    self.embeddings[idx1].reshape(1, -1),
                    self.embeddings[idx2].reshape(1, -1)
                )[0, 0]
                cosine_scores.append(cosine_score)
                human_scores.append(human_score)
        
        if len(cosine_scores) < 2:
            return {"spearman": 0.0, "pearson": 0.0}
            
        spearman_corr, _ = spearmanr(cosine_scores, human_scores)
        pearson_corr, _ = pearsonr(cosine_scores, human_scores)
        
        return {
            "spearman": float(spearman_corr) if not np.isnan(spearman_corr) else 0.0,
            "pearson": float(pearson_corr) if not np.isnan(pearson_corr) else 0.0
        }
    
    def compute_intra_cluster_coherence(self) -> Dict[str, float]:
        """Compute average intra-cluster cosine distance for each label."""
        intra_distances = {}
        
        for label in self.unique_labels:
            label_indices = [i for i, l in enumerate(self.labels) if l == label]
            
            if len(label_indices) < 2:
                intra_distances[label] = 0.0
                continue
                
            label_embeddings = self.embeddings[label_indices]
            
            # Compute pairwise cosine similarities within cluster
            similarities = cosine_similarity(label_embeddings)
            
            # Get upper triangle (excluding diagonal) 
            mask = np.triu(np.ones_like(similarities), k=1).astype(bool)
            intra_similarities = similarities[mask]
            
            # Convert to distances and take mean
            intra_distances[label] = float(1 - np.mean(intra_similarities))
        
        # Overall average
        avg_intra_distance = np.mean(list(intra_distances.values()))
        
        return {
            "per_label": intra_distances,
            "average": float(avg_intra_distance)
        }
    
    def compute_inter_cluster_separation(self) -> Dict[str, float]:
        """Compute average inter-cluster distances between different labels."""
        inter_distances = {}
        
        for i, label1 in enumerate(self.unique_labels):
            for label2 in self.unique_labels[i+1:]:
                label1_indices = [i for i, l in enumerate(self.labels) if l == label1]
                label2_indices = [i for i, l in enumerate(self.labels) if l == label2]
                
                if len(label1_indices) == 0 or len(label2_indices) == 0:
                    continue
                    
                # Sample up to 100 examples from each cluster for efficiency
                label1_sample = np.random.choice(label1_indices, min(100, len(label1_indices)), replace=False)
                label2_sample = np.random.choice(label2_indices, min(100, len(label2_indices)), replace=False)
                
                label1_embeddings = self.embeddings[label1_sample]
                label2_embeddings = self.embeddings[label2_sample]
                
                # Compute cross-cluster similarities
                cross_similarities = cosine_similarity(label1_embeddings, label2_embeddings)
                
                # Convert to distance
                avg_inter_distance = float(1 - np.mean(cross_similarities))
                inter_distances[f"{label1}_vs_{label2}"] = avg_inter_distance
        
        # Overall average
        avg_inter_distance = np.mean(list(inter_distances.values())) if inter_distances else 0.0
        
        return {
            "per_pair": inter_distances,
            "average": float(avg_inter_distance)
        }
    
    def compute_neighbor_label_entropy(self, k: int = 20) -> Dict[str, float]:
        """
        Compute neighbor label entropy to detect over-separation.
        High entropy = diverse neighbors, Low entropy = homogeneous neighbors.
        """
        if len(self.embeddings) < k:
            k = len(self.embeddings) - 1
            
        # Find k-nearest neighbors
        nbrs = NearestNeighbors(n_neighbors=k+1, metric='cosine').fit(self.embeddings)
        distances, indices = nbrs.kneighbors(self.embeddings)
        
        entropies = []
        
        for i, neighbor_indices in enumerate(indices):
            # Exclude self (first neighbor)
            neighbor_indices = neighbor_indices[1:]
            
            # Get neighbor labels
            neighbor_labels = [self.labels[j] for j in neighbor_indices]
            
            # Compute label distribution
            label_counts = {}
            for label in neighbor_labels:
                label_counts[label] = label_counts.get(label, 0) + 1
            
            # Compute entropy
            total = len(neighbor_labels)
            entropy = 0.0
            for count in label_counts.values():
                p = count / total
                if p > 0:
                    entropy -= p * np.log2(p)
            
            entropies.append(entropy)
        
        return {
            "per_sample": entropies,
            "average": float(np.mean(entropies)),
            "std": float(np.std(entropies))
        }
    
    def compute_cluster_ratio_metric(self) -> float:
        """
        Compute the ratio of inter-cluster to intra-cluster distances.
        Higher ratio indicates better separation.
        """
        intra_result = self.compute_intra_cluster_coherence()
        inter_result = self.compute_inter_cluster_separation()
        
        avg_intra = intra_result["average"]
        avg_inter = inter_result["average"]
        
        if avg_intra == 0:
            return float('inf')
        
        ratio = avg_inter / avg_intra
        return float(ratio)


def create_pseudo_sts_pairs(job_df: pd.DataFrame, max_pairs_per_label: int = 100) -> List[Tuple[int, int, float]]:
    """
    Create pseudo-STS pairs based on Primary Keywords for evaluation.
    
    Args:
        job_df: DataFrame with job data including Primary Keywords
        max_pairs_per_label: Maximum pairs to sample per label
        
    Returns:
        List of (idx1, idx2, similarity_score) tuples
    """
    pairs = []
    
    # Group by Primary Keyword
    grouped = job_df.groupby('Primary Keyword')
    
    # Create high similarity pairs (same keyword)
    for keyword, group in grouped:
        indices = group.index.tolist()
        
        if len(indices) > 1:
            # Sample pairs within same keyword
            n_pairs = min(max_pairs_per_label, len(indices) * (len(indices) - 1) // 2)
            sampled_pairs = np.random.choice(len(indices), size=(n_pairs, 2), replace=True)
            
            for i, j in sampled_pairs:
                if indices[i] != indices[j]:
                    pairs.append((indices[i], indices[j], 1.0))  # High similarity
    
    # Create medium similarity pairs (related keywords)
    keywords = list(grouped.groups.keys())
    
    # Define related keyword groups (this could be made more sophisticated)
    tech_related = ['Frontend', 'Backend', 'Full Stack', 'Mobile']
    data_related = ['Data Science', 'Machine Learning', 'Data Engineering']
    ops_related = ['DevOps', 'System Administrator', 'Infrastructure']
    
    related_groups = [tech_related, data_related, ops_related]
    
    for group_keywords in related_groups:
        available_keywords = [k for k in group_keywords if k in keywords]
        
        if len(available_keywords) > 1:
            for i, kw1 in enumerate(available_keywords):
                for kw2 in available_keywords[i+1:]:
                    group1_indices = grouped.get_group(kw1).index.tolist()
                    group2_indices = grouped.get_group(kw2).index.tolist()
                    
                    # Sample medium similarity pairs
                    n_pairs = min(20, len(group1_indices) * len(group2_indices))
                    
                    for _ in range(n_pairs):
                        idx1 = np.random.choice(group1_indices)
                        idx2 = np.random.choice(group2_indices)
                        pairs.append((idx1, idx2, 0.5))  # Medium similarity
    
    # Create low similarity pairs (different, unrelated keywords)
    all_keywords = list(keywords)
    for _ in range(min(500, len(job_df) // 10)):  # Sample low similarity pairs
        kw1, kw2 = np.random.choice(all_keywords, 2, replace=False)
        
        # Check if they're not in the same related group
        in_same_group = False
        for related_group in related_groups:
            if kw1 in related_group and kw2 in related_group:
                in_same_group = True
                break
        
        if not in_same_group:
            idx1 = np.random.choice(grouped.get_group(kw1).index.tolist())
            idx2 = np.random.choice(grouped.get_group(kw2).index.tolist())
            pairs.append((idx1, idx2, 0.0))  # Low similarity
    
    return pairs


def run_intrinsic_evaluation(embeddings: np.ndarray, 
                           job_df: pd.DataFrame,
                           labels_column: str = "Primary Keyword") -> Dict[str, Any]:
    """
    Run comprehensive intrinsic evaluation.
    
    Args:
        embeddings: Embedding matrix
        job_df: DataFrame with job data
        labels_column: Column name for labels
        
    Returns:
        Dictionary with all intrinsic metrics
    """
    
    labels = job_df[labels_column].tolist()
    evaluator = IntrinsicEvaluator(embeddings, labels)
    
    print("Computing intrinsic metrics...")
    
    # Create pseudo-STS pairs
    sts_pairs = create_pseudo_sts_pairs(job_df)
    
    # Compute all metrics
    results = {
        "sts_correlation": evaluator.compute_sts_correlation(sts_pairs),
        "intra_cluster_coherence": evaluator.compute_intra_cluster_coherence(),
        "inter_cluster_separation": evaluator.compute_inter_cluster_separation(),
        "neighbor_label_entropy": evaluator.compute_neighbor_label_entropy(),
        "cluster_ratio_metric": evaluator.compute_cluster_ratio_metric()
    }
    
    print("Intrinsic evaluation complete!")
    return results


if __name__ == "__main__":
    # Example usage
    # Load test data and embeddings
    test_df = pd.read_pickle("src/data/processed/test_split.pkl")
    base_embeddings = np.load("src/data/processed/base_embeddings.npy")
    
    # Run evaluation
    results = run_intrinsic_evaluation(base_embeddings, test_df)
    print("Intrinsic Evaluation Results:", results)
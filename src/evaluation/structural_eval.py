"""
Structural analysis and visualization for embedding manifold comparison.
Includes dimensionality reduction and semantic drift detection.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import pdist, squareform
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')


class StructuralAnalyzer:
    """Analyze embedding space structure and transformations."""
    
    def __init__(self, base_embeddings: np.ndarray, finetuned_embeddings: np.ndarray, 
                 job_df: pd.DataFrame, labels_column: str = "Primary Keyword"):
        """
        Args:
            base_embeddings: Base model embeddings
            finetuned_embeddings: Fine-tuned model embeddings
            job_df: DataFrame with job data
            labels_column: Column for color coding
        """
        self.base_embeddings = base_embeddings
        self.finetuned_embeddings = finetuned_embeddings
        self.job_df = job_df.reset_index(drop=True)
        self.labels_column = labels_column
        self.labels = job_df[labels_column].tolist()
        
    def reduce_dimensionality(self, embeddings: np.ndarray, method: str = "umap",
                            n_components: int = 2, **kwargs) -> np.ndarray:
        """
        Reduce embeddings to lower dimensions for visualization.
        
        Args:
            embeddings: High-dimensional embeddings
            method: "pca", "tsne", or "umap"
            n_components: Number of output dimensions
        """
        
        if method == "pca":
            reducer = PCA(n_components=n_components, random_state=42)
        elif method == "tsne":
            reducer = TSNE(n_components=n_components, random_state=42, 
                          perplexity=kwargs.get('perplexity', 30))
        elif method == "umap":
            reducer = umap.UMAP(n_components=n_components, random_state=42,
                              n_neighbors=kwargs.get('n_neighbors', 15),
                              min_dist=kwargs.get('min_dist', 0.1))
        else:
            raise ValueError("method must be 'pca', 'tsne', or 'umap'")
        
        reduced_embeddings = reducer.fit_transform(embeddings)
        return reduced_embeddings
    
    def generate_manifold_comparison(self, sample_size: int = 5000, 
                                   methods: List[str] = ["umap", "tsne", "pca"]) -> Dict[str, Any]:
        """
        Generate manifold visualizations comparing base vs fine-tuned embeddings.
        """
        
        # Sample data if too large
        if len(self.job_df) > sample_size:
            sample_indices = np.random.choice(len(self.job_df), sample_size, replace=False)
            base_sample = self.base_embeddings[sample_indices]
            finetuned_sample = self.finetuned_embeddings[sample_indices]
            df_sample = self.job_df.iloc[sample_indices].reset_index(drop=True)
        else:
            base_sample = self.base_embeddings
            finetuned_sample = self.finetuned_embeddings
            df_sample = self.job_df
        
        visualizations = {}
        
        for method in methods:
            print(f"Generating {method.upper()} visualization...")
            
            # Reduce dimensions
            base_2d = self.reduce_dimensionality(base_sample, method=method)
            finetuned_2d = self.reduce_dimensionality(finetuned_sample, method=method)
            
            # Create comparison plot
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=(f"Base Model ({method.upper()})", f"Fine-tuned Model ({method.upper()})"),
                specs=[[{"type": "scatter"}, {"type": "scatter"}]]
            )
            
            # Base model plot
            for i, label in enumerate(df_sample[self.labels_column].unique()):
                mask = df_sample[self.labels_column] == label
                fig.add_trace(
                    go.Scatter(
                        x=base_2d[mask, 0],
                        y=base_2d[mask, 1],
                        mode='markers',
                        name=f"Base: {label}",
                        marker=dict(size=4, opacity=0.7),
                        showlegend=i < 10  # Limit legend items
                    ),
                    row=1, col=1
                )
            
            # Fine-tuned model plot
            for i, label in enumerate(df_sample[self.labels_column].unique()):
                mask = df_sample[self.labels_column] == label
                fig.add_trace(
                    go.Scatter(
                        x=finetuned_2d[mask, 0],
                        y=finetuned_2d[mask, 1],
                        mode='markers',
                        name=f"Fine-tuned: {label}",
                        marker=dict(size=4, opacity=0.7),
                        showlegend=False  # Avoid legend duplication
                    ),
                    row=1, col=2
                )
            
            fig.update_layout(
                title=f"Embedding Space Comparison - {method.upper()}",
                height=600,
                showlegend=True
            )
            
            visualizations[method] = {
                "figure": fig,
                "base_coordinates": base_2d,
                "finetuned_coordinates": finetuned_2d
            }
        
        return visualizations
    
    def analyze_semantic_drift(self, sample_size: int = 1000) -> Dict[str, Any]:
        """
        Analyze how individual points move in embedding space after fine-tuning.
        """
        
        # Sample for efficiency
        if len(self.job_df) > sample_size:
            sample_indices = np.random.choice(len(self.job_df), sample_size, replace=False)
            base_sample = self.base_embeddings[sample_indices]
            finetuned_sample = self.finetuned_embeddings[sample_indices]
            df_sample = self.job_df.iloc[sample_indices].reset_index(drop=True)
        else:
            base_sample = self.base_embeddings
            finetuned_sample = self.finetuned_embeddings
            df_sample = self.job_df
        
        # Compute movement distances in original space
        movement_distances = []
        for i in range(len(base_sample)):
            distance = np.linalg.norm(finetuned_sample[i] - base_sample[i])
            movement_distances.append(distance)
        
        # Analyze movement by category
        movement_by_category = {}
        for label in df_sample[self.labels_column].unique():
            mask = df_sample[self.labels_column] == label
            category_movements = [movement_distances[i] for i in range(len(mask)) if mask.iloc[i]]
            
            movement_by_category[label] = {
                "mean_movement": float(np.mean(category_movements)),
                "std_movement": float(np.std(category_movements)),
                "count": len(category_movements)
            }
        
        # Compute similarity changes
        base_similarities = cosine_similarity(base_sample)
        finetuned_similarities = cosine_similarity(finetuned_sample)
        
        similarity_changes = finetuned_similarities - base_similarities
        
        # Analyze within-category vs between-category changes
        within_category_changes = []
        between_category_changes = []
        
        for i in range(len(df_sample)):
            for j in range(i + 1, len(df_sample)):
                change = similarity_changes[i, j]
                
                if df_sample.iloc[i][self.labels_column] == df_sample.iloc[j][self.labels_column]:
                    within_category_changes.append(change)
                else:
                    between_category_changes.append(change)
        
        results = {
            "movement_distances": {
                "overall": {
                    "mean": float(np.mean(movement_distances)),
                    "std": float(np.std(movement_distances)),
                    "median": float(np.median(movement_distances))
                },
                "by_category": movement_by_category
            },
            "similarity_changes": {
                "within_category": {
                    "mean": float(np.mean(within_category_changes)) if within_category_changes else 0.0,
                    "std": float(np.std(within_category_changes)) if within_category_changes else 0.0
                },
                "between_category": {
                    "mean": float(np.mean(between_category_changes)) if between_category_changes else 0.0,
                    "std": float(np.std(between_category_changes)) if between_category_changes else 0.0
                }
            }
        }
        
        return results
    
    def detect_over_separation(self, k: int = 20) -> Dict[str, Any]:
        """
        Detect if fine-tuning caused over-separation by analyzing neighborhood changes.
        """
        
        from sklearn.neighbors import NearestNeighbors
        
        # Find k-nearest neighbors in both spaces
        base_nbrs = NearestNeighbors(n_neighbors=k+1, metric='cosine')
        base_nbrs.fit(self.base_embeddings)
        base_distances, base_indices = base_nbrs.kneighbors(self.base_embeddings)
        
        finetuned_nbrs = NearestNeighbors(n_neighbors=k+1, metric='cosine')
        finetuned_nbrs.fit(self.finetuned_embeddings)
        finetuned_distances, finetuned_indices = finetuned_nbrs.kneighbors(self.finetuned_embeddings)
        
        # Analyze neighborhood preservation
        neighborhood_preservation_scores = []
        label_purity_changes = []
        
        for i in range(len(self.base_embeddings)):
            # Get neighbors (excluding self)
            base_neighbors = base_indices[i][1:]
            finetuned_neighbors = finetuned_indices[i][1:]
            
            # Calculate neighborhood preservation (Jaccard similarity)
            intersection = len(set(base_neighbors).intersection(set(finetuned_neighbors)))
            union = len(set(base_neighbors).union(set(finetuned_neighbors)))
            preservation = intersection / union if union > 0 else 0
            neighborhood_preservation_scores.append(preservation)
            
            # Calculate label purity change
            query_label = self.labels[i]
            
            base_neighbor_labels = [self.labels[j] for j in base_neighbors]
            finetuned_neighbor_labels = [self.labels[j] for j in finetuned_neighbors]
            
            base_purity = sum(1 for label in base_neighbor_labels if label == query_label) / len(base_neighbor_labels)
            finetuned_purity = sum(1 for label in finetuned_neighbor_labels if label == query_label) / len(finetuned_neighbor_labels)
            
            purity_change = finetuned_purity - base_purity
            label_purity_changes.append(purity_change)
        
        # Analyze distance changes
        base_avg_distances = np.mean(base_distances[:, 1:], axis=1)  # Exclude self-distance
        finetuned_avg_distances = np.mean(finetuned_distances[:, 1:], axis=1)
        
        distance_changes = finetuned_avg_distances - base_avg_distances
        
        results = {
            "neighborhood_preservation": {
                "mean": float(np.mean(neighborhood_preservation_scores)),
                "std": float(np.std(neighborhood_preservation_scores))
            },
            "label_purity_change": {
                "mean": float(np.mean(label_purity_changes)),
                "std": float(np.std(label_purity_changes))
            },
            "distance_changes": {
                "mean": float(np.mean(distance_changes)),
                "std": float(np.std(distance_changes))
            },
            "over_separation_indicators": {
                "high_purity_increase": float(np.mean([x for x in label_purity_changes if x > 0.2])) if any(x > 0.2 for x in label_purity_changes) else 0.0,
                "low_neighborhood_preservation": float(np.mean([x for x in neighborhood_preservation_scores if x < 0.3])) if any(x < 0.3 for x in neighborhood_preservation_scores) else 0.0
            }
        }
        
        return results


def run_structural_analysis(base_embeddings: np.ndarray, 
                          finetuned_embeddings: np.ndarray,
                          job_df: pd.DataFrame,
                          output_dir: str = "experiments/visualizations") -> Dict[str, Any]:
    """
    Run comprehensive structural analysis.
    
    Args:
        base_embeddings: Base model embeddings
        finetuned_embeddings: Fine-tuned model embeddings
        job_df: DataFrame with job data
        output_dir: Directory to save visualizations
        
    Returns:
        Dictionary with all structural analysis results
    """
    
    analyzer = StructuralAnalyzer(base_embeddings, finetuned_embeddings, job_df)
    
    print("Running structural analysis...")
    
    # Generate manifold visualizations
    print("Generating manifold comparisons...")
    manifold_results = analyzer.generate_manifold_comparison()
    
    # Save visualizations
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    for method, result in manifold_results.items():
        result["figure"].write_html(os.path.join(output_dir, f"manifold_comparison_{method}.html"))
    
    # Analyze semantic drift
    print("Analyzing semantic drift...")
    semantic_drift = analyzer.analyze_semantic_drift()
    
    # Detect over-separation
    print("Detecting over-separation...")
    over_separation = analyzer.detect_over_separation()
    
    results = {
        "manifold_visualizations": {method: {"coordinates_base": result["base_coordinates"].tolist(),
                                           "coordinates_finetuned": result["finetuned_coordinates"].tolist()}
                                  for method, result in manifold_results.items()},
        "semantic_drift_analysis": semantic_drift,
        "over_separation_detection": over_separation
    }
    
    print("Structural analysis complete!")
    return results


if __name__ == "__main__":
    # Example usage
    test_df = pd.read_pickle("src/data/processed/test_split.pkl")
    base_embeddings = np.load("src/data/processed/base_embeddings.npy")
    finetuned_embeddings = np.load("src/data/processed/finetuned_embeddings.npy")
    
    results = run_structural_analysis(base_embeddings, finetuned_embeddings, test_df)
    print("Structural Analysis Results:", list(results.keys()))
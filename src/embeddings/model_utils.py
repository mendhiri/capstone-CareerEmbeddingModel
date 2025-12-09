"""
Model utilities for loading and embedding generation.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd
from typing import List, Union, Optional
import torch
import os


class EmbeddingGenerator:
    """Generate embeddings using base or fine-tuned models."""
    
    def __init__(self, model_path_or_name: str, device: Optional[str] = None):
        self.model_path_or_name = model_path_or_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        
    def load_model(self) -> SentenceTransformer:
        """Load the sentence transformer model."""
        if self.model is None:
            print(f"Loading model from {self.model_path_or_name}")
            self.model = SentenceTransformer(self.model_path_or_name, device=self.device)
            print(f"Model loaded on device: {self.device}")
        return self.model
    
    def encode_texts(self, texts: List[str], 
                    batch_size: int = 32,
                    show_progress: bool = True,
                    normalize_embeddings: bool = True) -> np.ndarray:
        """Encode a list of texts into embeddings."""
        model = self.load_model()
        
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=normalize_embeddings
        )
        
        return embeddings
    
    def encode_job_data(self, job_df: pd.DataFrame,
                       text_columns: List[str] = ["Position", "Long Description"],
                       combine_text: bool = True) -> np.ndarray:
        """Encode job data from DataFrame."""
        
        if combine_text:
            # Combine specified columns
            texts = []
            for _, row in job_df.iterrows():
                combined = " ".join([str(row[col]) for col in text_columns if pd.notna(row[col])])
                texts.append(combined)
        else:
            # Use first column only
            texts = job_df[text_columns[0]].fillna("").tolist()
        
        return self.encode_texts(texts)
    
    def encode_course_data(self, course_df: pd.DataFrame,
                          text_column: str = "course_text") -> np.ndarray:
        """Encode course data from DataFrame."""
        texts = course_df[text_column].fillna("").tolist()
        return self.encode_texts(texts)


def load_base_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> EmbeddingGenerator:
    """Load base model for comparison."""
    return EmbeddingGenerator(model_name)


def load_finetuned_model(model_path: str = "models/finetuned_model") -> EmbeddingGenerator:
    """Load fine-tuned model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Fine-tuned model not found at {model_path}")
    
    return EmbeddingGenerator(model_path)


def generate_embeddings_for_comparison(job_data_path: str,
                                     course_data_path: str,
                                     base_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                                     finetuned_model_path: str = "models/finetuned_model",
                                     output_dir: str = "src/data/processed"):
    """
    Generate embeddings from both base and fine-tuned models for comparison.
    
    Args:
        job_data_path: Path to job data pickle file
        course_data_path: Path to course data pickle file  
        base_model_name: Name of base model
        finetuned_model_path: Path to fine-tuned model
        output_dir: Directory to save embeddings
    """
    
    # Load data
    print("Loading data...")
    job_df = pd.read_pickle(job_data_path)
    course_df = pd.read_pickle(course_data_path)
    
    # Initialize models
    print("Loading models...")
    base_generator = load_base_model(base_model_name)
    
    try:
        finetuned_generator = load_finetuned_model(finetuned_model_path)
        has_finetuned = True
    except FileNotFoundError:
        print(f"Fine-tuned model not found at {finetuned_model_path}. Skipping fine-tuned embeddings.")
        has_finetuned = False
    
    # Generate job embeddings
    print("Generating job embeddings...")
    
    # Base model embeddings
    base_job_embeddings = base_generator.encode_job_data(job_df)
    np.save(os.path.join(output_dir, "base_job_embeddings.npy"), base_job_embeddings)
    print(f"Base job embeddings saved: {base_job_embeddings.shape}")
    
    # Fine-tuned model embeddings
    if has_finetuned:
        finetuned_job_embeddings = finetuned_generator.encode_job_data(job_df)
        np.save(os.path.join(output_dir, "finetuned_job_embeddings.npy"), finetuned_job_embeddings)
        print(f"Fine-tuned job embeddings saved: {finetuned_job_embeddings.shape}")
    
    # Generate course embeddings
    print("Generating course embeddings...")
    
    # Base model embeddings
    base_course_embeddings = base_generator.encode_course_data(course_df)
    np.save(os.path.join(output_dir, "base_course_embeddings.npy"), base_course_embeddings)
    print(f"Base course embeddings saved: {base_course_embeddings.shape}")
    
    # Fine-tuned model embeddings
    if has_finetuned:
        finetuned_course_embeddings = finetuned_generator.encode_course_data(course_df)
        np.save(os.path.join(output_dir, "finetuned_course_embeddings.npy"), finetuned_course_embeddings)
        print(f"Fine-tuned course embeddings saved: {finetuned_course_embeddings.shape}")
    
    print("Embedding generation complete!")


def compute_similarity_matrix(embeddings1: np.ndarray, embeddings2: np.ndarray) -> np.ndarray:
    """Compute cosine similarity matrix between two sets of embeddings."""
    
    # Normalize embeddings
    embeddings1_norm = embeddings1 / np.linalg.norm(embeddings1, axis=1, keepdims=True)
    embeddings2_norm = embeddings2 / np.linalg.norm(embeddings2, axis=1, keepdims=True)
    
    # Compute similarity matrix
    similarity_matrix = np.dot(embeddings1_norm, embeddings2_norm.T)
    
    return similarity_matrix


def find_top_k_similar(query_embedding: np.ndarray, 
                      corpus_embeddings: np.ndarray,
                      k: int = 10) -> np.ndarray:
    """Find top-k most similar embeddings to a query."""
    
    # Normalize embeddings
    query_norm = query_embedding / np.linalg.norm(query_embedding)
    corpus_norm = corpus_embeddings / np.linalg.norm(corpus_embeddings, axis=1, keepdims=True)
    
    # Compute similarities
    similarities = np.dot(corpus_norm, query_norm)
    
    # Get top-k indices
    top_k_indices = np.argsort(similarities)[-k:][::-1]
    
    return top_k_indices, similarities[top_k_indices]


if __name__ == "__main__":
    # Example usage
    generate_embeddings_for_comparison(
        job_data_path="src/data/processed/test_split.pkl",
        course_data_path="src/data/processed/cross_domain_data.pkl"
    )
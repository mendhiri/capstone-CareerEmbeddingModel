"""Dataset utilities for embedding training."""
from datasets import load_dataset, Dataset
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from typing import Tuple, Optional, List
import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split


def load_career_dataset(file_path: str = "src/data/raw/djinni.parquet") -> Dataset:
    """Load career dataset from parquet file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
        
    df = pd.read_parquet(file_path)
    
    # Clean and prepare text data
    df['text'] = df['Position'] + " - " + df['Long Description'].fillna('')
    df['position'] = df['Position'].fillna('')
    df['description'] = df['Long Description'].fillna('')
    
    # Remove very short or very long texts
    df = df[(df['text'].str.len() > 20) & (df['text'].str.len() < 2000)]
    
    # Create dataset with relevant fields
    dataset_dict = {
        'text': df['text'].tolist(),
        'position': df['position'].tolist(), 
        'description': df['description'].tolist(),
        'company': df['Company Name'].fillna('').tolist(),
        'keywords': df['Primary Keyword'].fillna('').tolist(),
    }
    
    return Dataset.from_dict(dataset_dict)


def create_training_pairs(dataset: Dataset, num_pairs: int = 50000) -> Dataset:
    """Create training pairs for unsupervised learning."""
    texts = dataset['text']
    positions = dataset['position']
    
    # Create positive pairs (same position type or similar keywords)
    positive_pairs = []
    negative_pairs = []
    
    # Group by position keywords for positive pairs
    position_groups = {}
    for i, pos in enumerate(positions):
        # Extract key terms from position
        key_terms = set(pos.lower().split()[:3])  # First 3 words as key terms
        key = frozenset(key_terms)
        if key not in position_groups:
            position_groups[key] = []
        position_groups[key].append(i)
    
    # Generate positive pairs within same position groups
    for group_indices in position_groups.values():
        if len(group_indices) > 1:
            for i in range(min(len(group_indices), 10)):  # Max 10 per group
                for j in range(i + 1, min(len(group_indices), 10)):
                    positive_pairs.append({
                        'sentence1': texts[group_indices[i]],
                        'sentence2': texts[group_indices[j]],
                        'label': 1
                    })
    
    # Generate negative pairs from different position groups
    group_list = list(position_groups.values())
    for i in range(min(len(group_list), 100)):
        for j in range(i + 1, min(len(group_list), 100)):
            if len(group_list[i]) > 0 and len(group_list[j]) > 0:
                idx1 = np.random.choice(group_list[i])
                idx2 = np.random.choice(group_list[j])
                negative_pairs.append({
                    'sentence1': texts[idx1],
                    'sentence2': texts[idx2], 
                    'label': 0
                })
    
    # Combine and limit pairs
    all_pairs = positive_pairs + negative_pairs
    if len(all_pairs) > num_pairs:
        selected_pairs = np.random.choice(len(all_pairs), num_pairs, replace=False)
        all_pairs = [all_pairs[i] for i in selected_pairs]
    
    return Dataset.from_list(all_pairs)


def load_nli_dataset(subset_size: Optional[int] = 100_000) -> Tuple[Dataset, Dataset, Dataset]:
    """Load All-NLI dataset for triplet training (fallback option)."""
    dataset = load_dataset("sentence-transformers/all-nli", "triplet")
    
    if subset_size:
        train_dataset = dataset["train"].select(range(min(subset_size, len(dataset["train"]))))
    else:
        train_dataset = dataset["train"]
        
    eval_dataset = dataset["dev"]
    test_dataset = dataset["test"]
    
    return train_dataset, eval_dataset, test_dataset


def create_ir_evaluator(dataset: Dataset, name: str = "career_ir") -> InformationRetrievalEvaluator:
    """Create Information Retrieval evaluator for career data."""
    # Use first 100 texts from dataset for evaluation
    texts = dataset['text'][:100] 
    
    # For career data, create queries and corpus from the same texts
    # This evaluates how well similar job descriptions can be retrieved
    queries = {f"q{i}": text for i, text in enumerate(texts[:50])}
    corpus = {f"d{i}": text for i, text in enumerate(texts)}
    
    # Create simple relevance mapping where each query is relevant to itself
    relevant_docs = {f"q{i}": {f"d{i}"} for i in range(50)}
    
    return InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus, 
        relevant_docs=relevant_docs,
        name=name
    )


def prepare_unsupervised_data(data_path: str = "src/data/raw/djinni.parquet") -> Tuple[Dataset, Dataset]:
    """Prepare unsupervised training data from career dataset."""
    print("Loading career dataset...")
    career_data = load_career_dataset(data_path)
    print(f"Loaded {len(career_data)} career records")
    
    print("Creating training pairs...")
    pairs_data = create_training_pairs(career_data, num_pairs=10000)
    print(f"Created {len(pairs_data)} training pairs")
    
    # Split into train/eval
    train_size = int(0.8 * len(pairs_data))
    train_data = pairs_data.select(range(train_size))
    eval_data = pairs_data.select(range(train_size, len(pairs_data)))
    
    return train_data, eval_data


def get_dataset_info(dataset: Dataset) -> dict:
    """Get dataset information for logging."""
    return {
        "num_examples": len(dataset),
        "features": list(dataset.features.keys()),
        "num_features": len(dataset.features)
    }


def prepare_unsupervised_data(dataset: Dataset, shuffle: bool = True) -> Tuple[Dataset, Dataset]:
    """
    Prepare data for unsupervised SimCSE-style training.
    
    Args:
        dataset: Career dataset with 'text' column
        shuffle: Whether to shuffle the data
        
    Returns:
        Tuple of (train_dataset, eval_dataset)
    """
    
    texts = dataset['text']
    
    if shuffle:
        indices = np.random.permutation(len(texts))
        texts = [texts[i] for i in indices]
    
    # Split 90/10 for train/eval
    split_idx = int(0.9 * len(texts))
    train_texts = texts[:split_idx]
    eval_texts = texts[split_idx:]
    
    # Create datasets - for unsupervised learning, we only need the texts
    # The model will apply different dropout to the same text for contrastive learning
    train_dataset = Dataset.from_dict({'texts': train_texts})
    eval_dataset = Dataset.from_dict({'texts': eval_texts})
    
    return train_dataset, eval_dataset


def create_simcse_pairs(texts: List[str], include_hard_negatives: bool = True) -> Dataset:
    """
    Create training pairs for SimCSE-style contrastive learning.
    
    Key insight: Instead of manual pair generation, we use the same text twice
    and let dropout create the positive pairs automatically.
    
    Args:
        texts: List of input texts
        include_hard_negatives: Whether to include hard negative examples
        
    Returns:
        Dataset suitable for contrastive learning
    """
    
    # For SimCSE, we create input pairs where each text appears with itself
    # The SentenceTransformer will apply different dropout masks, creating
    # positive pairs automatically
    
    pairs = []
    
    for text in texts:
        pairs.append({
            'texts': [text, text]  # Same text twice - different dropout will be applied
        })
        
    # Add some hard negatives if requested
    if include_hard_negatives and len(texts) > 1:
        # Sample random pairs as hard negatives
        num_hard_negatives = min(len(texts) // 4, 1000)
        for _ in range(num_hard_negatives):
            idx1, idx2 = np.random.choice(len(texts), 2, replace=False)
            pairs.append({
                'texts': [texts[idx1], texts[idx2]]  # Different texts as negatives
            })
    
    return Dataset.from_list(pairs)
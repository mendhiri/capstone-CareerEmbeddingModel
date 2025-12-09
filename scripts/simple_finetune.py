#!/usr/bin/env python
"""
Standalone fine-tuning script for career embeddings.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from sentence_transformers import SentenceTransformer, InputExample
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader
import argparse


def create_simple_training_examples(df, max_examples=1000):
    """Create simple contrastive training examples."""
    examples = []
    
    # Positive pairs: Position + Description from same job
    for i, row in df.head(max_examples//2).iterrows():
        position = str(row.get('Position', '')).strip()
        description = str(row.get('Long Description', '')).strip()
        
        if position and description and len(position) > 3 and len(description) > 20:
            examples.append(InputExample(texts=[position, description]))
    
    # Additional pairs: same category jobs
    if 'Primary Keyword' in df.columns:
        grouped = df.groupby('Primary Keyword')
        for keyword, group in grouped:
            if len(group) >= 2:
                sample_size = min(5, len(group))
                sample_group = group.sample(sample_size)
                descriptions = sample_group['Long Description'].tolist()
                
                for i in range(len(descriptions)):
                    for j in range(i+1, len(descriptions)):
                        if len(examples) < max_examples:
                            desc1 = str(descriptions[i]).strip()
                            desc2 = str(descriptions[j]).strip()
                            if len(desc1) > 20 and len(desc2) > 20:
                                examples.append(InputExample(texts=[desc1, desc2]))
    
    print(f"Created {len(examples)} training examples")
    return examples


def simple_finetune(data_file, output_dir="models/simple-career-embedding", 
                   epochs=2, batch_size=16, temperature=0.05):
    """
    Simple fine-tuning function.
    """
    print("="*50)
    print("SIMPLE CAREER EMBEDDING FINE-TUNING")
    print("="*50)
    
    # Load data
    print(f"Loading data from {data_file}")
    if data_file.endswith('.parquet'):
        df = pd.read_parquet(data_file)
    elif data_file.endswith('.pkl'):
        df = pd.read_pickle(data_file)
    elif data_file.endswith('.csv'):
        df = pd.read_csv(data_file)
    else:
        raise ValueError("Unsupported file format. Use .parquet, .pkl, or .csv")
    
    print(f"Loaded {len(df)} records")
    print(f"Columns: {list(df.columns)}")
    
    # Sample data for quick training
    if len(df) > 5000:
        print("Sampling 5000 records for quick training...")
        df = df.sample(5000)
    
    # Load base model
    print("\\nLoading base model...")
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    
    # Create training examples
    print("\\nCreating training examples...")
    train_examples = create_simple_training_examples(df, max_examples=1000)
    
    if len(train_examples) == 0:
        print("No valid training examples created. Check your data format.")
        return None
    
    # Create DataLoader
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
    
    # Setup loss with temperature
    train_loss = MultipleNegativesRankingLoss(model, scale=1.0/temperature)
    
    # Create simple evaluation
    eval_examples = train_examples[:50]  # Use first 50 for evaluation
    evaluator = EmbeddingSimilarityEvaluator.from_input_examples(eval_examples, name='simple_eval')
    
    print(f"\\nStarting training...")
    print(f"  • Epochs: {epochs}")
    print(f"  • Batch size: {batch_size}")
    print(f"  • Temperature: {temperature}")
    print(f"  • Training examples: {len(train_examples)}")
    
    # Train
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        evaluator=evaluator,
        evaluation_steps=100,
        warmup_steps=10,
        output_path=output_dir,
        save_best_model=True
    )
    
    print(f"\\nTraining completed!")
    print(f"Model saved to: {output_dir}")
    
    return model


def test_embeddings(model, test_texts):
    """Test the model with some sample texts."""
    print("\\nTesting embeddings...")
    
    embeddings = model.encode(test_texts)
    print(f"Generated embeddings shape: {embeddings.shape}")
    
    # Test similarity
    if len(embeddings) >= 2:
        from sklearn.metrics.pairwise import cosine_similarity
        sim_matrix = cosine_similarity(embeddings)
        print("\\nSimilarity matrix (first 3x3):")
        print(sim_matrix[:3, :3])
    
    return embeddings


def main():
    parser = argparse.ArgumentParser(description="Simple fine-tuning for career embeddings")
    parser.add_argument("--data", required=True, help="Path to data file (.parquet, .pkl, .csv)")
    parser.add_argument("--output", default="models/simple-career-embedding", help="Output directory")
    parser.add_argument("--epochs", type=int, default=2, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--temperature", type=float, default=0.05, help="Temperature for contrastive loss")
    parser.add_argument("--test", action="store_true", help="Test the trained model")
    
    args = parser.parse_args()
    
    # Check if data file exists
    if not os.path.exists(args.data):
        print(f"Data file not found: {args.data}")
        return 1
    
    try:
        # Fine-tune model
        model = simple_finetune(
            data_file=args.data,
            output_dir=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            temperature=args.temperature
        )
        
        if model is None:
            return 1
        
        # Test if requested
        if args.test:
            test_texts = [
                "Python Developer",
                "Software Engineer with Python experience",
                "Data Scientist",
                "Machine Learning Engineer",
                "Web Developer"
            ]
            test_embeddings(model, test_texts)
        
        print("\\n✅ Fine-tuning completed successfully!")
        return 0
        
    except Exception as e:
        print(f"\\n❌ Fine-tuning failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
#!/usr/bin/env python3
"""Main script for embedding model training."""

import argparse
import os
from pathlib import Path

from src.embeddings.dataset import load_nli_dataset, prepare_unsupervised_data
from src.embeddings.train import train_embedding_model, train_embedding_model_unsupervised, EmbeddingTrainingConfig
from src.utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(description="Train embedding model")
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2", 
                       help="Base model name from HuggingFace")
    parser.add_argument("--data-path", default="src/data/raw/djinni.parquet",
                       help="Path to dataset file (parquet for unsupervised, CSV for supervised)")
    parser.add_argument("--output-dir", default="models/career-embedding",
                       help="Output directory for trained model")
    parser.add_argument("--epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                       help="Training batch size")
    parser.add_argument("--learning-rate", type=float, default=2e-5,
                       help="Learning rate")
    parser.add_argument("--loss-type", default="multiple_negatives_ranking",
                       choices=["multiple_negatives_ranking", "cosine_similarity"],
                       help="Loss function type")
    parser.add_argument("--experiment-name", default="career-embedding-unsupervised",
                       help="MLflow experiment name")
    parser.add_argument("--run-name", default=None,
                       help="MLflow run name")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--unsupervised", action="store_true", default=True,
                       help="Use unsupervised learning on career data")
    parser.add_argument("--supervised", action="store_true", default=False,
                       help="Use supervised learning with labeled pairs")
    parser.add_argument("--subset-size", type=int, default=100_000,
                       help="Subset size for training data (for supervised mode)")
    parser.add_argument("--expand-tokenizer", action="store_true", default=True,
                       help="Expand tokenizer vocabulary with career terms")
    parser.add_argument("--build-vector-db", action="store_true", default=True,
                       help="Build vector database after training")
    parser.add_argument("--skip-tokenizer", action="store_true", default=False,
                       help="Skip tokenizer expansion")
    parser.add_argument("--skip-vector-db", action="store_true", default=False,
                       help="Skip vector database building")
    
    args = parser.parse_args()
    
    # Set mode based on flags
    if args.supervised:
        args.unsupervised = False
    
    # Handle pipeline flags
    if args.skip_tokenizer:
        args.expand_tokenizer = False
    if args.skip_vector_db:
        args.build_vector_db = False
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"Training mode: {'Unsupervised' if args.unsupervised else 'Supervised'}")
    
    if args.unsupervised:
        # Unsupervised training on career data
        print(f"Loading career dataset from: {args.data_path}")
        if not os.path.exists(args.data_path):
            print(f"Error: Dataset file not found: {args.data_path}")
            return
            
        print("Starting complete career embedding pipeline...")
        model = train_embedding_model_unsupervised(
            data_path=args.data_path,
            model_name=args.model_name,
            output_dir=args.output_dir,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            loss_type=args.loss_type,
            experiment_name=args.experiment_name,
            run_name=args.run_name,
            expand_tokenizer=args.expand_tokenizer,
            build_vector_db=args.build_vector_db
        )
    else:
        # Supervised training with labeled pairs
        print("Loading supervised dataset...")
        if args.data_path.endswith('.csv'):
            from src.embeddings.dataset import load_custom_pairs
            dataset = load_custom_pairs(args.data_path)
            # Split into train/eval
            train_size = int(0.8 * len(dataset))
            train_dataset = dataset.select(range(train_size))
            eval_dataset = dataset.select(range(train_size, len(dataset)))
        else:
            print("Loading All-NLI dataset...")
            train_dataset, eval_dataset, _ = load_nli_dataset(args.subset_size)
        
        print(f"Train dataset size: {len(train_dataset)}")
        print(f"Eval dataset size: {len(eval_dataset)}")
        
        print("Starting supervised training...")
        model = train_embedding_model(
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            model_name=args.model_name,
            output_dir=args.output_dir,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            loss_type=args.loss_type,
            experiment_name=args.experiment_name,
            run_name=args.run_name
        )
    
    print("Training completed!")
    print(f"Model saved to: {args.output_dir}")
    print(f"To load the model: SentenceTransformer('{args.output_dir}')")
    print("To view MLflow experiments: mlflow ui")


if __name__ == "__main__":
    main()
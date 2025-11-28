#!/usr/bin/env python3
"""
SimCSE Career Embedding Training Script

Based on working simple_simcse_train.py with proven 10.29% improvement.
Uses dropout-based data augmentation and temperature-scaled contrastive loss.
"""

import argparse
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

import torch
import numpy as np
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import MultipleNegativesRankingLoss
from datasets import Dataset
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

from src.embeddings.dataset import load_career_dataset
from src.utils.mlflow import setup_mlflow, log_params, log_metrics


def extract_job_category(text):
    """Extract job category using improved MECE (Mutually Exclusive, Collectively Exhaustive) categorization."""
    text_lower = str(text).lower()
    
    # Improved MECE categories with better coverage
    # Order matters - more specific patterns first
    categories = {
        # Specific programming languages/frameworks (check first for specificity)
        'java_ecosystem': ['java engineer', 'java developer', 'scala developer', 'scala engineer', 'spring', 'hibernate'],
        'cpp_ecosystem': ['c++', 'c/c++', 'cpp', 'c++ engineer', 'c++ developer'],
        'golang': ['golang', 'go developer', 'go engineer'],
        'dotnet': ['.net', 'c#', 'asp.net', 'dotnet'],
        
        # Web specialized roles
        'web_specialized': ['web analyst', 'web ui', 'mern stack', 'mean stack', 'lamp stack', 'pixijs'],
        
        # Core development categories
        'frontend': ['frontend', 'front-end', 'front end', 'react', 'vue', 'angular', 'javascript', 'typescript'],
        'backend': ['backend', 'back-end', 'back end', 'python developer', 'node', 'api developer', 'server'],
        'fullstack': ['full stack', 'fullstack', 'full-stack'],
        'mobile': ['android', 'ios', 'mobile', 'flutter', 'react native', 'swift', 'kotlin'],
        
        # Infrastructure & Operations
        'devops': ['devops', 'infrastructure', 'kubernetes', 'docker', 'aws', 'cloud', 'system reliability'],
        'database': ['database', 'db engineer', 'sql', 'bi developer', 'dba', 'database administrator'],
        'architecture': ['architect', 'solutions architect', 'system architect', 'software architect', 'enterprise architect'],
        
        # Quality & Testing
        'qa': ['qa', 'quality assurance', 'test', 'automation qa', 'manual qa', 'aqa'],
        
        # Data & Analytics
        'data': ['data scientist', 'data analyst', 'data engineer', 'machine learning', 'ml engineer', 'analytics', 'big data'],
        
        # Design & UX
        'design': ['ui/ux', 'designer', 'design', 'graphic designer', 'ux designer', 'ui designer'],
        
        # Management & Leadership
        'management': ['project manager', 'product manager', 'team lead', 'head of', 'director', 'cto', 'ceo', 'delivery manager', 'product owner'],
        
        # Business & Analysis
        'business': ['business analyst', 'business development', 'account manager', 'sales', 'analyst relations', 'finance specialist', 'finance analyst'],
        
        # Marketing & Growth
        'marketing': ['marketing', 'seo specialist', 'ppc manager', 'seo', 'digital marketing', 'content marketing', 'lead generator'],
        
        # HR & Recruiting
        'hr_recruiting': ['hr', 'recruiter', 'recruiting', 'human resources', 'hr generalist', 'hr brand'],
        
        # Security
        'security': ['security', 'cybersecurity', 'penetration test', 'information security'],
        
        # Gaming
        'game': ['game developer', 'unity', 'unreal', 'game designer'],
        
        # Content & Writing
        'content': ['content writer', 'technical writer', 'content', 'copywriter'],
        
        # Other Technical Support
        'other_tech': ['system administrator', 'network', 'support', 'it researcher']
    }
    
    # Find first matching category (order ensures MECE property)
    for category, keywords in categories.items():
        if any(keyword in text_lower for keyword in keywords):
            return category
    
    return 'other'


def create_mece_simcse_dataset(texts, categories, positive_ratio=0.4, max_pairs_per_category=5000):
    """Create SimCSE dataset with MECE category-aware positive pairs using full dataset."""
    print(f"Creating dataset from {len(texts)} total texts")
    
    # Group texts by MECE category
    category_groups = {}
    for text, category in zip(texts, categories):
        if category not in category_groups:
            category_groups[category] = []
        category_groups[category].append(text)
    
    # Print category distribution
    category_stats = {cat: len(texts) for cat, texts in category_groups.items()}
    print("Category distribution:")
    for cat, count in sorted(category_stats.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / len(texts)) * 100
        print(f"  {cat}: {count} ({percentage:.1f}%)")
    
    sentence1 = []
    sentence2 = []
    
    # Generate category-based positive pairs
    for category, cat_texts in category_groups.items():
        if len(cat_texts) >= 2:  # Need at least 2 texts for pairs
            # Determine pairs for this category based on its size
            category_pairs = min(max_pairs_per_category, int(len(cat_texts) * positive_ratio))
            
            for _ in range(category_pairs):
                # Select two different texts from same category
                if len(cat_texts) >= 2:
                    idx1, idx2 = np.random.choice(len(cat_texts), 2, replace=False)
                    sentence1.append(cat_texts[idx1])
                    sentence2.append(cat_texts[idx2])
    
    # Generate dropout-based pairs (same text with different dropout)
    num_dropout_pairs = len(sentence1)  # Match the number of positive pairs
    
    for _ in range(num_dropout_pairs):
        text = texts[np.random.choice(len(texts))]
        sentence1.append(text)
        sentence2.append(text)  # Same text, different dropout during training
    
    print(f"Generated {len(sentence1)} training pairs ({len(sentence1)//2} positive + {len(sentence1)//2} dropout)")
    
    return Dataset.from_dict({
        'sentence1': sentence1,
        'sentence2': sentence2
    })


def main():
    parser = argparse.ArgumentParser(description="Train career embeddings using SimCSE methodology")
    parser.add_argument("--data-path", default="src/data/raw/djinni.parquet")
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--output-dir", default="models/career-embedding-simcse")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--positive-ratio", type=float, default=0.4)
    parser.add_argument("--max-pairs-per-category", type=int, default=5000)
    parser.add_argument("--experiment-name", default="career-embedding-simcse")
    parser.add_argument("--run-name", default=None)
    
    args = parser.parse_args()
    
    print("SimCSE Career Embedding Training")
    print("=" * 50)
    print(f"Data: {args.data_path}")
    print(f"Base model: {args.model_name}")
    print(f"Temperature: {args.temperature}")
    print(f"Positive ratio: {args.positive_ratio}")
    print("=" * 50)
    
    # Setup MLflow
    setup_mlflow(args.experiment_name)
    
    with mlflow.start_run(run_name=args.run_name):
        try:
            # Load full dataset
            print("Loading career dataset...")
            career_data = load_career_dataset(args.data_path)
            texts = career_data['text']
            print(f"Loaded {len(texts)} career records")
            
            # Extract MECE job categories
            print("Extracting MECE job categories...")
            categories = [extract_job_category(text) for text in texts]
            category_counts = pd.Series(categories).value_counts()
            print(f"Categories found: {dict(category_counts.head(10))}")
            
            # Create MECE SimCSE dataset with full data
            print("Creating MECE SimCSE dataset with category-aware pairs...")
            train_dataset = create_mece_simcse_dataset(texts, categories, args.positive_ratio, args.max_pairs_per_category)
            
            # Create smaller eval dataset
            eval_indices = np.random.choice(len(texts), min(5000, len(texts) // 20), replace=False)
            eval_texts = [texts[i] for i in eval_indices]
            eval_categories = [categories[i] for i in eval_indices]
            eval_dataset = create_mece_simcse_dataset(eval_texts, eval_categories, args.positive_ratio, 500)
            print(f"Created evaluation dataset with {len(eval_dataset)} pairs")
            
            # Create model
            print("Creating model...")
            model = SentenceTransformer(args.model_name)
            
            if torch.cuda.is_available():
                print("Moving to GPU...")
                model = model.cuda()
            
            # Create loss with temperature scaling
            scale = 1.0 / args.temperature
            loss = MultipleNegativesRankingLoss(model, scale=scale)
            print(f"Created loss with scale={scale} (temperature={args.temperature})")
            
            # Training arguments
            training_args = SentenceTransformerTrainingArguments(
                output_dir=args.output_dir,
                num_train_epochs=args.epochs,
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                warmup_ratio=0.06,
                fp16=torch.cuda.is_available(),
                eval_strategy="steps",
                eval_steps=100,
                save_strategy="steps", 
                save_steps=100,
                logging_steps=20,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                dataloader_drop_last=True,
                remove_unused_columns=False,
            )
            
            # Log parameters
            log_params({
                "model_name": args.model_name,
                "total_texts": len(texts),
                "training_pairs": len(train_dataset),
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "temperature": args.temperature,
                "positive_ratio": args.positive_ratio,
                "max_pairs_per_category": args.max_pairs_per_category,
                "scale": scale,
                "training_approach": "mece_category_aware_simcse",
                "num_categories": len(category_counts)
            })
            
            # Create trainer and train
            print("Starting training...")
            trainer = SentenceTransformerTrainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                loss=loss,
            )
            
            trainer.train()
            
            # Save model
            print(f"Saving model to {args.output_dir}")
            model.save(args.output_dir)
            
            # Log final metrics
            log_metrics({
                "final_eval_loss": trainer.state.log_history[-1].get("eval_loss", 0),
                "training_completed": 1
            })
            
            print("Training completed successfully!")
            print(f"Model saved to: {args.output_dir}")
            print(f"View results: mlflow ui")
            
        except Exception as e:
            print(f"Training failed: {e}")
            log_metrics({"training_failed": 1, "error": str(e)})
            raise


if __name__ == "__main__":
    main()
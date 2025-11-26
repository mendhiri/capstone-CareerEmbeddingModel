#!/usr/bin/env python3
"""
Simple SimCSE training script that focuses on the core methodology
without complex configurations that might cause issues.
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

from src.embeddings.dataset import load_career_dataset
from src.utils.mlflow import setup_mlflow, log_params, log_metrics


def create_simple_simcse_dataset(texts, num_samples=10000):
    """Create simple dataset for SimCSE training."""
    
    # Sample texts
    if len(texts) > num_samples:
        indices = np.random.choice(len(texts), num_samples, replace=False)
        texts = [texts[i] for i in indices]
    
    # For SimCSE: each text paired with itself (dropout will create difference)
    return Dataset.from_dict({
        'sentence1': texts,
        'sentence2': texts  # Same sentences - dropout creates positive pairs
    })


def main():
    parser = argparse.ArgumentParser(description="Simple SimCSE training")
    parser.add_argument("--data-path", default="src/data/raw/djinni.parquet")
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--output-dir", default="models/career-embedding-simcse-simple")
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    
    args = parser.parse_args()
    
    print("🚀 Simple SimCSE Training")
    print(f"📊 Data: {args.data_path}")
    print(f"🎯 Temperature: {args.temperature}")
    print(f"📈 Samples: {args.num_samples}")
    
    # Check virtual environment
    if '.venv' not in sys.executable:
        print("⚠️  Warning: Virtual environment may not be activated")
    
    try:
        # Setup MLflow
        setup_mlflow("simple-simcse-test")
        
        with mlflow.start_run(run_name="simple-simcse"):
            # Load data
            print("📊 Loading career dataset...")
            career_data = load_career_dataset(args.data_path)
            texts = career_data['text']
            print(f"Loaded {len(texts)} career texts")
            
            # Create dataset
            print("🔄 Creating SimCSE dataset...")
            train_dataset = create_simple_simcse_dataset(texts, args.num_samples)
            eval_dataset = create_simple_simcse_dataset(texts, args.num_samples // 5)
            print(f"Created {len(train_dataset)} training pairs")
            print(f"Created {len(eval_dataset)} eval pairs")
            
            # Create model
            print("🤖 Creating model...")
            model = SentenceTransformer(args.model_name)
            
            if torch.cuda.is_available():
                print("📱 Moving to GPU...")
                model = model.cuda()
            
            # Create loss with temperature scaling
            scale = 1.0 / args.temperature  # Convert temperature to scale
            loss = MultipleNegativesRankingLoss(model, scale=scale)
            print(f"🎯 Created loss with scale={scale} (temperature={args.temperature})")
            
            # Training arguments
            training_args = SentenceTransformerTrainingArguments(
                output_dir=args.output_dir,
                num_train_epochs=args.epochs,
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                warmup_ratio=0.06,  # SimCSE uses 6% warmup
                fp16=torch.cuda.is_available(),
                eval_strategy="steps",
                eval_steps=50,
                save_strategy="steps", 
                save_steps=50,
                logging_steps=10,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                dataloader_drop_last=True,  # Important for contrastive learning
                remove_unused_columns=False,
            )
            
            # Log parameters
            log_params({
                "model_name": args.model_name,
                "num_samples": args.num_samples,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "temperature": args.temperature,
                "scale": scale,
                "training_method": "Simple_SimCSE",
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            })
            
            # Create trainer
            print("🏋️ Creating trainer...")
            trainer = SentenceTransformerTrainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                loss=loss,
            )
            
            # Train
            print("🚀 Starting training...")
            trainer.train()
            
            # Save
            print("💾 Saving model...")
            trainer.save_model()
            
            # Final evaluation
            print("📊 Final evaluation...")
            eval_results = trainer.evaluate()
            log_metrics(eval_results)
            
            print(f"✅ Training completed!")
            print(f"📁 Model saved to: {args.output_dir}")
            print(f"📊 Final eval loss: {eval_results.get('eval_loss', 'N/A')}")
            
            return True
            
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 SimCSE training completed successfully!")
        print("💡 Next: Compare with original model using create_analysis_report.py")
    else:
        print("\n😞 Training failed. Check error messages above.")
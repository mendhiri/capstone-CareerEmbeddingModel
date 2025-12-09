#!/usr/bin/env python
"""
Simple fine-tuning script for testing the contrastive training implementation.
"""

import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.embeddings.dataset import prepare_research_data
from src.embeddings.train_contrastive import train_contrastive_model
from src.embeddings.model_utils import generate_embeddings_for_comparison


def main():
    """Run simple fine-tuning test."""
    parser = argparse.ArgumentParser(description="Test fine-tuning implementation")
    
    parser.add_argument("--data-dir", default="src/data", help="Data directory")
    parser.add_argument("--models-dir", default="models", help="Models directory") 
    parser.add_argument("--temperature", type=float, default=0.05, help="Temperature for contrastive loss")
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs for testing")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--force", action="store_true", help="Force regenerate everything")
    
    args = parser.parse_args()
    
    print("="*60)
    print("FINE-TUNING IMPLEMENTATION TEST")
    print("="*60)
    
    # Paths
    djinni_path = os.path.join(args.data_dir, "raw/djinni.parquet")
    course_path = os.path.join(args.data_dir, "raw/ipb_mk.csv")
    processed_dir = os.path.join(args.data_dir, "processed")
    
    train_path = os.path.join(processed_dir, "train_split.pkl")
    val_path = os.path.join(processed_dir, "val_split.pkl")
    test_path = os.path.join(processed_dir, "test_split.pkl")
    
    finetuned_model_path = os.path.join(args.models_dir, "career-embedding-test")
    
    # Step 1: Prepare data
    print("\\nSTEP 1: Data Preparation")
    print("-" * 40)
    
    try:
        prepare_research_data(
            djinni_path=djinni_path,
            course_path=course_path,
            force_regenerate=args.force
        )
        print("✓ Data preparation completed")
    except Exception as e:
        print(f"✗ Data preparation failed: {e}")
        return 1
    
    # Step 2: Check if data files exist
    print("\\nSTEP 2: Data Validation")
    print("-" * 40)
    
    required_files = [train_path, val_path, test_path]
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} - NOT FOUND")
            return 1
    
    # Step 3: Train model
    print("\\nSTEP 3: Model Training")
    print("-" * 40)
    
    try:
        print(f"Training with temperature={args.temperature}, epochs={args.epochs}")
        
        model = train_contrastive_model(
            train_data_path=train_path,
            val_data_path=val_path,
            temperature=args.temperature,
            batch_size=args.batch_size,
            epochs=args.epochs,
            output_dir=finetuned_model_path
        )
        
        print("✓ Model training completed")
        print(f"✓ Model saved to {finetuned_model_path}")
        
    except Exception as e:
        print(f"✗ Model training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Step 4: Generate embeddings for comparison
    print("\\nSTEP 4: Embedding Generation")
    print("-" * 40)
    
    try:
        generate_embeddings_for_comparison(
            job_data_path=test_path,
            course_data_path=os.path.join(processed_dir, "cross_domain_data.pkl"),
            finetuned_model_path=finetuned_model_path,
            output_dir=processed_dir
        )
        
        print("✓ Embedding generation completed")
        
    except Exception as e:
        print(f"✗ Embedding generation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    print("\\n" + "="*60)
    print("🎉 FINE-TUNING TEST COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"\\nTrained model location: {finetuned_model_path}")
    print("\\nGenerated embeddings:")
    print(f"  • Base job embeddings: {processed_dir}/base_job_embeddings.npy")
    print(f"  • Fine-tuned job embeddings: {processed_dir}/finetuned_job_embeddings.npy")
    print(f"  • Base course embeddings: {processed_dir}/base_course_embeddings.npy")
    print(f"  • Fine-tuned course embeddings: {processed_dir}/finetuned_course_embeddings.npy")
    
    return 0


if __name__ == "__main__":
    exit(main())
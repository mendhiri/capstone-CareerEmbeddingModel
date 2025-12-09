#!/usr/bin/env python
"""
Quick validation script to test fine-tuning implementation.
"""

import os
import sys
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from sentence_transformers import SentenceTransformer


def quick_validation():
    """Quick validation of fine-tuning setup."""
    
    print("="*50)
    print("FINE-TUNING VALIDATION")
    print("="*50)
    
    # Check if we can import required modules
    try:
        from src.embeddings.train_contrastive import ContrastiveTrainer
        print("✓ ContrastiveTrainer import successful")
    except Exception as e:
        print(f"✗ ContrastiveTrainer import failed: {e}")
        return False
    
    try:
        from src.embeddings.model_utils import EmbeddingGenerator
        print("✓ EmbeddingGenerator import successful")
    except Exception as e:
        print(f"✗ EmbeddingGenerator import failed: {e}")
        return False
    
    # Test base model loading
    try:
        print("\\nTesting base model loading...")
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        print(f"✓ Base model loaded successfully")
        print(f"  • Model device: {model.device}")
        print(f"  • Max sequence length: {model.max_seq_length}")
    except Exception as e:
        print(f"✗ Base model loading failed: {e}")
        return False
    
    # Test embedding generation
    try:
        print("\\nTesting embedding generation...")
        test_texts = [
            "Python Developer position",
            "Software Engineer role",
            "Data Science position"
        ]
        embeddings = model.encode(test_texts)
        print(f"✓ Embedding generation successful")
        print(f"  • Embeddings shape: {embeddings.shape}")
        print(f"  • Embedding dtype: {embeddings.dtype}")
    except Exception as e:
        print(f"✗ Embedding generation failed: {e}")
        return False
    
    # Test data creation for training
    try:
        print("\\nTesting training data creation...")
        from sentence_transformers import InputExample
        
        examples = [
            InputExample(texts=["Python Developer", "Experienced Python developer for web applications"]),
            InputExample(texts=["Data Scientist", "Data science role with machine learning focus"]),
            InputExample(texts=["Software Engineer", "Backend software engineer position"])
        ]
        
        print(f"✓ Training examples created: {len(examples)}")
        print(f"  • Example format: {examples[0].texts}")
    except Exception as e:
        print(f"✗ Training example creation failed: {e}")
        return False
    
    # Test loss function
    try:
        print("\\nTesting loss function setup...")
        from sentence_transformers.losses import MultipleNegativesRankingLoss
        
        loss = MultipleNegativesRankingLoss(model, scale=1.0/0.05)
        print("✓ Loss function setup successful")
        print(f"  • Loss type: {type(loss).__name__}")
    except Exception as e:
        print(f"✗ Loss function setup failed: {e}")
        return False
    
    print("\\n" + "="*50)
    print("🎉 ALL VALIDATIONS PASSED!")
    print("="*50)
    print("\\nYour fine-tuning setup is ready to use!")
    print("\\nNext steps:")
    print("1. Prepare your data (run data preparation script)")
    print("2. Run fine-tuning:")
    print("   python scripts/simple_finetune.py --data your_data.parquet")
    print("3. Or run the complete experiment:")
    print("   python scripts/run_main_experiment.py")
    
    return True


def check_data_files():
    """Check if data files exist."""
    print("\\n" + "="*50)
    print("DATA FILES CHECK")
    print("="*50)
    
    data_files = [
        "src/data/raw/djinni.parquet",
        "src/data/raw/ipb_mk.csv",
        "src/data/processed/train_split.pkl",
        "src/data/processed/val_split.pkl",
        "src/data/processed/test_split.pkl"
    ]
    
    for file_path in data_files:
        if os.path.exists(file_path):
            file_size = os.path.getsize(file_path) / (1024*1024)  # MB
            print(f"✓ {file_path} ({file_size:.1f} MB)")
        else:
            print(f"✗ {file_path} - NOT FOUND")
    
    # Check if we have the main data file
    djinni_path = "src/data/raw/djinni.parquet"
    if os.path.exists(djinni_path):
        try:
            df = pd.read_parquet(djinni_path)
            print(f"\\n📊 Djinni Dataset Info:")
            print(f"  • Records: {len(df):,}")
            print(f"  • Columns: {list(df.columns)}")
            
            if 'Primary Keyword' in df.columns:
                keywords = df['Primary Keyword'].nunique()
                print(f"  • Unique categories: {keywords}")
            
            return True
        except Exception as e:
            print(f"✗ Failed to read djinni.parquet: {e}")
            return False
    else:
        print(f"\\n⚠️  Main dataset not found: {djinni_path}")
        print("You need to download/prepare the Djinni dataset first.")
        return False


if __name__ == "__main__":
    
    # Run validation
    validation_passed = quick_validation()
    
    # Check data files
    data_available = check_data_files()
    
    print("\\n" + "="*50)
    print("FINAL STATUS")
    print("="*50)
    
    if validation_passed and data_available:
        print("🟢 READY TO FINE-TUNE!")
        print("\\nRun this to start fine-tuning:")
        print("python scripts/simple_finetune.py --data src/data/raw/djinni.parquet --epochs 1")
        exit(0)
    elif validation_passed:
        print("🟡 SETUP OK, BUT MISSING DATA")
        print("\\nPlease prepare your data first, then run fine-tuning.")
        exit(1)
    else:
        print("🔴 SETUP ISSUES DETECTED")
        print("\\nPlease fix the validation errors above.")
        exit(1)
"""
Execute main semantic structure analysis experiment.
"""

import os
import sys
import argparse

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.experiments.main_experiment import MainExperiment


def main():
    """Execute main experiment with command-line interface."""
    
    parser = argparse.ArgumentParser(description="Run main semantic structure analysis experiment")
    
    # Experiment configuration
    parser.add_argument("--experiment-name", default="semantic_structure_analysis",
                       help="Name of the experiment")
    parser.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2",
                       help="Base sentence transformer model")
    parser.add_argument("--temperature", type=float, default=0.05,
                       help="Temperature for contrastive loss")
    parser.add_argument("--batch-size", type=int, default=64,
                       help="Training batch size")
    parser.add_argument("--epochs", type=int, default=3,
                       help="Number of training epochs")
    
    # Force flags
    parser.add_argument("--force-regenerate-data", action="store_true",
                       help="Force regeneration of data splits")
    parser.add_argument("--force-retrain", action="store_true",
                       help="Force retraining of model")
    parser.add_argument("--force-regenerate-embeddings", action="store_true",
                       help="Force regeneration of embeddings")
    parser.add_argument("--force-all", action="store_true",
                       help="Force all regeneration steps")
    
    args = parser.parse_args()
    
    # Apply force-all flag
    if args.force_all:
        args.force_regenerate_data = True
        args.force_retrain = True
        args.force_regenerate_embeddings = True
    
    print("="*60)
    print("SEMANTIC STRUCTURE ANALYSIS - MAIN EXPERIMENT")
    print("="*60)
    print(f"Experiment Name: {args.experiment_name}")
    print(f"Base Model: {args.base_model}")
    print(f"Temperature: {args.temperature}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print("="*60)
    
    # Create and run experiment
    experiment = MainExperiment(
        experiment_name=args.experiment_name,
        base_model_name=args.base_model,
        temperature=args.temperature,
        batch_size=args.batch_size,
        epochs=args.epochs
    )
    
    try:
        results = experiment.run_complete_experiment(
            force_regenerate_data=args.force_regenerate_data,
            force_retrain=args.force_retrain,
            force_regenerate_embeddings=args.force_regenerate_embeddings
        )
        
        print("\n" + "="*60)
        print("EXPERIMENT COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        # Print key results
        intrinsic = results.get("intrinsic", {})
        if intrinsic:
            base_spearman = intrinsic.get("base_model", {}).get("sts_correlation", {}).get("spearman", 0)
            finetuned_spearman = intrinsic.get("finetuned_model", {}).get("sts_correlation", {}).get("spearman", 0)
            improvement = finetuned_spearman - base_spearman
            
            print(f"Base Model Spearman Correlation: {base_spearman:.4f}")
            print(f"Fine-tuned Model Spearman Correlation: {finetuned_spearman:.4f}")
            print(f"Improvement: {improvement:+.4f} ({improvement/base_spearman*100:+.1f}%)")
        
        return 0
        
    except Exception as e:
        print(f"\nEXPERIMENT FAILED: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
"""
Execute cross-domain analysis experiment.
"""

import os
import sys
import argparse

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.experiments.cross_domain_study import CrossDomainStudy


def main():
    """Execute cross-domain analysis with command-line interface."""
    
    parser = argparse.ArgumentParser(description="Run cross-domain analysis experiment")
    
    # Experiment configuration
    parser.add_argument("--experiment-name", default="cross_domain_study",
                       help="Name of the experiment")
    parser.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2",
                       help="Base sentence transformer model")
    parser.add_argument("--course-data", default="src/data/raw/ipb_mk.csv",
                       help="Path to course description dataset")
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
    print("SEMANTIC STRUCTURE ANALYSIS - CROSS-DOMAIN STUDY")
    print("="*60)
    print(f"Experiment Name: {args.experiment_name}")
    print(f"Base Model: {args.base_model}")
    print(f"Course Data: {args.course_data}")
    print(f"Temperature: {args.temperature}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print("="*60)
    
    # Create and run experiment
    experiment = CrossDomainStudy(
        experiment_name=args.experiment_name,
        base_model_name=args.base_model,
        course_data_path=args.course_data,
        temperature=args.temperature,
        batch_size=args.batch_size,
        epochs=args.epochs
    )
    
    try:
        results = experiment.run_complete_cross_domain_study(
            force_regenerate_data=args.force_regenerate_data,
            force_retrain=args.force_retrain,
            force_regenerate_embeddings=args.force_regenerate_embeddings
        )
        
        print("\n" + "="*60)
        print("CROSS-DOMAIN STUDY COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        # Print key cross-domain results
        if "cross_domain_alignment" in results:
            alignment_results = results["cross_domain_alignment"]
            
            if "base_model" in alignment_results:
                base_alignment = alignment_results["base_model"].get("mean_similarity", 0)
                print(f"Base Model Course-Job Alignment: {base_alignment:.4f}")
            
            if "finetuned_model" in alignment_results:
                finetuned_alignment = alignment_results["finetuned_model"].get("mean_similarity", 0)
                print(f"Fine-tuned Model Course-Job Alignment: {finetuned_alignment:.4f}")
                
                if "base_model" in alignment_results:
                    base_alignment = alignment_results["base_model"].get("mean_similarity", 0)
                    improvement = finetuned_alignment - base_alignment
                    print(f"Alignment Improvement: {improvement:+.4f} ({improvement/base_alignment*100:+.1f}%)")
        
        # Print semantic preservation results
        if "semantic_preservation" in results:
            preservation = results["semantic_preservation"]
            if "correlation" in preservation:
                correlation = preservation["correlation"]
                print(f"Semantic Preservation (Base-Finetuned Correlation): {correlation:.4f}")
        
        return 0
        
    except Exception as e:
        print(f"\nCROSS-DOMAIN STUDY FAILED: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
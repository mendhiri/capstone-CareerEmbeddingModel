"""
Execute ablation study experiment.
"""

import os
import sys
import argparse

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.experiments.ablation_study import AblationStudy


def main():
    """Execute ablation study with command-line interface."""
    
    parser = argparse.ArgumentParser(description="Run ablation study experiment")
    
    # Experiment configuration
    parser.add_argument("--experiment-name", default="ablation_study",
                       help="Name of the experiment")
    parser.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2",
                       help="Base sentence transformer model")
    parser.add_argument("--temperatures", default="0.05,0.1,0.2",
                       help="Comma-separated list of temperatures to test")
    parser.add_argument("--batch-size", type=int, default=64,
                       help="Training batch size")
    parser.add_argument("--epochs", type=int, default=3,
                       help="Number of training epochs")
    
    # Force flags
    parser.add_argument("--force-regenerate-data", action="store_true",
                       help="Force regeneration of data splits")
    parser.add_argument("--force-retrain", action="store_true",
                       help="Force retraining of model")
    parser.add_argument("--force-all", action="store_true",
                       help="Force all regeneration steps")
    
    args = parser.parse_args()
    
    # Parse temperatures
    temperatures = [float(t.strip()) for t in args.temperatures.split(",")]
    
    # Apply force-all flag
    if args.force_all:
        args.force_regenerate_data = True
        args.force_retrain = True
    
    print("="*60)
    print("SEMANTIC STRUCTURE ANALYSIS - ABLATION STUDY")
    print("="*60)
    print(f"Experiment Name: {args.experiment_name}")
    print(f"Base Model: {args.base_model}")
    print(f"Temperatures: {temperatures}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print("="*60)
    
    # Create and run experiment
    experiment = AblationStudy(
        experiment_name=args.experiment_name,
        base_model_name=args.base_model
    )
    
    try:
        results = experiment.run_temperature_ablation(
            temperatures=temperatures,
            batch_size=args.batch_size,
            epochs=args.epochs
        )
        
        print("\n" + "="*60)
        print("ABLATION STUDY COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        # Print temperature comparison
        print("\nTEMPERATURE COMPARISON RESULTS:")
        print("-"*60)
        
        if "temperature_comparison" in results:
            for temp, metrics in results["temperature_comparison"].items():
                if metrics and "spearman" in metrics:
                    spearman = metrics["spearman"]
                    print(f"Temperature {temp}: Spearman = {spearman:.4f}")
        
        # Print best temperature
        if "best_temperature" in results:
            best_temp = results["best_temperature"]["temperature"]
            best_score = results["best_temperature"]["spearman_score"]
            print(f"\nBest Temperature: {best_temp} (Spearman = {best_score:.4f})")
        
        return 0
        
    except Exception as e:
        print(f"\nABLATION STUDY FAILED: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
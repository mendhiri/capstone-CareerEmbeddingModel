"""
Main experiment: Base vs Fine-tuned model comparison.
Comprehensive evaluation framework for semantic structure analysis.
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
import mlflow
import argparse
from pathlib import Path

# Import evaluation modules
from src.embeddings.dataset import prepare_research_data
from src.embeddings.train_contrastive import train_contrastive_model
from src.embeddings.model_utils import generate_embeddings_for_comparison, load_base_model, load_finetuned_model
from src.evaluation.intrinsic_eval import run_intrinsic_evaluation
from src.evaluation.extrinsic_eval import run_extrinsic_evaluation, compare_retrieval_performance
from src.evaluation.structural_eval import run_structural_analysis
from src.evaluation.cross_domain_eval import run_cross_domain_evaluation


class MainExperiment:
    """Main experiment comparing base and fine-tuned models."""
    
    def __init__(self, experiment_name: str = "semantic_structure_analysis",
                 base_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 temperature: float = 0.05,
                 batch_size: int = 64,
                 epochs: int = 3):
        
        self.experiment_name = experiment_name
        self.base_model_name = base_model_name
        self.temperature = temperature
        self.batch_size = batch_size
        self.epochs = epochs
        
        # Paths
        self.data_dir = "src/data"
        self.processed_dir = "src/data/processed"
        self.models_dir = "models"
        self.results_dir = "experiments/main_results"
        
        # Ensure directories exist
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        
    def prepare_data(self, force_regenerate: bool = False):
        """Prepare research data with stratified splits."""
        print("=== Data Preparation ===")
        
        prepare_research_data(
            djinni_path=os.path.join(self.data_dir, "raw/djinni.parquet"),
            course_path=os.path.join(self.data_dir, "raw/ipb_mk.csv"),
            force_regenerate=force_regenerate
        )
        
        print("Data preparation completed!")
    
    def train_model(self, force_retrain: bool = False):
        """Train the contrastive model."""
        print("=== Model Training ===")
        
        finetuned_model_path = os.path.join(self.models_dir, "finetuned_model")
        
        if not force_retrain and os.path.exists(finetuned_model_path):
            print(f"Fine-tuned model already exists at {finetuned_model_path}")
            return
        
        # Train the model
        model = train_contrastive_model(
            train_data_path=os.path.join(self.processed_dir, "train_split.pkl"),
            val_data_path=os.path.join(self.processed_dir, "val_split.pkl"),
            base_model_name=self.base_model_name,
            temperature=self.temperature,
            batch_size=self.batch_size,
            epochs=self.epochs,
            output_dir=finetuned_model_path
        )
        
        print("Model training completed!")
    
    def generate_embeddings(self, force_regenerate: bool = False):
        """Generate embeddings from both models."""
        print("=== Embedding Generation ===")
        
        # Check if embeddings already exist
        base_embeddings_path = os.path.join(self.processed_dir, "base_job_embeddings.npy")
        finetuned_embeddings_path = os.path.join(self.processed_dir, "finetuned_job_embeddings.npy")
        
        if not force_regenerate and os.path.exists(base_embeddings_path) and os.path.exists(finetuned_embeddings_path):
            print("Embeddings already exist!")
            return
        
        # Generate embeddings
        generate_embeddings_for_comparison(
            job_data_path=os.path.join(self.processed_dir, "test_split.pkl"),
            course_data_path=os.path.join(self.processed_dir, "cross_domain_data.pkl"),
            base_model_name=self.base_model_name,
            finetuned_model_path=os.path.join(self.models_dir, "finetuned_model"),
            output_dir=self.processed_dir
        )
        
        print("Embedding generation completed!")
    
    def run_evaluations(self):
        """Run comprehensive evaluation framework."""
        print("=== Running Evaluations ===")
        
        # Load data
        test_df = pd.read_pickle(os.path.join(self.processed_dir, "test_split.pkl"))
        try:
            course_df = pd.read_csv(os.path.join(self.data_dir, "raw/ipb_mk.csv"), encoding='utf-8')
        except UnicodeDecodeError:
            course_df = pd.read_csv(os.path.join(self.data_dir, "raw/ipb_mk.csv"), encoding='latin-1')
        cross_domain_df = pd.read_pickle(os.path.join(self.processed_dir, "cross_domain_data.pkl"))
        
        # Load embeddings
        base_job_embeddings = np.load(os.path.join(self.processed_dir, "base_job_embeddings.npy"))
        finetuned_job_embeddings = np.load(os.path.join(self.processed_dir, "finetuned_job_embeddings.npy"))
        
        base_course_embeddings = np.load(os.path.join(self.processed_dir, "base_course_embeddings.npy"))
        finetuned_course_embeddings = np.load(os.path.join(self.processed_dir, "finetuned_course_embeddings.npy"))
        
        results = {}
        
        # 1. Intrinsic Evaluation
        print("Running intrinsic evaluation...")
        results["intrinsic"] = {
            "base_model": run_intrinsic_evaluation(base_job_embeddings, test_df),
            "finetuned_model": run_intrinsic_evaluation(finetuned_job_embeddings, test_df)
        }
        
        # 2. Extrinsic Evaluation
        print("Running extrinsic evaluation...")
        results["extrinsic"] = compare_retrieval_performance(
            base_job_embeddings, finetuned_job_embeddings, test_df
        )
        
        # 3. Structural Analysis
        print("Running structural analysis...")
        results["structural"] = run_structural_analysis(
            base_job_embeddings, finetuned_job_embeddings, test_df,
            output_dir=os.path.join("experiments", "visualizations")
        )
        
        # 4. Cross-Domain Evaluation
        print("Running cross-domain evaluation...")
        results["cross_domain"] = run_cross_domain_evaluation(
            finetuned_course_embeddings, finetuned_job_embeddings,
            course_df, test_df,
            base_course_embeddings, base_job_embeddings
        )
        
        return results
    
    def save_results(self, results: dict):
        """Save all results to files."""
        print("=== Saving Results ===")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save main results
        results_file = os.path.join(self.results_dir, f"main_experiment_results_{timestamp}.json")
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        serializable_results = convert_numpy(results)
        
        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Results saved to {results_file}")
        
        # Save individual components
        for component, data in serializable_results.items():
            component_file = os.path.join(self.results_dir, f"{component}_analysis_{timestamp}.json")
            with open(component_file, 'w') as f:
                json.dump(data, f, indent=2)
        
        # Generate summary report
        self.generate_summary_report(serializable_results, timestamp)
        
        return results_file
    
    def generate_summary_report(self, results: dict, timestamp: str):
        """Generate a human-readable summary report."""
        report_file = os.path.join(self.results_dir, f"summary_report_{timestamp}.md")
        
        with open(report_file, 'w') as f:
            f.write("# Semantic Structure Analysis - Main Experiment Results\n\n")
            f.write(f"**Experiment Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Base Model:** {self.base_model_name}\n")
            f.write(f"**Temperature:** {self.temperature}\n\n")
            
            # Intrinsic metrics summary
            f.write("## Intrinsic Evaluation Summary\n\n")
            
            intrinsic = results.get("intrinsic", {})
            base_intrinsic = intrinsic.get("base_model", {})
            finetuned_intrinsic = intrinsic.get("finetuned_model", {})
            
            if base_intrinsic and finetuned_intrinsic:
                f.write("### STS Correlation\n")
                base_spearman = base_intrinsic.get("sts_correlation", {}).get("spearman", 0)
                finetuned_spearman = finetuned_intrinsic.get("sts_correlation", {}).get("spearman", 0)
                improvement = finetuned_spearman - base_spearman
                f.write(f"- Base Model Spearman: {base_spearman:.4f}\n")
                f.write(f"- Fine-tuned Model Spearman: {finetuned_spearman:.4f}\n")
                f.write(f"- **Improvement: {improvement:+.4f}**\n\n")
                
                f.write("### Cluster Quality\n")
                base_ratio = base_intrinsic.get("cluster_ratio_metric", 0)
                finetuned_ratio = finetuned_intrinsic.get("cluster_ratio_metric", 0)
                f.write(f"- Base Model Inter/Intra Ratio: {base_ratio:.4f}\n")
                f.write(f"- Fine-tuned Model Inter/Intra Ratio: {finetuned_ratio:.4f}\n")
                f.write(f"- **Change: {finetuned_ratio - base_ratio:+.4f}**\n\n")
            
            # Extrinsic metrics summary
            f.write("## Extrinsic Evaluation Summary\n\n")
            
            extrinsic = results.get("extrinsic", {})
            improvement = extrinsic.get("improvement", {})
            
            if improvement:
                f.write("### Retrieval Performance Improvements\n")
                job_retrieval = improvement.get("job_retrieval", {})
                for metric, value in job_retrieval.items():
                    f.write(f"- {metric}: {value:+.4f}\n")
                f.write("\n")
                
                clustering = improvement.get("clustering_quality", {})
                for metric, value in clustering.items():
                    f.write(f"- {metric}: {value:+.4f}\n")
                f.write("\n")
            
            # Cross-domain summary
            f.write("## Cross-Domain Analysis Summary\n\n")
            
            cross_domain = results.get("cross_domain", {})
            if cross_domain:
                preservation = cross_domain.get("semantic_preservation", {}).get("preservation_statistics", {})
                f.write(f"- Mean Similarity Change: {preservation.get('mean_similarity_change', 0):.4f}\n")
                f.write(f"- Correlation with Base: {preservation.get('correlation_with_base', 0):.4f}\n")
            
            f.write("\n---\n")
            f.write("*This report was automatically generated by the semantic structure analysis framework.*\n")
        
        print(f"Summary report saved to {report_file}")
    
    def run_complete_experiment(self, force_regenerate_data: bool = False,
                              force_retrain: bool = False,
                              force_regenerate_embeddings: bool = False):
        """Run the complete main experiment pipeline."""
        
        print(f"Starting Main Experiment: {self.experiment_name}")
        print("=" * 60)
        
        # Set up MLflow experiment
        mlflow.set_experiment(self.experiment_name)
        
        with mlflow.start_run():
            # Log experiment parameters
            mlflow.log_param("base_model", self.base_model_name)
            mlflow.log_param("temperature", self.temperature)
            mlflow.log_param("batch_size", self.batch_size)
            mlflow.log_param("epochs", self.epochs)
            
            try:
                # Step 1: Prepare data
                self.prepare_data(force_regenerate=force_regenerate_data)
                
                # Step 2: Train model
                self.train_model(force_retrain=force_retrain)
                
                # Step 3: Generate embeddings
                self.generate_embeddings(force_regenerate=force_regenerate_embeddings)
                
                # Step 4: Run evaluations
                results = self.run_evaluations()
                
                # Step 5: Save results
                results_file = self.save_results(results)
                
                # Log key metrics to MLflow
                intrinsic = results.get("intrinsic", {})
                if intrinsic:
                    base_spearman = intrinsic.get("base_model", {}).get("sts_correlation", {}).get("spearman", 0)
                    finetuned_spearman = intrinsic.get("finetuned_model", {}).get("sts_correlation", {}).get("spearman", 0)
                    
                    mlflow.log_metric("base_spearman_correlation", base_spearman)
                    mlflow.log_metric("finetuned_spearman_correlation", finetuned_spearman)
                    mlflow.log_metric("spearman_improvement", finetuned_spearman - base_spearman)
                
                # Log artifacts
                mlflow.log_artifact(results_file)
                
                print("=" * 60)
                print("Main Experiment Completed Successfully!")
                print(f"Results saved to: {results_file}")
                
                return results
                
            except Exception as e:
                print(f"Experiment failed: {e}")
                mlflow.log_param("status", "failed")
                raise


def main():
    """Main function for command-line execution."""
    
    parser = argparse.ArgumentParser(description="Run main semantic structure analysis experiment")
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
    parser.add_argument("--force-regenerate-data", action="store_true",
                       help="Force regeneration of data splits")
    parser.add_argument("--force-retrain", action="store_true",
                       help="Force retraining of model")
    parser.add_argument("--force-regenerate-embeddings", action="store_true",
                       help="Force regeneration of embeddings")
    
    args = parser.parse_args()
    
    # Create and run experiment
    experiment = MainExperiment(
        experiment_name=args.experiment_name,
        base_model_name=args.base_model,
        temperature=args.temperature,
        batch_size=args.batch_size,
        epochs=args.epochs
    )
    
    results = experiment.run_complete_experiment(
        force_regenerate_data=args.force_regenerate_data,
        force_retrain=args.force_retrain,
        force_regenerate_embeddings=args.force_regenerate_embeddings
    )
    
    print("\nExperiment completed successfully!")
    return results


if __name__ == "__main__":
    main()
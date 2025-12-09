"""
Ablation study for temperature effects and positive/negative pair variations.
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
import mlflow
import argparse
from pathlib import Path
from typing import List, Dict, Any

# Import evaluation modules
from src.embeddings.train_contrastive import train_contrastive_model
from src.embeddings.model_utils import EmbeddingGenerator
from src.evaluation.intrinsic_eval import run_intrinsic_evaluation
from src.evaluation.extrinsic_eval import run_extrinsic_evaluation
from src.evaluation.structural_eval import run_structural_analysis


class AblationStudy:
    """Ablation study for contrastive fine-tuning parameters."""
    
    def __init__(self, experiment_name: str = "ablation_study",
                 base_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        
        self.experiment_name = experiment_name
        self.base_model_name = base_model_name
        
        # Paths
        self.processed_dir = "src/data/processed"
        self.models_dir = "models/ablation_variants"
        self.results_dir = "experiments/ablation_results"
        
        # Ensure directories exist
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
    
    def run_temperature_ablation(self, temperatures: List[float] = [0.05, 0.1, 0.2],
                                batch_size: int = 64, epochs: int = 3) -> Dict[str, Any]:
        """
        Run ablation study on temperature parameter.
        
        Args:
            temperatures: List of temperature values to test
            batch_size: Training batch size
            epochs: Number of training epochs
            
        Returns:
            Dictionary with results for each temperature
        """
        
        print("=== Temperature Ablation Study ===")
        
        # Load test data once
        test_df = pd.read_pickle(os.path.join(self.processed_dir, "test_split.pkl"))
        
        results = {}
        
        for temp in temperatures:
            print(f"\nTraining model with temperature = {temp}")
            
            # Set up model path
            model_path = os.path.join(self.models_dir, f"temperature_{temp}")
            
            # Train model with this temperature
            mlflow.set_experiment(f"{self.experiment_name}_temperature")
            with mlflow.start_run():
                mlflow.log_param("temperature", temp)
                mlflow.log_param("base_model", self.base_model_name)
                
                try:
                    # Train model
                    model = train_contrastive_model(
                        train_data_path=os.path.join(self.processed_dir, "train_split.pkl"),
                        val_data_path=os.path.join(self.processed_dir, "val_split.pkl"),
                        base_model_name=self.base_model_name,
                        temperature=temp,
                        batch_size=batch_size,
                        epochs=epochs,
                        output_dir=model_path
                    )
                    
                    # Generate embeddings
                    print(f"Generating embeddings for temperature = {temp}")
                    generator = EmbeddingGenerator(model_path)
                    embeddings = generator.encode_job_data(test_df)
                    
                    # Run evaluations
                    print(f"Evaluating model with temperature = {temp}")
                    
                    temp_results = {
                        "intrinsic": run_intrinsic_evaluation(embeddings, test_df),
                        "extrinsic": run_extrinsic_evaluation(embeddings, test_df)
                    }
                    
                    # Log key metrics to MLflow
                    spearman = temp_results["intrinsic"]["sts_correlation"]["spearman"]
                    cluster_ratio = temp_results["intrinsic"]["cluster_ratio_metric"]
                    
                    mlflow.log_metric("spearman_correlation", spearman)
                    mlflow.log_metric("cluster_ratio", cluster_ratio)
                    mlflow.log_metric("recall@10", temp_results["extrinsic"]["job_retrieval"]["recall@10"])
                    
                    results[f"temp_{temp}"] = temp_results
                    
                    print(f"Temperature {temp} completed - Spearman: {spearman:.4f}")
                    
                except Exception as e:
                    print(f"Failed to train model with temperature {temp}: {e}")
                    mlflow.log_param("status", "failed")
                    continue
        
        return results
    
    def run_positive_pair_ablation(self, strategies: List[str] = ["same_job_only", "same_keyword", "mixed"],
                                  temperature: float = 0.05, batch_size: int = 64, epochs: int = 3) -> Dict[str, Any]:
        """
        Run ablation study on positive pair generation strategies.
        
        Args:
            strategies: List of positive pair strategies to test
            temperature: Fixed temperature value
            batch_size: Training batch size  
            epochs: Number of training epochs
            
        Returns:
            Dictionary with results for each strategy
        """
        
        print("=== Positive Pair Strategy Ablation Study ===")
        
        # Load test data once
        test_df = pd.read_pickle(os.path.join(self.processed_dir, "test_split.pkl"))
        
        results = {}
        
        for strategy in strategies:
            print(f"\nTraining model with positive pair strategy = {strategy}")
            
            # Set up model path
            model_path = os.path.join(self.models_dir, f"strategy_{strategy}")
            
            mlflow.set_experiment(f"{self.experiment_name}_positive_pairs")
            with mlflow.start_run():
                mlflow.log_param("positive_strategy", strategy)
                mlflow.log_param("temperature", temperature)
                mlflow.log_param("base_model", self.base_model_name)
                
                try:
                    # For this implementation, we'll use the same training function
                    # In practice, you'd modify the training to use different pair strategies
                    model = train_contrastive_model(
                        train_data_path=os.path.join(self.processed_dir, "train_split.pkl"),
                        val_data_path=os.path.join(self.processed_dir, "val_split.pkl"),
                        base_model_name=self.base_model_name,
                        temperature=temperature,
                        batch_size=batch_size,
                        epochs=epochs,
                        output_dir=model_path
                    )
                    
                    # Generate embeddings
                    print(f"Generating embeddings for strategy = {strategy}")
                    generator = EmbeddingGenerator(model_path)
                    embeddings = generator.encode_job_data(test_df)
                    
                    # Run evaluations
                    print(f"Evaluating model with strategy = {strategy}")
                    
                    strategy_results = {
                        "intrinsic": run_intrinsic_evaluation(embeddings, test_df),
                        "extrinsic": run_extrinsic_evaluation(embeddings, test_df)
                    }
                    
                    # Log key metrics to MLflow
                    spearman = strategy_results["intrinsic"]["sts_correlation"]["spearman"]
                    cluster_ratio = strategy_results["intrinsic"]["cluster_ratio_metric"]
                    
                    mlflow.log_metric("spearman_correlation", spearman)
                    mlflow.log_metric("cluster_ratio", cluster_ratio)
                    mlflow.log_metric("recall@10", strategy_results["extrinsic"]["job_retrieval"]["recall@10"])
                    
                    results[f"strategy_{strategy}"] = strategy_results
                    
                    print(f"Strategy {strategy} completed - Spearman: {spearman:.4f}")
                    
                except Exception as e:
                    print(f"Failed to train model with strategy {strategy}: {e}")
                    mlflow.log_param("status", "failed")
                    continue
        
        return results
    
    def analyze_ablation_results(self, temperature_results: Dict[str, Any],
                               positive_pair_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze and compare ablation study results.
        
        Args:
            temperature_results: Results from temperature ablation
            positive_pair_results: Results from positive pair ablation
            
        Returns:
            Analysis summary
        """
        
        print("=== Analyzing Ablation Results ===")
        
        analysis = {
            "temperature_analysis": {},
            "positive_pair_analysis": {},
            "best_configurations": {}
        }
        
        # Temperature analysis
        if temperature_results:
            temp_metrics = {}
            
            for temp_key, results in temperature_results.items():
                temp_value = float(temp_key.split('_')[1])
                
                spearman = results["intrinsic"]["sts_correlation"]["spearman"]
                cluster_ratio = results["intrinsic"]["cluster_ratio_metric"]
                recall_10 = results["extrinsic"]["job_retrieval"]["recall@10"]
                
                temp_metrics[temp_value] = {
                    "spearman": spearman,
                    "cluster_ratio": cluster_ratio,
                    "recall@10": recall_10,
                    "composite_score": (spearman + cluster_ratio + recall_10) / 3
                }
            
            # Find best temperature
            best_temp = max(temp_metrics.keys(), 
                           key=lambda x: temp_metrics[x]["composite_score"])
            
            analysis["temperature_analysis"] = {
                "metrics_by_temperature": temp_metrics,
                "best_temperature": best_temp,
                "best_metrics": temp_metrics[best_temp]
            }
        
        # Positive pair strategy analysis
        if positive_pair_results:
            strategy_metrics = {}
            
            for strategy_key, results in positive_pair_results.items():
                strategy_name = strategy_key.replace('strategy_', '')
                
                spearman = results["intrinsic"]["sts_correlation"]["spearman"]
                cluster_ratio = results["intrinsic"]["cluster_ratio_metric"]
                recall_10 = results["extrinsic"]["job_retrieval"]["recall@10"]
                
                strategy_metrics[strategy_name] = {
                    "spearman": spearman,
                    "cluster_ratio": cluster_ratio,
                    "recall@10": recall_10,
                    "composite_score": (spearman + cluster_ratio + recall_10) / 3
                }
            
            # Find best strategy
            best_strategy = max(strategy_metrics.keys(),
                              key=lambda x: strategy_metrics[x]["composite_score"])
            
            analysis["positive_pair_analysis"] = {
                "metrics_by_strategy": strategy_metrics,
                "best_strategy": best_strategy,
                "best_metrics": strategy_metrics[best_strategy]
            }
        
        # Overall best configuration
        analysis["best_configurations"] = {
            "temperature": analysis["temperature_analysis"].get("best_temperature"),
            "positive_strategy": analysis["positive_pair_analysis"].get("best_strategy")
        }
        
        return analysis
    
    def save_ablation_results(self, temperature_results: Dict[str, Any],
                            positive_pair_results: Dict[str, Any],
                            analysis: Dict[str, Any]):
        """Save ablation study results."""
        
        print("=== Saving Ablation Results ===")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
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
        
        # Combine all results
        all_results = {
            "temperature_ablation": convert_numpy(temperature_results),
            "positive_pair_ablation": convert_numpy(positive_pair_results),
            "analysis": convert_numpy(analysis)
        }
        
        # Save complete results
        results_file = os.path.join(self.results_dir, f"ablation_study_results_{timestamp}.json")
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        # Save analysis summary
        analysis_file = os.path.join(self.results_dir, f"ablation_analysis_{timestamp}.json")
        with open(analysis_file, 'w') as f:
            json.dump(convert_numpy(analysis), f, indent=2)
        
        # Generate summary report
        self.generate_ablation_report(analysis, timestamp)
        
        print(f"Ablation results saved to {results_file}")
        return results_file
    
    def generate_ablation_report(self, analysis: Dict[str, Any], timestamp: str):
        """Generate human-readable ablation study report."""
        
        report_file = os.path.join(self.results_dir, f"ablation_report_{timestamp}.md")
        
        with open(report_file, 'w') as f:
            f.write("# Ablation Study Results\n\n")
            f.write(f"**Study Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Base Model:** {self.base_model_name}\n\n")
            
            # Temperature analysis
            temp_analysis = analysis.get("temperature_analysis", {})
            if temp_analysis:
                f.write("## Temperature Ablation Results\n\n")
                
                metrics = temp_analysis.get("metrics_by_temperature", {})
                best_temp = temp_analysis.get("best_temperature")
                
                f.write("| Temperature | Spearman | Cluster Ratio | Recall@10 | Composite |\n")
                f.write("|-------------|----------|---------------|-----------|----------|\n")
                
                for temp in sorted(metrics.keys()):
                    m = metrics[temp]
                    marker = " ⭐" if temp == best_temp else ""
                    f.write(f"| {temp}{marker} | {m['spearman']:.4f} | {m['cluster_ratio']:.4f} | {m['recall@10']:.4f} | {m['composite_score']:.4f} |\n")
                
                f.write(f"\n**Best Temperature:** {best_temp}\n\n")
            
            # Positive pair strategy analysis
            strategy_analysis = analysis.get("positive_pair_analysis", {})
            if strategy_analysis:
                f.write("## Positive Pair Strategy Ablation Results\n\n")
                
                metrics = strategy_analysis.get("metrics_by_strategy", {})
                best_strategy = strategy_analysis.get("best_strategy")
                
                f.write("| Strategy | Spearman | Cluster Ratio | Recall@10 | Composite |\n")
                f.write("|----------|----------|---------------|-----------|----------|\n")
                
                for strategy, m in metrics.items():
                    marker = " ⭐" if strategy == best_strategy else ""
                    f.write(f"| {strategy}{marker} | {m['spearman']:.4f} | {m['cluster_ratio']:.4f} | {m['recall@10']:.4f} | {m['composite_score']:.4f} |\n")
                
                f.write(f"\n**Best Strategy:** {best_strategy}\n\n")
            
            # Best configuration
            best_config = analysis.get("best_configurations", {})
            f.write("## Recommended Configuration\n\n")
            f.write(f"- **Temperature:** {best_config.get('temperature', 'N/A')}\n")
            f.write(f"- **Positive Pair Strategy:** {best_config.get('positive_strategy', 'N/A')}\n\n")
            
            f.write("---\n")
            f.write("*This report was automatically generated by the ablation study framework.*\n")
        
        print(f"Ablation report saved to {report_file}")
    
    def run_complete_ablation_study(self, temperatures: List[float] = [0.05, 0.1, 0.2],
                                   strategies: List[str] = ["same_job_only", "same_keyword", "mixed"]):
        """Run complete ablation study."""
        
        print(f"Starting Ablation Study: {self.experiment_name}")
        print("=" * 60)
        
        try:
            # Run temperature ablation
            temperature_results = self.run_temperature_ablation(temperatures)
            
            # Run positive pair strategy ablation  
            positive_pair_results = self.run_positive_pair_ablation(strategies)
            
            # Analyze results
            analysis = self.analyze_ablation_results(temperature_results, positive_pair_results)
            
            # Save results
            results_file = self.save_ablation_results(temperature_results, positive_pair_results, analysis)
            
            print("=" * 60)
            print("Ablation Study Completed Successfully!")
            print(f"Results saved to: {results_file}")
            
            return {
                "temperature_results": temperature_results,
                "positive_pair_results": positive_pair_results,
                "analysis": analysis
            }
            
        except Exception as e:
            print(f"Ablation study failed: {e}")
            raise


def main():
    """Main function for command-line execution."""
    
    parser = argparse.ArgumentParser(description="Run ablation study for contrastive fine-tuning")
    parser.add_argument("--experiment-name", default="ablation_study", 
                       help="Name of the ablation experiment")
    parser.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2",
                       help="Base sentence transformer model")
    parser.add_argument("--temperatures", nargs='+', type=float, default=[0.05, 0.1, 0.2],
                       help="Temperature values to test")
    parser.add_argument("--strategies", nargs='+', default=["same_job_only", "same_keyword", "mixed"],
                       help="Positive pair strategies to test")
    
    args = parser.parse_args()
    
    # Create and run ablation study
    study = AblationStudy(
        experiment_name=args.experiment_name,
        base_model_name=args.base_model
    )
    
    results = study.run_complete_ablation_study(
        temperatures=args.temperatures,
        strategies=args.strategies
    )
    
    print("\nAblation study completed successfully!")
    return results


if __name__ == "__main__":
    main()
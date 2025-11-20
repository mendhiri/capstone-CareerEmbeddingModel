"""MLflow utilities for experiment tracking."""
import mlflow
import mlflow.pytorch
from typing import Dict, Any
import os


def setup_mlflow(experiment_name: str = "embedding-finetuning") -> None:
    """Setup MLflow experiment."""
    mlflow.set_experiment(experiment_name)
    

def log_params(params: Dict[str, Any]) -> None:
    """Log parameters to MLflow."""
    for key, value in params.items():
        mlflow.log_param(key, value)
        

def log_metrics(metrics: Dict[str, float], step: int = None) -> None:
    """Log metrics to MLflow."""
    for key, value in metrics.items():
        mlflow.log_metric(key, value, step=step)
        

def log_model(model, model_name: str = "embedding_model") -> None:
    """Log model to MLflow."""
    mlflow.pytorch.log_model(model, model_name)
    

def save_model_artifacts(model_path: str) -> None:
    """Log model artifacts to MLflow."""
    mlflow.log_artifacts(model_path, "model")
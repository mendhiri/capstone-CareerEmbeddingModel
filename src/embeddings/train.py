"""Embedding training module with MLflow integration for unsupervised learning."""
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.training_args import BatchSamplers
from datasets import Dataset
from typing import Optional, Dict, Any
import mlflow
import torch
import os

from .model import create_embedding_model, create_loss_function, get_model_info
from .dataset import create_ir_evaluator, get_dataset_info, prepare_unsupervised_data
from ..utils.mlflow import setup_mlflow, log_params, log_metrics, save_model_artifacts


def get_optimal_batch_size():
    """Get optimal batch size based on available GPU memory."""
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {gpu_memory:.1f}GB")
        
        # RTX 4060 with 7GB can handle larger batches
        if gpu_memory >= 6:
            return 32
        elif gpu_memory >= 4:
            return 24
        else:
            return 16
    return 8


def train_embedding_model_unsupervised(
    data_path: str = "src/data/raw/djinni.parquet",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    output_dir: str = "models/career-embedding",
    num_epochs: int = 3,
    batch_size: Optional[int] = None,
    learning_rate: float = 2e-5,
    loss_type: str = "multiple_negatives_ranking",
    experiment_name: str = "career-embedding-unsupervised",
    run_name: Optional[str] = None
) -> SentenceTransformer:
    """Train embedding model on career data with GPU optimization."""
    
    # Auto-detect optimal batch size if not provided
    if batch_size is None:
        batch_size = get_optimal_batch_size()
    
    # Setup MLflow
    setup_mlflow(experiment_name)
    
    with mlflow.start_run(run_name=run_name):
        # Log device information
        device_info = {
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }
        
        if torch.cuda.is_available():
            device_info.update({
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_memory_gb": torch.cuda.get_device_properties(0).total_memory / (1024**3)
            })
        
        # Prepare unsupervised data
        print("Preparing unsupervised career data...")
        train_dataset, eval_dataset = prepare_unsupervised_data(data_path)
        
        # Create model and loss function
        model = create_embedding_model(
            model_name=model_name,
            model_description=f"Career embedding model fine-tuned on career data"
        )
        
        # Move model to GPU if available
        if torch.cuda.is_available():
            print("Moving model to GPU...")
            model = model.cuda()
        
        loss = create_loss_function(model, loss_type)
        
        # Create evaluator for career-specific evaluation
        from .dataset import load_career_dataset
        career_data = load_career_dataset(data_path)
        evaluator = create_ir_evaluator(career_data, name="career_eval")
        
        # Training arguments optimized for GPU
        args = SentenceTransformerTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_ratio=0.1,
            fp16=torch.cuda.is_available(),  # Enable mixed precision on GPU
            bf16=False,
            batch_sampler=BatchSamplers.NO_DUPLICATES,
            eval_strategy="steps",
            eval_steps=200,
            save_strategy="steps",
            save_steps=200,
            save_total_limit=2,
            logging_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            dataloader_pin_memory=torch.cuda.is_available(),
            dataloader_num_workers=4 if torch.cuda.is_available() else 0,
            remove_unused_columns=False,
        )
        
        # Log parameters
        training_params = {
            "model_name": model_name,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "loss_type": loss_type,
            "data_path": data_path,
            "warmup_ratio": 0.1,
            "fp16": torch.cuda.is_available(),
            "training_type": "unsupervised_career_data",
        }
        
        model_info = get_model_info(model)
        train_info = get_dataset_info(train_dataset)
        eval_info = get_dataset_info(eval_dataset)
        
        # Log all parameters
        log_params({**training_params, **model_info, **device_info})
        log_params({f"train_{k}": v for k, v in train_info.items()})
        log_params({f"eval_{k}": v for k, v in eval_info.items()})
        
        # Create trainer
        trainer = SentenceTransformerTrainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            loss=loss,
            evaluator=evaluator,
        )
        
        # Train model
        print(f"Starting unsupervised training on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}...")
        print(f"Training with batch size: {batch_size}")
        trainer.train()
        
        # Save model
        trainer.save_model()
        
        # Log final metrics
        eval_results = trainer.evaluate()
        log_metrics(eval_results)
        
        # Save model artifacts to MLflow
        save_model_artifacts(output_dir)
        
        print(f"Training completed. Model saved to: {output_dir}")
        print(f"Final evaluation results: {eval_results}")
        
        return model


def train_embedding_model(
    train_dataset: Dataset,
    eval_dataset: Dataset,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    output_dir: str = "models/embedding-model",
    num_epochs: int = 1,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    loss_type: str = "multiple_negatives_ranking",
    experiment_name: str = "embedding-finetuning",
    run_name: Optional[str] = None
) -> SentenceTransformer:
    """Train embedding model with provided datasets (supervised)."""
    
    # Setup MLflow
    setup_mlflow(experiment_name)
    
    with mlflow.start_run(run_name=run_name):
        # Create model and loss function
        model = create_embedding_model(model_name)
        loss = create_loss_function(model, loss_type)
        
        # Training arguments
        args = SentenceTransformerTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_ratio=0.1,
            fp16=False,
            bf16=False,
            batch_sampler=BatchSamplers.NO_DUPLICATES,
            eval_strategy="steps",
            eval_steps=100,
            save_strategy="steps",
            save_steps=100,
            save_total_limit=2,
            logging_steps=100,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        )
        
        # Log parameters
        training_params = {
            "model_name": model_name,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "loss_type": loss_type,
            "warmup_ratio": 0.1,
            "training_type": "supervised",
        }
        
        model_info = get_model_info(model)
        train_info = get_dataset_info(train_dataset)
        eval_info = get_dataset_info(eval_dataset)
        
        # Log all parameters
        log_params({**training_params, **model_info})
        log_params({f"train_{k}": v for k, v in train_info.items()})
        log_params({f"eval_{k}": v for k, v in eval_info.items()})
        
        # Create trainer
        trainer = SentenceTransformerTrainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            loss=loss,
        )
        
        # Train model
        print("Starting supervised training...")
        trainer.train()
        
        # Save model
        trainer.save_model()
        
        # Log final metrics
        eval_results = trainer.evaluate()
        log_metrics(eval_results)
        
        # Save model artifacts to MLflow
        save_model_artifacts(output_dir)
        
        print(f"Training completed. Model saved to: {output_dir}")
        print(f"Final evaluation results: {eval_results}")
        
        return model


class EmbeddingTrainingConfig:
    """Configuration class for embedding training."""
    
    def __init__(self, unsupervised: bool = True):
        if unsupervised:
            self.model_name = "sentence-transformers/all-MiniLM-L6-v2"
            self.output_dir = "models/career-embedding"
            self.data_path = "src/data/raw/djinni.parquet"
            self.experiment_name = "career-embedding-unsupervised"
        else:
            self.model_name = "sentence-transformers/all-MiniLM-L6-v2"
            self.output_dir = "models/embedding-model"
            self.data_path = None
            self.experiment_name = "embedding-finetuning"
            
        self.num_epochs = 3
        self.batch_size = 16
        self.learning_rate = 2e-5
        self.loss_type = "multiple_negatives_ranking"
        self.run_name = None
        self.unsupervised = unsupervised
        
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        config = {
            "model_name": self.model_name,
            "output_dir": self.output_dir,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "loss_type": self.loss_type,
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "unsupervised": self.unsupervised,
        }
        if self.unsupervised:
            config["data_path"] = self.data_path
        return config
        self.experiment_name = "embedding-finetuning"
        self.run_name = None
        
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "model_name": self.model_name,
            "output_dir": self.output_dir,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "loss_type": self.loss_type,
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
        }
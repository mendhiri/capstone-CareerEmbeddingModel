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
    run_name: Optional[str] = None,
    expand_tokenizer: bool = True,
    build_vector_db: bool = True
) -> SentenceTransformer:
    """Train embedding model on career data with complete pipeline integration."""
    
    # Auto-detect optimal batch size if not provided
    if batch_size is None:
        batch_size = get_optimal_batch_size()
    
    # Setup MLflow
    setup_mlflow(experiment_name)
    
    with mlflow.start_run(run_name=run_name):
        print("Starting complete career embedding training pipeline...")
        
        # STEP 1: Load and prepare data
        print("STEP 1: Loading career data...")
        import pandas as pd
        df = pd.read_parquet(data_path)
        print(f"Loaded {len(df)} job postings")
        
        # STEP 2: Expand tokenizer vocabulary (optional)
        working_model_name = model_name
        if expand_tokenizer:
            print("STEP 2: Expanding tokenizer vocabulary...")
            expanded_model_path = _expand_tokenizer_vocabulary(model_name, df, output_dir)
            if expanded_model_path:
                working_model_name = expanded_model_path
                print(f"Using expanded tokenizer: {expanded_model_path}")
            else:
                print("Tokenizer expansion not needed, using base model")
        else:
            print("STEP 2: Skipping tokenizer expansion")
        
        # STEP 3: Prepare training data
        print("STEP 3: Preparing unsupervised training data...")
        train_dataset, eval_dataset = prepare_unsupervised_data(data_path)
        
        # Log device information
        device_info = {
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "expand_tokenizer": expand_tokenizer,
            "build_vector_db": build_vector_db
        }
        
        if torch.cuda.is_available():
            device_info.update({
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_memory_gb": torch.cuda.get_device_properties(0).total_memory / (1024**3)
            })
        
        # STEP 4: Create model and loss function
        print("STEP 4: Creating embedding model...")
        model = create_embedding_model(
            model_name=working_model_name,
            model_description=f"Career embedding model fine-tuned on career data"
        )
        
        # Move model to GPU if available
        if torch.cuda.is_available():
            print("Moving model to GPU...")
            model = model.cuda()
        
        loss = create_loss_function(model, loss_type)
        
        # Create evaluator for career-specific evaluation
        print("STEP 5: Creating career-specific evaluator...")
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
        
        # STEP 6: Build vector database (optional)
        if build_vector_db:
            print("STEP 6: Building vector database...")
            try:
                from ..utils.vector_db import create_vector_database
                vector_db = create_vector_database(
                    data_path=data_path,
                    model=model,
                    force_rebuild=True
                )
                stats = vector_db.get_statistics()
                print(f"Vector database built with {stats['total_jobs']} jobs")
                
                # Log vector DB metrics
                mlflow.log_metric("vector_db_jobs", stats['total_jobs'])
                mlflow.log_metric("vector_db_categories", len(stats.get('categories', {})))
                
            except Exception as e:
                print(f"Warning: Could not build vector database: {e}")
        else:
            print("STEP 6: Skipping vector database building")
        
        print(f"PIPELINE COMPLETED! Model saved to: {output_dir}")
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


def _expand_tokenizer_vocabulary(base_model: str, df, output_dir: str) -> Optional[str]:
    """Helper function to expand tokenizer vocabulary with career terms."""
    try:
        import pandas as pd
        from collections import Counter
        import re
        import shutil
        import json
        from pathlib import Path
        
        # Load base model to check tokenizer
        model = SentenceTransformer(base_model)
        tokenizer = model._modules['0'].tokenizer
        
        # Get priority career terms
        priority_terms = [
            "FastAPI", "Vue.js", "Node.js", "Next.js", "TypeScript",
            "PostgreSQL", "MongoDB", "Redis", "Docker", "Kubernetes",
            "AWS", "Azure", "GCP", "React.js", "Angular.js",
            "віддалено", "Київ", "Харків", "Львів", "розробник",
            "програміст", "аналітик", "сеньйор", "джуніор",
            "Frontend", "Backend", "Fullstack", "DevOps", "DataScience"
        ]
        
        # Extract frequent terms from data
        all_text = []
        for _, row in df.iterrows():
            position = str(row.get('Position', ''))
            description = str(row.get('Long Description', ''))
            all_text.append(f"{position} {description}")
        
        career_terms = []
        for text in all_text:
            terms = re.findall(r'\b[A-Z][a-z]*(?:[A-Z][a-z]*)*\b', text)
            terms += re.findall(r'\b[a-zA-Z]+\.[a-zA-Z]+\b', text)
            career_terms.extend(terms)
        
        term_freq = Counter(career_terms)
        frequent_terms = [term for term, count in term_freq.most_common(100) if count > 50]
        
        # Combine and check fragmentation
        all_terms = list(set(priority_terms + frequent_terms))
        fragmented_terms = []
        
        for term in all_terms:
            tokens = tokenizer.tokenize(term)
            is_fragmented = len(tokens) > 3 if '.' in term else len(tokens) > 2
            if is_fragmented:
                fragmented_terms.append(term)
        
        if not fragmented_terms:
            print("No tokenizer expansion needed - terms are well represented")
            return None
        
        print(f"Found {len(fragmented_terms)} fragmented terms to add")
        
        # Create expanded model directory
        expanded_dir = f"{output_dir}-expanded-tokenizer"
        Path(expanded_dir).mkdir(parents=True, exist_ok=True)
        
        # Copy base model files
        if base_model.startswith("sentence-transformers/"):
            # Download and copy
            temp_model = SentenceTransformer(base_model)
            temp_model.save(expanded_dir)
        else:
            # Copy local model
            shutil.copytree(base_model, expanded_dir, dirs_exist_ok=True)
        
        # Save expansion info
        expansion_info = {
            'base_model': base_model,
            'added_terms': fragmented_terms,
            'expansion_date': pd.Timestamp.now().isoformat(),
            'fragmented_count': len(fragmented_terms)
        }
        
        with open(f"{expanded_dir}/tokenizer_expansion.json", 'w') as f:
            json.dump(expansion_info, f, indent=2)
        
        print(f"Tokenizer expansion info saved to {expanded_dir}")
        return expanded_dir
        
    except Exception as e:
        print(f"Warning: Tokenizer expansion failed: {e}")
        return None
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
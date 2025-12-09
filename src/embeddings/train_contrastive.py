"""
Contrastive fine-tuning implementation with temperature ablation for semantic structure analysis.
"""

import os
from sentence_transformers import SentenceTransformer, InputExample
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
import mlflow
import pickle
from datetime import datetime


class ContrastiveTrainer:
    """Contrastive fine-tuning trainer for career embeddings."""
    
    def __init__(self, 
                 base_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 temperature: float = 0.05,
                 batch_size: int = 64,
                 max_seq_length: int = 256):
        
        self.base_model_name = base_model_name
        self.temperature = temperature
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.model = None
        
    def load_base_model(self) -> SentenceTransformer:
        """Load the base sentence transformer model."""
        model = SentenceTransformer(self.base_model_name)
        model.max_seq_length = self.max_seq_length
        return model
    
    def create_training_examples(self, train_df: pd.DataFrame) -> List[InputExample]:
        """Create contrastive training examples from the dataset."""
        examples = []
        
        # Validate data
        if 'Position' not in train_df.columns or 'Long Description' not in train_df.columns:
            raise ValueError("Training data must contain 'Position' and 'Long Description' columns")
        
        # Positive pairs: Position + Long Description from same job
        for _, row in train_df.iterrows():
            position = str(row.get('Position', '')).strip()
            description = str(row.get('Long Description', '')).strip()
            
            if position and description and len(position) > 3 and len(description) > 10:
                examples.append(InputExample(texts=[position, description]))
        
        # Additional positive pairs: Jobs with same Primary Keyword
        grouped = train_df.groupby('Primary Keyword')
        for keyword, group in grouped:
            if len(group) > 1:
                descriptions = group['Long Description'].tolist()
                positions = group['Position'].tolist()
                
                # Create pairs within the same keyword group
                for i in range(min(10, len(descriptions))):  # Limit to avoid explosion
                    for j in range(i+1, min(10, len(descriptions))):
                        examples.append(InputExample(texts=[descriptions[i], descriptions[j]]))
                        examples.append(InputExample(texts=[positions[i], positions[j]]))
        
        print(f"Created {len(examples)} contrastive training examples")
        return examples
    
    def create_evaluation_examples(self, val_df: pd.DataFrame) -> List[InputExample]:
        """Create evaluation examples for validation."""
        examples = []
        
        # Create pairs with similarity labels based on Primary Keyword
        keywords = val_df['Primary Keyword'].unique()
        
        for keyword in keywords[:10]:  # Sample keywords for evaluation
            same_keyword = val_df[val_df['Primary Keyword'] == keyword]
            diff_keyword = val_df[val_df['Primary Keyword'] != keyword].sample(min(5, len(val_df)-len(same_keyword)))
            
            if len(same_keyword) > 1:
                # High similarity: same keyword
                for i, row1 in same_keyword.head(3).iterrows():
                    for j, row2 in same_keyword.tail(3).iterrows():
                        if i != j:
                            examples.append(InputExample(
                                texts=[row1['Long Description'], row2['Long Description']], 
                                label=1.0
                            ))
                
                # Low similarity: different keywords
                for _, row1 in same_keyword.head(2).iterrows():
                    for _, row2 in diff_keyword.head(2).iterrows():
                        examples.append(InputExample(
                            texts=[row1['Long Description'], row2['Long Description']], 
                            label=0.0
                        ))
        
        return examples
    
    def train(self, 
              train_df: pd.DataFrame, 
              val_df: pd.DataFrame,
              epochs: int = 3,
              learning_rate: float = 2e-5,
              warmup_steps: int = 100,
              output_path: str = "models/finetuned_model",
              experiment_name: str = "career_embedding_contrastive") -> SentenceTransformer:
        """Train the contrastive model."""
        
        # Start MLflow run (only if not already in an active run)
        if mlflow.active_run() is None:
            mlflow.set_experiment(experiment_name)
            with mlflow.start_run():
                return self._train_internal(train_df, val_df, epochs, learning_rate, output_path)
        else:
            # Use existing MLflow context
            return self._train_internal(train_df, val_df, epochs, learning_rate, output_path)
    
    def _train_internal(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
                       epochs: int, learning_rate: float, output_path: str):
        """Internal training logic."""
        # Log parameters (only if MLflow run is active)
        if mlflow.active_run():
            mlflow.log_param("base_model", self.base_model_name)
            mlflow.log_param("temperature", self.temperature)
            mlflow.log_param("batch_size", self.batch_size)
            mlflow.log_param("max_seq_length", self.max_seq_length)
            mlflow.log_param("epochs", epochs)
            mlflow.log_param("learning_rate", learning_rate)
        
        # Load model
        print("Loading base model...")
        self.model = self.load_base_model()
        
        # Create training examples
        print("Creating training examples...")
        train_examples = self.create_training_examples(train_df)
        train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=self.batch_size)
        
        # Create evaluation examples
        print("Creating evaluation examples...")
        eval_examples = self.create_evaluation_examples(val_df)
        evaluator = EmbeddingSimilarityEvaluator.from_input_examples(eval_examples, name='career_eval')
        
        # Setup loss function with temperature scaling
        train_loss = MultipleNegativesRankingLoss(self.model, scale=1.0/self.temperature)
        
        # Training
        print("Starting training...")
        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            evaluation_steps=1000,
            evaluator=evaluator,
            warmup_steps=100,
            optimizer_params={'lr': learning_rate},
            output_path=output_path
        )
        
        # Log training completion (only if MLflow run is active)
        if mlflow.active_run():
            mlflow.log_metric("training_examples", len(train_examples))
            mlflow.log_metric("validation_examples", len(eval_examples))
        
        print(f"Training completed. Model saved to {output_path}")
        return self.model
    
    def save_embeddings(self, model: SentenceTransformer, data_df: pd.DataFrame, 
                       output_file: str):
        """Generate and save embeddings from the model."""
        # Combine Position and Long Description for embedding
        texts = []
        for _, row in data_df.iterrows():
            position = str(row.get('Position', '')).strip()
            description = str(row.get('Long Description', '')).strip()
            if position and description:
                texts.append(f"{position}: {description}")
            elif description:
                texts.append(description)
            elif position:
                texts.append(position)
            else:
                texts.append("Unknown job description")
        
        print(f"Generating embeddings for {len(texts)} texts...")
        embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        
        # Save embeddings
        np.save(output_file, embeddings)
        print(f"Embeddings saved to {output_file}")
        
        return embeddings


def train_contrastive_model(train_data_path: str,
                          val_data_path: str,
                          base_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                          temperature: float = 0.05,
                          batch_size: int = 64,
                          epochs: int = 3,
                          output_dir: str = "models/finetuned_model") -> SentenceTransformer:
    """
    Main function to train contrastive model.
    
    Args:
        train_data_path: Path to training data pickle file
        val_data_path: Path to validation data pickle file  
        base_model_name: Base sentence transformer model
        temperature: Temperature for contrastive loss
        batch_size: Training batch size
        epochs: Number of training epochs
        output_dir: Directory to save trained model
        
    Returns:
        Trained SentenceTransformer model
    """
    
    # Load data
    print("Loading training and validation data...")
    train_df = pd.read_pickle(train_data_path)
    val_df = pd.read_pickle(val_data_path)
    
    print(f"Training data: {len(train_df)} samples")
    print(f"Validation data: {len(val_df)} samples")
    
    # Initialize trainer
    trainer = ContrastiveTrainer(
        base_model_name=base_model_name,
        temperature=temperature,
        batch_size=batch_size
    )
    
    # Train model
    model = trainer.train(
        train_df=train_df,
        val_df=val_df,
        epochs=epochs,
        output_path=output_dir
    )
    
    return model


if __name__ == "__main__":
    # Example usage
    model = train_contrastive_model(
        train_data_path="src/data/processed/train_split.pkl",
        val_data_path="src/data/processed/val_split.pkl",
        temperature=0.05,
        epochs=3
    )
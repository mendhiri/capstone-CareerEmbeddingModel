"""
LLM Fine-tuning for Course-to-Career Reasoning.
Fine-tunes a language model to provide reasoning about course relevance to job requirements.
"""

import json
import pandas as pd
import torch
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
from typing import Dict, List, Any
import logging
from pathlib import Path
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CourseReasoningLLMTrainer:
    """Fine-tune LLM for course-to-career reasoning"""
    
    def __init__(
        self,
        base_model_name: str = "microsoft/DialoGPT-medium",  # Good for conversational reasoning
        dataset_path: str = "src/data/processed/course_reasoning_dataset.json",
        output_dir: str = "models/course-reasoning-llm",
        max_length: int = 1024
    ):
        self.base_model_name = base_model_name
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        self.max_length = max_length
        
        # Initialize model and tokenizer
        self.tokenizer = None
        self.model = None
        self.training_dataset = None
        
    def load_model_and_tokenizer(self):
        """Load the base model and tokenizer"""
        logger.info(f"Loading model: {self.base_model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        
        # Add padding token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model.config.pad_token_id = self.tokenizer.eos_token_id
        
        logger.info("Model and tokenizer loaded successfully")
    
    def load_training_data(self) -> List[str]:
        """Load and prepare training data"""
        logger.info(f"Loading training data from: {self.dataset_path}")
        
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        logger.info(f"Loaded {len(raw_data)} training samples")
        
        # Format data for training
        formatted_data = []
        
        for sample in raw_data:
            # Check if sample has the expected structure
            if 'instruction' in sample and 'input' in sample and 'output' in sample:
                instruction = sample['instruction']
                user_input = sample['input'] 
                response = sample['output']
                
                # Format as conversation for causal language modeling
                conversation = f"""<|instruction|>{instruction}<|endoftext|>
<|user|>{user_input}<|endoftext|>
<|assistant|>{response}<|endoftext|>"""
                
                formatted_data.append(conversation)
            else:
                logger.warning(f"Skipping malformed sample: {sample.keys()}")
        
        logger.info(f"Formatted {len(formatted_data)} valid training samples")
        return formatted_data
    
    def prepare_dataset(self) -> Dataset:
        """Prepare training dataset with tokenization"""
        # Load and format training data
        formatted_texts = self.load_training_data()
        
        # Create dataset
        dataset = Dataset.from_dict({"text": formatted_texts})
        
        # Tokenize dataset
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt"
            )
        
        tokenized_dataset = dataset.map(
            tokenize_function, 
            batched=True, 
            remove_columns=["text"]
        )
        
        logger.info(f"Tokenized {len(tokenized_dataset)} samples")
        return tokenized_dataset

    def train_model(
        self,
        num_epochs: int = 3,
        batch_size: int = 4,
        learning_rate: float = 5e-5,
        warmup_steps: int = 100,
        logging_steps: int = 50,
        save_steps: int = 500
    ):
        """Train the model"""
        logger.info("Starting LLM fine-tuning for course reasoning...")
        
        # Check if dataset exists
        if not Path(self.dataset_path).exists():
            logger.error(f"Dataset not found: {self.dataset_path}")
            logger.info("Please generate the dataset first using:")
            logger.info("python src/llm/course_reasoning_dataset.py")
            return
        
        # Load model and tokenizer
        self.load_model_and_tokenizer()
        
        # Prepare dataset
        train_dataset = self.prepare_dataset()
        
        # Create output directory
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        
        # Data collator for language modeling
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # Causal LM, not masked LM
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            overwrite_output_dir=True,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=2,
            warmup_steps=warmup_steps,
            learning_rate=learning_rate,
            fp16=torch.cuda.is_available(),
            logging_steps=logging_steps,
            save_steps=save_steps,
            save_strategy="steps",
            load_best_model_at_end=False,
            report_to=[],  # Disable wandb for now
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
        )
        
        # Train
        logger.info("Starting training...")
        trainer.train()
        
        # Save final model
        trainer.save_model()
        self.tokenizer.save_pretrained(self.output_dir)
        
        logger.info(f"Training completed! Model saved to: {self.output_dir}")
        
        return trainer
    
    def load_trained_model(self, model_path: str = None):
        """Load a trained model"""
        model_path = model_path or self.output_dir
        
        if not Path(model_path).exists():
            logger.error(f"Trained model not found: {model_path}")
            return False
            
        logger.info(f"Loading trained model from: {model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        
        logger.info("Trained model loaded successfully")
        return True
    
    def generate_reasoning(self, job_title: str, job_description: str, courses: List[str]) -> str:
        """Generate reasoning for course relevance"""
        if not self.model or not self.tokenizer:
            logger.error("Model not loaded. Please train or load model first.")
            return ""
        
        # Format course list
        course_list = "\n".join([f"- {course}" for course in courses])
        
        # Create prompt in the same format as training
        instruction = "You are an academic advisor helping students understand how their college courses relate to real-world career opportunities. Provide detailed, practical explanations."
        
        user_input = f"""Based on this job posting, explain why the following college courses are relevant and valuable:

**Job Title:** {job_title}

**Job Requirements:** {job_description[:400]}...

**Relevant Courses:**
{course_list}

**Question:** For each course listed above, provide a detailed explanation of:
1. How the course content directly applies to this job
2. What specific skills from the course are needed
3. Real-world examples of how this knowledge would be used in daily work

Please provide practical, specific reasoning for each course's relevance."""

        prompt = f"""<|instruction|>{instruction}<|endoftext|>
<|user|>{user_input}<|endoftext|>
<|assistant|>"""

        # Generate response
        inputs = self.tokenizer.encode(prompt, return_tensors="pt")
        
        if torch.cuda.is_available():
            inputs = inputs.to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=inputs.shape[1] + 300,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode response
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just the assistant's response
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1].strip()
        
        return response

def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Course Reasoning LLM")
    parser.add_argument("--model", default="microsoft/DialoGPT-medium", help="Base model name")
    parser.add_argument("--dataset", default="src/data/processed/course_reasoning_dataset.json", help="Dataset path")
    parser.add_argument("--output", default="models/course-reasoning-llm", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=5e-5, help="Learning rate")
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = CourseReasoningLLMTrainer(
        base_model_name=args.model,
        dataset_path=args.dataset,
        output_dir=args.output
    )
    
    # Train model
    trainer.train_model(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )
    
    # Test generation
    logger.info("Testing generation...")
    test_courses = [
        "Data Structures and Algorithms",
        "Database Management Systems", 
        "Software Engineering"
    ]
    
    test_job_title = "Software Engineer"
    test_job_desc = "We are looking for a software engineer to develop web applications using modern frameworks. Must have experience with databases, algorithms, and software development lifecycle."
    
    reasoning = trainer.generate_reasoning(test_job_title, test_job_desc, test_courses)
    logger.info(f"Generated reasoning:\n{reasoning}")

if __name__ == "__main__":
    main()
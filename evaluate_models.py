#!/usr/bin/env python3
"""
Standalone Career Embedding Model Evaluation Script

Run comprehensive quantitative evaluation on base vs fine-tuned models.
Includes STS metrics and retrieval quality metrics for CBF evaluation.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

import torch
import numpy as np
from sentence_transformers import SentenceTransformer
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from src.embeddings.dataset import load_career_dataset
from src.evaluation.metrics import CareerEmbeddingEvaluator

# Import improved categorization function
def extract_job_category(text):
    """Extract job category using improved MECE categorization."""
    text_lower = str(text).lower()
    
    # Improved MECE categories with better coverage
    categories = {
        # Specific programming languages/frameworks (check first for specificity)
        'java_ecosystem': ['java engineer', 'java developer', 'scala developer', 'scala engineer', 'spring', 'hibernate'],
        'cpp_ecosystem': ['c++', 'c/c++', 'cpp', 'c++ engineer', 'c++ developer'],
        'golang': ['golang', 'go developer', 'go engineer'],
        'dotnet': ['.net', 'c#', 'asp.net', 'dotnet'],
        
        # Web specialized roles
        'web_specialized': ['web analyst', 'web ui', 'mern stack', 'mean stack', 'lamp stack', 'pixijs'],
        
        # Core development categories
        'frontend': ['frontend', 'front-end', 'front end', 'react', 'vue', 'angular', 'javascript', 'typescript'],
        'backend': ['backend', 'back-end', 'back end', 'python developer', 'node', 'api developer', 'server'],
        'fullstack': ['full stack', 'fullstack', 'full-stack'],
        'mobile': ['android', 'ios', 'mobile', 'flutter', 'react native', 'swift', 'kotlin'],
        
        # Infrastructure & Operations
        'devops': ['devops', 'infrastructure', 'kubernetes', 'docker', 'aws', 'cloud', 'system reliability'],
        'database': ['database', 'db engineer', 'sql', 'bi developer', 'dba', 'database administrator'],
        'architecture': ['architect', 'solutions architect', 'system architect', 'software architect', 'enterprise architect'],
        
        # Quality & Testing
        'qa': ['qa', 'quality assurance', 'test', 'automation qa', 'manual qa', 'aqa'],
        
        # Data & Analytics
        'data': ['data scientist', 'data analyst', 'data engineer', 'machine learning', 'ml engineer', 'analytics', 'big data'],
        
        # Design & UX
        'design': ['ui/ux', 'designer', 'design', 'graphic designer', 'ux designer', 'ui designer'],
        
        # Management & Leadership
        'management': ['project manager', 'product manager', 'team lead', 'head of', 'director', 'cto', 'ceo', 'delivery manager', 'product owner'],
        
        # Business & Analysis
        'business': ['business analyst', 'business development', 'account manager', 'sales', 'analyst relations', 'finance specialist', 'finance analyst'],
        
        # Marketing & Growth
        'marketing': ['marketing', 'seo specialist', 'ppc manager', 'seo', 'digital marketing', 'content marketing', 'lead generator'],
        
        # HR & Recruiting
        'hr_recruiting': ['hr', 'recruiter', 'recruiting', 'human resources', 'hr generalist', 'hr brand'],
        
        # Security
        'security': ['security', 'cybersecurity', 'penetration test', 'information security'],
        
        # Gaming
        'game': ['game developer', 'unity', 'unreal', 'game designer'],
        
        # Content & Writing
        'content': ['content writer', 'technical writer', 'content', 'copywriter'],
        
        # Other Technical Support
        'other_tech': ['system administrator', 'network', 'support', 'it researcher']
    }
    
    # Find first matching category (order ensures MECE property)
    for category, keywords in categories.items():
        if any(keyword in text_lower for keyword in keywords):
            return category
    
    return 'other'


def main():
    parser = argparse.ArgumentParser(description="Evaluate career embedding models")
    parser.add_argument("--data-path", default="src/data/raw/djinni.parquet", 
                       help="Path to career dataset")
    parser.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2",
                       help="Base model path")
    parser.add_argument("--finetuned-model", default="models/career-embedding-simcse-v4",
                       help="Fine-tuned model path") 
    parser.add_argument("--output-dir", default="figure/analysis",
                       help="Output directory for results")
    parser.add_argument("--sample-size", type=int, default=3000,
                       help="Sample size for evaluation (to manage computation)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    # Set random seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print("Career Embedding Model Evaluation")
    print("=" * 50)
    print(f"Data: {args.data_path}")
    print(f"Base model: {args.base_model}")
    print(f"Fine-tuned model: {args.finetuned_model}")
    print(f"Sample size: {args.sample_size}")
    print("=" * 50)
    
    try:
        # Load dataset
        logger.info("Loading career dataset...")
        career_data = load_career_dataset(args.data_path)
        logger.info(f"Loaded {len(career_data['text'])} career records")
        
        # Sample for evaluation
        sample_size = min(args.sample_size, len(career_data['text']))
        indices = np.random.choice(len(career_data['text']), sample_size, replace=False)
        
        eval_texts = [career_data['text'][i] for i in indices]
        eval_categories = [extract_job_category(text) for text in eval_texts]
        
        logger.info(f"Using {len(eval_texts)} samples for evaluation")
        
        # Print category distribution
        from collections import Counter
        category_counts = Counter(eval_categories)
        logger.info("Category distribution in evaluation set:")
        for cat, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(eval_categories)) * 100
            logger.info(f"  {cat}: {count} ({percentage:.1f}%)")
        
        # Load models
        logger.info("Loading base model...")
        base_model = SentenceTransformer(args.base_model)
        
        logger.info("Loading fine-tuned model...")
        if not Path(args.finetuned_model).exists():
            raise FileNotFoundError(f"Fine-tuned model not found at {args.finetuned_model}")
        finetuned_model = SentenceTransformer(args.finetuned_model)
        
        # Initialize evaluator
        logger.info("Initializing evaluator...")
        evaluator = CareerEmbeddingEvaluator()
        
        # Run comprehensive evaluation
        logger.info("Running comprehensive model comparison...")
        results = evaluator.compare_models(
            base_model, 
            finetuned_model, 
            eval_texts, 
            eval_categories
        )
        
        # Display results
        display_results(results)
        
        # Save results
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        import json
        
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            elif hasattr(obj, 'item'):  # numpy scalar
                return obj.item()
            elif isinstance(obj, (np.float32, np.float64, np.int32, np.int64)):
                return float(obj) if 'float' in str(type(obj)) else int(obj)
            else:
                return obj
        
        json_results = convert_numpy_types(results)
        
        results_file = output_dir / "evaluation_results.json"
        with open(results_file, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        logger.info(f"Detailed results saved to {results_file}")
        
        # Create summary report
        create_summary_report(results, output_dir)
        
        logger.info("Evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise


def display_results(results):
    """Display evaluation results in a formatted way."""
    
    base_results = results['base_model_results']
    ft_results = results['finetuned_model_results']
    improvements = results['improvements']
    summary = results['comparison_summary']
    
    print("\\n" + "="*70)
    print("🧪 COMPREHENSIVE EVALUATION RESULTS")
    print("="*70)
    
    # STS Metrics
    print("\\n📊 SEMANTIC TEXTUAL SIMILARITY (STS) METRICS:")
    print("-" * 50)
    
    sts_metrics = [
        ('Spearman Correlation', 'spearman_correlation'),
        ('Pearson Correlation', 'pearson_correlation'),
        ('Cosine Similarity Gap', 'cosine_similarity_gap')
    ]
    
    for name, key in sts_metrics:
        base_val = base_results.get(key, 0)
        ft_val = ft_results.get(key, 0)
        improvement = improvements.get(f'{key}_improvement_%', 0)
        
        print(f"{name:.<30} Base: {base_val:7.4f} | Fine-tuned: {ft_val:7.4f} | {improvement:+6.1f}%")
    
    # Retrieval Metrics
    print("\\n🎯 RETRIEVAL QUALITY (CBF) METRICS:")
    print("-" * 50)
    
    retrieval_metrics = [
        ('Mean Reciprocal Rank (MRR)', 'mrr'),
        ('AUC (ROC-AUC)', 'auc'),
        ('Average Precision', 'average_precision'),
        ('Hit Rate@1', 'hit_rate@1'),
        ('Hit Rate@3', 'hit_rate@3'),
        ('Hit Rate@5', 'hit_rate@5'),
        ('Hit Rate@10', 'hit_rate@10')
    ]
    
    for name, key in retrieval_metrics:
        if key in base_results:
            base_val = base_results.get(key, 0)
            ft_val = ft_results.get(key, 0)
            improvement = improvements.get(f'{key}_improvement_%', 0)
            
            print(f"{name:.<30} Base: {base_val:7.4f} | Fine-tuned: {ft_val:7.4f} | {improvement:+6.1f}%")
    
    # Overall Summary
    print("\\n📈 OVERALL PERFORMANCE SUMMARY:")
    print("-" * 50)
    print(f"Improved metrics: {summary['improved_metrics']}")
    print(f"Degraded metrics: {summary['degraded_metrics']}")
    print(f"Overall improvement: {summary['overall_improvement']:+.2f}%")
    
    # Key improvements
    print("\\n🔝 TOP IMPROVEMENTS:")
    print("-" * 50)
    key_improvements = summary['key_improvements']
    
    # Sort by improvement
    sorted_improvements = sorted(
        key_improvements.items(), 
        key=lambda x: x[1]['improvement_%'], 
        reverse=True
    )
    
    for metric, data in sorted_improvements[:5]:
        improvement = data['improvement_%']
        print(f"{metric:.<25} {improvement:+6.1f}%")
    
    print("="*70)


def create_summary_report(results, output_dir):
    """Create a markdown summary report."""
    
    import pandas as pd
    
    base_results = results['base_model_results']
    ft_results = results['finetuned_model_results']
    improvements = results['improvements']
    summary = results['comparison_summary']
    
    report_content = f"""# Career Embedding Model Evaluation Report

Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## Summary

- **Evaluation samples**: {base_results['evaluation_size']:,}
- **Improved metrics**: {summary['improved_metrics']}
- **Degraded metrics**: {summary['degraded_metrics']}
- **Overall improvement**: {summary['overall_improvement']:+.2f}%

## Semantic Textual Similarity (STS) Metrics

| Metric | Base Model | Fine-tuned | Improvement |
|--------|------------|------------|-------------|
| Spearman Correlation | {base_results['spearman_correlation']:.4f} | {ft_results['spearman_correlation']:.4f} | {improvements.get('spearman_correlation_improvement_%', 0):+.2f}% |
| Pearson Correlation | {base_results['pearson_correlation']:.4f} | {ft_results['pearson_correlation']:.4f} | {improvements.get('pearson_correlation_improvement_%', 0):+.2f}% |
| Cosine Similarity Gap | {base_results['cosine_similarity_gap']:.4f} | {ft_results['cosine_similarity_gap']:.4f} | {improvements.get('cosine_similarity_gap_improvement_%', 0):+.2f}% |

## Retrieval Quality Metrics

| Metric | Base Model | Fine-tuned | Improvement |
|--------|------------|------------|-------------|
| Mean Reciprocal Rank (MRR) | {base_results['mrr']:.4f} | {ft_results['mrr']:.4f} | {improvements.get('mrr_improvement_%', 0):+.2f}% |
| AUC (ROC-AUC) | {base_results['auc']:.4f} | {ft_results['auc']:.4f} | {improvements.get('auc_improvement_%', 0):+.2f}% |
| Average Precision | {base_results['average_precision']:.4f} | {ft_results['average_precision']:.4f} | {improvements.get('average_precision_improvement_%', 0):+.2f}% |
| Hit Rate@5 | {base_results['hit_rate@5']:.4f} | {ft_results['hit_rate@5']:.4f} | {improvements.get('hit_rate@5_improvement_%', 0):+.2f}% |

## Interpretation

The evaluation compares the base model (sentence-transformers/all-MiniLM-L6-v2) with the fine-tuned career-specific model using:

1. **STS Metrics**: Measure how well similarity scores correlate with human judgment
2. **Retrieval Metrics**: Evaluate performance for content-based filtering applications

Higher values indicate better performance for all metrics.
"""
    
    report_file = output_dir / "evaluation_summary.md"
    with open(report_file, 'w') as f:
        f.write(report_content)
    
    logger.info(f"Summary report saved to {report_file}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Model Performance Comparison: Original vs SimCSE

This script compares the performance of the original career embedding model
with the new SimCSE-trained model to evaluate improvements.
"""

import os
import sys
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.embeddings.dataset import load_career_dataset


def load_models():
    """Load both models for comparison."""
    models = {}
    
    # Original model
    original_path = "models/career-embedding"
    if os.path.exists(original_path):
        try:
            models['original'] = SentenceTransformer(original_path)
            print(f"✅ Loaded original model: {original_path}")
        except Exception as e:
            print(f"❌ Could not load original model: {e}")
            models['original'] = None
    else:
        print(f"⚠️  Original model not found: {original_path}")
        models['original'] = None
    
    # SimCSE model
    simcse_path = "models/career-embedding-simcse-simple"
    if os.path.exists(simcse_path):
        try:
            models['simcse'] = SentenceTransformer(simcse_path)
            print(f"✅ Loaded SimCSE model: {simcse_path}")
        except Exception as e:
            print(f"❌ Could not load SimCSE model: {e}")
            models['simcse'] = None
    else:
        print(f"⚠️  SimCSE model not found: {simcse_path}")
        models['simcse'] = None
    
    # Base model fallback
    if models['original'] is None:
        try:
            models['base'] = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            print("📋 Loaded base model for comparison")
        except Exception as e:
            print(f"❌ Could not load base model: {e}")
            models['base'] = None
    
    return models


def create_test_sentences():
    """Create test sentences for career similarity evaluation."""
    return [
        # Similar job descriptions (should have high similarity)
        "Python developer with Django and Flask experience",
        "Senior Python engineer Django Flask backend development",
        
        "Frontend React developer JavaScript TypeScript",
        "React.js frontend engineer with TypeScript experience",
        
        "Data scientist machine learning Python pandas",
        "ML engineer data science Python scikit-learn",
        
        "DevOps engineer AWS Docker Kubernetes",
        "Cloud engineer AWS containerization Docker",
        
        # Different job categories (should have lower similarity)
        "Mobile developer iOS Swift native",
        "QA engineer automation testing selenium",
        "UI/UX designer Figma prototyping",
        "Project manager agile scrum",
        
        # Ukrainian career terms
        "Python розробник віддалено Київ",
        "Фронтенд програміст React Vue.js",
        "Дата сайентіст машинне навчання",
    ]


def evaluate_similarity_quality(embeddings, test_sentences):
    """
    Evaluate the quality of similarities by checking if related jobs
    have higher similarity than unrelated jobs.
    """
    
    similarities = cosine_similarity(embeddings)
    
    # Define related pairs (should have high similarity)
    related_pairs = [
        (0, 1),  # Python developers
        (2, 3),  # Frontend React developers  
        (4, 5),  # Data scientists
        (6, 7),  # DevOps engineers
        (12, 13),  # Ukrainian developers
    ]
    
    # Define unrelated pairs (should have lower similarity)
    unrelated_pairs = [
        (0, 8),   # Python dev vs Mobile dev
        (2, 9),   # React dev vs QA engineer
        (4, 10),  # Data scientist vs UI/UX
        (6, 11),  # DevOps vs Project manager
        (0, 11),  # Python dev vs Project manager
    ]
    
    # Calculate average similarities
    related_sims = [similarities[i, j] for i, j in related_pairs]
    unrelated_sims = [similarities[i, j] for i, j in unrelated_pairs]
    
    avg_related = np.mean(related_sims)
    avg_unrelated = np.mean(unrelated_sims)
    separation = avg_related - avg_unrelated
    
    return {
        'avg_related_similarity': avg_related,
        'avg_unrelated_similarity': avg_unrelated,
        'separation_score': separation,
        'related_similarities': related_sims,
        'unrelated_similarities': unrelated_sims,
        'all_similarities': similarities
    }


def compare_models():
    """Compare performance between models."""
    
    print("🔍 Model Performance Comparison")
    print("=" * 50)
    
    # Load models
    models = load_models()
    
    # Check if we have models to compare
    available_models = {k: v for k, v in models.items() if v is not None}
    if len(available_models) < 2:
        print("❌ Need at least 2 models for comparison")
        return
    
    print(f"📊 Comparing {len(available_models)} models:")
    for name in available_models.keys():
        print(f"  - {name}")
    
    # Create test sentences
    test_sentences = create_test_sentences()
    print(f"\n🧪 Using {len(test_sentences)} test sentences")
    
    # Generate embeddings for each model
    results = {}
    
    for name, model in available_models.items():
        print(f"\n🔄 Processing {name} model...")
        
        try:
            # Generate embeddings
            embeddings = model.encode(test_sentences, show_progress_bar=True)
            
            # Evaluate similarity quality
            eval_results = evaluate_similarity_quality(embeddings, test_sentences)
            
            results[name] = {
                'embeddings': embeddings,
                'evaluation': eval_results
            }
            
            print(f"✅ {name} model evaluation completed")
            print(f"   Related similarity: {eval_results['avg_related_similarity']:.4f}")
            print(f"   Unrelated similarity: {eval_results['avg_unrelated_similarity']:.4f}")
            print(f"   Separation score: {eval_results['separation_score']:.4f}")
            
        except Exception as e:
            print(f"❌ Error processing {name} model: {e}")
    
    # Compare results
    print("\n" + "=" * 50)
    print("📈 COMPARISON RESULTS")
    print("=" * 50)
    
    if len(results) >= 2:
        model_names = list(results.keys())
        
        print(f"\n📊 Similarity Quality Metrics:")
        print(f"{'Model':<15} {'Related':<10} {'Unrelated':<12} {'Separation':<12}")
        print("-" * 50)
        
        for name in model_names:
            eval_data = results[name]['evaluation']
            print(f"{name:<15} {eval_data['avg_related_similarity']:<10.4f} "
                  f"{eval_data['avg_unrelated_similarity']:<12.4f} "
                  f"{eval_data['separation_score']:<12.4f}")
        
        # Find best model
        best_model = max(model_names, 
                        key=lambda x: results[x]['evaluation']['separation_score'])
        
        print(f"\n🏆 Best model: {best_model}")
        print(f"   Highest separation score: {results[best_model]['evaluation']['separation_score']:.4f}")
        
        # Calculate improvement
        if 'simcse' in results and 'original' in results:
            simcse_score = results['simcse']['evaluation']['separation_score']
            original_score = results['original']['evaluation']['separation_score'] 
            improvement = simcse_score - original_score
            improvement_pct = (improvement / abs(original_score)) * 100 if original_score != 0 else 0
            
            print(f"\n📈 SimCSE vs Original:")
            print(f"   Improvement: {improvement:+.4f} ({improvement_pct:+.2f}%)")
            
            if improvement > 0:
                print(f"   ✅ SimCSE shows better performance!")
            else:
                print(f"   ⚠️  SimCSE shows worse performance")
        
        elif 'simcse' in results and 'base' in results:
            simcse_score = results['simcse']['evaluation']['separation_score']
            base_score = results['base']['evaluation']['separation_score']
            improvement = simcse_score - base_score
            improvement_pct = (improvement / abs(base_score)) * 100 if base_score != 0 else 0
            
            print(f"\n📈 SimCSE vs Base:")
            print(f"   Improvement: {improvement:+.4f} ({improvement_pct:+.2f}%)")
    
    # Save detailed results
    save_detailed_results(results, test_sentences)
    
    return results


def save_detailed_results(results, test_sentences):
    """Save detailed comparison results."""
    
    print(f"\n💾 Saving detailed results...")
    
    try:
        # Create results directory
        results_dir = Path("figure/model_comparison")
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Save test sentences
        with open(results_dir / "test_sentences.txt", "w", encoding="utf-8") as f:
            for i, sentence in enumerate(test_sentences):
                f.write(f"{i:2d}: {sentence}\n")
        
        # Save similarity matrices
        for model_name, model_results in results.items():
            similarities = model_results['evaluation']['all_similarities']
            
            # Save as CSV
            pd.DataFrame(similarities).to_csv(
                results_dir / f"{model_name}_similarities.csv", 
                index=False
            )
            
            # Create heatmap
            plt.figure(figsize=(12, 10))
            sns.heatmap(similarities, 
                       annot=True, 
                       fmt='.3f', 
                       cmap='viridis',
                       square=True)
            plt.title(f'{model_name.upper()} Model - Similarity Matrix')
            plt.tight_layout()
            plt.savefig(results_dir / f"{model_name}_heatmap.png", dpi=150, bbox_inches='tight')
            plt.close()
        
        # Save comparison summary
        summary_data = []
        for model_name, model_results in results.items():
            eval_data = model_results['evaluation']
            summary_data.append({
                'model': model_name,
                'avg_related_similarity': eval_data['avg_related_similarity'],
                'avg_unrelated_similarity': eval_data['avg_unrelated_similarity'],
                'separation_score': eval_data['separation_score']
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(results_dir / "comparison_summary.csv", index=False)
        
        print(f"✅ Results saved to: {results_dir}")
        
    except Exception as e:
        print(f"❌ Error saving results: {e}")


def main():
    """Main comparison function."""
    
    print("🚀 Career Embedding Model Comparison")
    print("🎯 Evaluating SimCSE vs Original Training Methods")
    print()
    
    # Check virtual environment
    if '.venv' not in sys.executable:
        print("⚠️  Warning: Virtual environment may not be activated")
        print("💡 Run: .venv\\Scripts\\Activate.ps1")
        print()
    
    try:
        results = compare_models()
        
        if results:
            print("\n🎉 Model comparison completed successfully!")
            print("📁 Detailed results saved to: figure/model_comparison/")
            print("\n💡 Next steps:")
            print("1. Review the similarity matrices and heatmaps")
            print("2. Check which model better separates related vs unrelated jobs")
            print("3. Consider training with larger datasets if needed")
            print("4. Run create_analysis_report.py for comprehensive analysis")
            
        return True
        
    except Exception as e:
        print(f"❌ Comparison failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    if not success:
        print("\n😞 Model comparison failed. Check error messages above.")
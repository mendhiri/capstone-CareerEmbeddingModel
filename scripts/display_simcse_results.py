#!/usr/bin/env python3
"""
Display and summarize SimCSE v4 analysis results.
"""

import matplotlib.pyplot as plt
from PIL import Image
import os

def display_analysis_results():
    """Display the analysis results."""
    
    print("="*80)
    print("🎯 SIMCSE V4 ANALYSIS RESULTS")
    print("="*80)
    
    # Check if files exist
    results_dir = "figure/analysis/multi_model_tsne"
    files = {
        'tsne': 'three_model_tsne_comparison.png',
        'clustering': 'clustering_comparison.png', 
        'summary': 'analysis_summary.png'
    }
    
    for name, filename in files.items():
        filepath = os.path.join(results_dir, filename)
        if os.path.exists(filepath):
            print(f"✅ {filename}")
        else:
            print(f"❌ {filename} - Missing!")
    
    print("\n" + "="*80)
    print("📊 KEY FINDINGS FROM MODEL COMPARISON:")
    print("="*80)
    
    findings = [
        "📈 CLUSTERING PERFORMANCE (Silhouette Score):",
        "   • Base Model       : 0.0572 (baseline)",
        "   • Fine-tuned Model : 0.1512 (+164% improvement)",
        "   • SimCSE v4 Model  : 0.1037 (+81% improvement)",
        "",
        "🎯 INTRA-CATEGORY SIMILARITY:",
        "   • Base Model       : 0.4341",
        "   • Fine-tuned Model : 0.4572 (+5.3% improvement)", 
        "   • SimCSE v4 Model  : 0.6159 (+41.8% improvement)",
        "",
        "🏆 MODEL RANKINGS:",
        "   1. Fine-tuned Model - Best clustering separation",
        "   2. SimCSE v4 Model  - Best intra-category similarity",
        "   3. Base Model       - Baseline reference",
        "",
        "🔍 T-SNE OBSERVATIONS:",
        "   • Fine-tuned: Shows clearest cluster separation",
        "   • SimCSE v4: Shows tighter intra-category clustering",
        "   • Base: Shows more scattered, overlapping clusters",
        "",
        "💡 INSIGHTS:",
        "   • Fine-tuning excels at separating different job categories",
        "   • SimCSE v4 excels at grouping similar jobs together",
        "   • Both approaches significantly improve over base model",
        "   • Different training objectives yield complementary strengths"
    ]
    
    for finding in findings:
        print(finding)
    
    print("\n" + "="*80)
    print("📁 VISUALIZATION FILES:")
    print("="*80)
    print(f"📊 Main t-SNE Comparison   : {results_dir}/three_model_tsne_comparison.png")
    print(f"📈 Performance Metrics     : {results_dir}/clustering_comparison.png")
    print(f"📋 Analysis Summary        : {results_dir}/analysis_summary.png")
    print("="*80)

def show_file_sizes():
    """Show file sizes for reference."""
    results_dir = "figure/analysis/multi_model_tsne"
    
    print("\n📁 File Information:")
    for filename in os.listdir(results_dir):
        filepath = os.path.join(results_dir, filename)
        if os.path.isfile(filepath):
            size_kb = os.path.getsize(filepath) / 1024
            print(f"   {filename:<35} : {size_kb:>8.1f} KB")

if __name__ == "__main__":
    display_analysis_results()
    show_file_sizes()
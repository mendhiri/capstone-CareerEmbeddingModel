#!/usr/bin/env python3
"""
Create final summary visualization of fine-tuning results.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Set style
plt.style.use('default')
sns.set_palette("Set2")

def create_final_summary():
    """Create final summary infographic."""
    
    # Key results
    results = {
        'silhouette_base': 0.0325,
        'silhouette_ft': 0.1105,
        'improvement': 0.0780,
        'correlation': 0.5445,
        'test_samples': 14189,
        'categories': 41
    }
    
    # Category improvements
    category_data = {
        'iOS': +0.015,
        'QA': -0.004,
        'Java': -0.006,
        'Project Manager': -0.012,
        'HR': -0.028,
        'Design': -0.030,
        'Sales': -0.042,
        'Support': -0.074,
        'JavaScript': -0.158,
        'Other': -0.239
    }
    
    # Create figure
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Title
    fig.suptitle('🎯 FINE-TUNING EVALUATION RESULTS\nContrastive Learning for Career Embeddings', 
                fontsize=20, fontweight='bold', y=0.95)
    
    # Plot 1: Main improvement metric
    ax1 = fig.add_subplot(gs[0, 0])
    improvement_pct = results['improvement'] * 100 / results['silhouette_base']
    
    bars = ax1.bar(['Base Model', 'Fine-tuned'], 
                   [results['silhouette_base'], results['silhouette_ft']], 
                   color=['#FF6B6B', '#4ECDC4'], alpha=0.8)
    
    for bar, value in zip(bars, [results['silhouette_base'], results['silhouette_ft']]):
        height = bar.get_height()
        ax1.annotate(f'{value:.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    ax1.set_title('Silhouette Score Improvement', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Silhouette Score')
    ax1.grid(axis='y', alpha=0.3)
    ax1.text(0.5, 0.5, f'+{improvement_pct:.1f}%', transform=ax1.transAxes, 
             ha='center', va='center', fontsize=16, fontweight='bold', 
             bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.7))
    
    # Plot 2: Key metrics
    ax2 = fig.add_subplot(gs[0, 1])
    metrics = ['Silhouette\nImprovement', 'Embedding\nCorrelation']
    values = [results['improvement'], results['correlation']]
    colors = ['green', 'blue']
    
    bars = ax2.bar(metrics, values, color=colors, alpha=0.7)
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax2.annotate(f'{value:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    ax2.set_title('Key Performance Metrics', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Score')
    ax2.grid(axis='y', alpha=0.3)
    
    # Plot 3: Dataset info
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.text(0.5, 0.8, '📊 DATASET INFO', ha='center', fontsize=14, fontweight='bold', transform=ax3.transAxes)
    ax3.text(0.5, 0.6, f'Test Samples: {results["test_samples"]:,}', ha='center', fontsize=12, transform=ax3.transAxes)
    ax3.text(0.5, 0.4, f'Job Categories: {results["categories"]}', ha='center', fontsize=12, transform=ax3.transAxes)
    ax3.text(0.5, 0.2, 'Embedding Dim: 384', ha='center', fontsize=12, transform=ax3.transAxes)
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis('off')
    ax3.add_patch(plt.Rectangle((0.1, 0.1), 0.8, 0.8, fill=False, edgecolor='black', linewidth=2))
    
    # Plot 4: Category changes (spanning 2 columns)
    ax4 = fig.add_subplot(gs[1, :2])
    categories = list(category_data.keys())
    changes = list(category_data.values())
    colors = ['green' if c > 0 else 'red' if c < -0.05 else 'orange' for c in changes]
    
    bars = ax4.barh(categories, changes, color=colors, alpha=0.7)
    ax4.set_xlabel('Change in Intra-Category Similarity')
    ax4.set_title('Category-Specific Changes', fontsize=14, fontweight='bold')
    ax4.axvline(x=0, color='black', linestyle='-', alpha=0.5)
    ax4.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for bar, change in zip(bars, changes):
        width = bar.get_width()
        ax4.annotate(f'{change:+.3f}',
                    xy=(width, bar.get_y() + bar.get_height() / 2),
                    xytext=(5 if width >= 0 else -5, 0), textcoords="offset points",
                    ha='left' if width >= 0 else 'right', va='center', fontsize=9, fontweight='bold')
    
    # Plot 5: Summary text
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.text(0.5, 0.9, '✅ SUCCESS INDICATORS', ha='center', fontsize=12, fontweight='bold', transform=ax5.transAxes)
    ax5.text(0.1, 0.75, '• Better clustering (+240%)', fontsize=10, transform=ax5.transAxes)
    ax5.text(0.1, 0.65, '• Semantic restructuring', fontsize=10, transform=ax5.transAxes)
    ax5.text(0.1, 0.55, '• Maintained meaning', fontsize=10, transform=ax5.transAxes)
    ax5.text(0.1, 0.45, '• Category separation', fontsize=10, transform=ax5.transAxes)
    
    ax5.text(0.5, 0.3, '🎖️ CONCLUSION', ha='center', fontsize=12, fontweight='bold', transform=ax5.transAxes)
    ax5.text(0.1, 0.15, 'Contrastive fine-tuning', fontsize=10, transform=ax5.transAxes)
    ax5.text(0.1, 0.05, 'SUCCESSFULLY improved', fontsize=10, transform=ax5.transAxes)
    ax5.text(0.1, -0.05, 'semantic structure!', fontsize=10, transform=ax5.transAxes)
    ax5.set_xlim(0, 1)
    ax5.set_ylim(0, 1)
    ax5.axis('off')
    
    # Plot 6: Training info (spanning full width)
    ax6 = fig.add_subplot(gs[2, :])
    ax6.text(0.5, 0.8, '🔧 TRAINING CONFIGURATION', ha='center', fontsize=14, fontweight='bold', transform=ax6.transAxes)
    
    training_info = [
        "Base Model: sentence-transformers/all-MiniLM-L6-v2",
        "Loss Function: MultipleNegativesRankingLoss",
        "Temperature: 0.05 (contrastive scaling)",
        "Training: 3 epochs, 117K examples",
        "Evaluation: Spearman correlation improved from 0.66 → 0.67"
    ]
    
    for i, info in enumerate(training_info):
        y_pos = 0.6 - i * 0.1
        ax6.text(0.1, y_pos, f"• {info}", fontsize=11, transform=ax6.transAxes)
    
    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 1)
    ax6.axis('off')
    ax6.add_patch(plt.Rectangle((0.05, 0.05), 0.9, 0.9, fill=False, edgecolor='gray', linewidth=1))
    
    # Save
    output_path = "figure/analysis/FINAL_SUMMARY.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print("="*60)
    print("🎉 FINAL SUMMARY CREATED!")
    print("="*60)
    print(f"📊 Saved: {output_path}")
    print("\n🎯 Key Results Summary:")
    print(f"   ✅ Clustering improvement: +{improvement_pct:.1f}%")
    print(f"   📈 Silhouette score: {results['silhouette_base']:.4f} → {results['silhouette_ft']:.4f}")
    print(f"   🔗 Space correlation: {results['correlation']:.1%}")
    print(f"   📊 Test samples: {results['test_samples']:,}")
    print(f"   📂 Categories analyzed: {results['categories']}")
    
    print("\n✨ Fine-tuning dengan contrastive learning BERHASIL!")

if __name__ == "__main__":
    create_final_summary()
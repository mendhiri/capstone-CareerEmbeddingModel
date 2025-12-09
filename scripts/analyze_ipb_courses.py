#!/usr/bin/env python3
"""
Analysis of IPB course embeddings and their semantic alignment with job descriptions.
Cross-domain semantic analysis: Academic courses vs Industry jobs.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from scipy.spatial.distance import cosine
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Set style
plt.style.use('default')
sns.set_palette("Set2")

class IPBCourseAnalyzer:
    """Analyzer for IPB course embeddings and job alignment."""
    
    def __init__(self):
        self.data_dir = "src/data"
        self.processed_dir = "src/data/processed"
        self.output_dir = "figure/analysis/ipb_course_analysis"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Load data
        self.load_data()
        
    def load_data(self):
        """Load course data, job data, and embeddings."""
        print("📚 Loading IPB course data...")
        
        # Load IPB course data with encoding handling
        try:
            self.course_df = pd.read_csv(f"{self.data_dir}/raw/ipb_mk.csv", encoding='utf-8')
        except UnicodeDecodeError:
            self.course_df = pd.read_csv(f"{self.data_dir}/raw/ipb_mk.csv", encoding='latin-1')
        
        print(f"   • Course data: {len(self.course_df)} courses")
        print(f"   • Departments: {self.course_df['Departemen'].nunique()}")
        print(f"   • Course categories: {self.course_df['Kategori Mata Kuliah'].nunique()}")
        
        # Load job test data
        self.job_df = pd.read_pickle(f"{self.processed_dir}/test_split.pkl")
        print(f"   • Job data: {len(self.job_df)} jobs")
        
        # Load embeddings
        try:
            self.base_course_embeddings = np.load(f"{self.processed_dir}/base_course_embeddings.npy")
            self.ft_course_embeddings = np.load(f"{self.processed_dir}/finetuned_course_embeddings.npy")
            self.base_job_embeddings = np.load(f"{self.processed_dir}/base_job_embeddings.npy")
            self.ft_job_embeddings = np.load(f"{self.processed_dir}/finetuned_job_embeddings.npy")
            
            print(f"   • Course embeddings shape: {self.base_course_embeddings.shape}")
            print(f"   • Job embeddings shape: {self.base_job_embeddings.shape}")
        except FileNotFoundError as e:
            print(f"   ❌ Missing embedding file: {e}")
            print("   Please run embedding generation first!")
            sys.exit(1)
    
    def analyze_course_distribution(self):
        """Analyze distribution of IPB courses."""
        print("\n📊 Analyzing course distribution...")
        
        # Create figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Department distribution
        dept_counts = self.course_df['Departemen'].value_counts().head(12)
        ax1.barh(dept_counts.index[::-1], dept_counts.values[::-1], color='skyblue', alpha=0.8)
        ax1.set_title('Course Distribution by Department', fontweight='bold')
        ax1.set_xlabel('Number of Courses')
        
        # Add value labels
        for i, v in enumerate(dept_counts.values[::-1]):
            ax1.text(v + 0.5, i, str(v), va='center', fontweight='bold')
        
        # Plot 2: Course category distribution
        cat_counts = self.course_df['Kategori Mata Kuliah'].value_counts()
        colors = plt.cm.Set3(np.linspace(0, 1, len(cat_counts)))
        ax2.pie(cat_counts.values, labels=cat_counts.index, autopct='%1.1f%%', 
                colors=colors, startangle=90)
        ax2.set_title('Course Categories Distribution', fontweight='bold')
        
        # Plot 3: Semester distribution
        sem_counts = self.course_df['Semester'].value_counts().sort_index()
        bars = ax3.bar(sem_counts.index.astype(str), sem_counts.values, 
                      color='lightgreen', alpha=0.8)
        ax3.set_title('Courses by Semester', fontweight='bold')
        ax3.set_xlabel('Semester')
        ax3.set_ylabel('Number of Courses')
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax3.annotate(f'{int(height)}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontweight='bold')
        
        # Plot 4: Course name length analysis
        self.course_df['name_length'] = self.course_df['Nama Mata Kuliah'].str.len()
        self.course_df['desc_length'] = self.course_df['Deskripsi'].fillna('').str.len()
        
        ax4.scatter(self.course_df['name_length'], self.course_df['desc_length'], 
                   alpha=0.6, color='coral')
        ax4.set_xlabel('Course Name Length (chars)')
        ax4.set_ylabel('Description Length (chars)')
        ax4.set_title('Course Name vs Description Length', fontweight='bold')
        
        plt.tight_layout()
        plt.suptitle('IPB Course Dataset Analysis', fontsize=16, fontweight='bold', y=1.02)
        
        # Save plot
        plot_path = f"{self.output_dir}/course_distribution.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Saved: {plot_path}")
        
    def create_course_embedding_visualization(self):
        """Create t-SNE visualization of course embeddings."""
        print("\n🎨 Creating course embedding visualization...")
        
        # Prepare data for t-SNE (sample if too large)
        n_courses = len(self.course_df)
        sample_size = min(400, n_courses)  # All courses since they're only 420
        
        if sample_size < n_courses:
            sample_indices = np.random.choice(n_courses, sample_size, replace=False)
            sample_courses = self.course_df.iloc[sample_indices]
            sample_base_emb = self.base_course_embeddings[sample_indices]
            sample_ft_emb = self.ft_course_embeddings[sample_indices]
        else:
            sample_courses = self.course_df
            sample_base_emb = self.base_course_embeddings
            sample_ft_emb = self.ft_course_embeddings
        
        # Get department colors
        departments = sample_courses['Departemen'].unique()
        colors = plt.cm.tab20(np.linspace(0, 1, len(departments)))
        dept_colors = dict(zip(departments, colors))
        
        # Compute t-SNE
        print("   • Computing t-SNE for base model...")
        tsne1 = TSNE(n_components=2, random_state=42, perplexity=min(30, sample_size//4))
        base_tsne = tsne1.fit_transform(sample_base_emb)
        
        print("   • Computing t-SNE for fine-tuned model...")
        tsne2 = TSNE(n_components=2, random_state=42, perplexity=min(30, sample_size//4))
        ft_tsne = tsne2.fit_transform(sample_ft_emb)
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Plot base model
        for dept in departments[:10]:  # Top 10 departments
            mask = sample_courses['Departemen'] == dept
            if mask.sum() > 0:
                ax1.scatter(base_tsne[mask, 0], base_tsne[mask, 1], 
                           c=[dept_colors[dept]], label=f'{dept} ({mask.sum()})', 
                           alpha=0.7, s=30)
        
        ax1.set_title('Base Model - Course Embeddings (t-SNE)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('t-SNE 1')
        ax1.set_ylabel('t-SNE 2')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        
        # Plot fine-tuned model
        for dept in departments[:10]:  # Top 10 departments
            mask = sample_courses['Departemen'] == dept
            if mask.sum() > 0:
                ax2.scatter(ft_tsne[mask, 0], ft_tsne[mask, 1], 
                           c=[dept_colors[dept]], label=f'{dept} ({mask.sum()})', 
                           alpha=0.7, s=30)
        
        ax2.set_title('Fine-tuned Model - Course Embeddings (t-SNE)', fontsize=14, fontweight='bold')
        ax2.set_xlabel('t-SNE 1')
        ax2.set_ylabel('t-SNE 2')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        
        plt.suptitle(f'IPB Course Embedding Space Comparison (n={sample_size})', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save
        plot_path = f"{self.output_dir}/course_embedding_tsne.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Saved: {plot_path}")
        
    def analyze_course_job_alignment(self):
        """Analyze semantic alignment between courses and jobs."""
        print("\n🔗 Analyzing course-job semantic alignment...")
        
        # Sample jobs for analysis (top categories)
        job_categories = self.job_df['Primary Keyword'].value_counts().head(8)
        
        # Calculate average embeddings for each job category
        job_category_embeddings_base = {}
        job_category_embeddings_ft = {}
        
        for category in job_categories.index:
            cat_mask = self.job_df['Primary Keyword'] == category
            job_category_embeddings_base[category] = np.mean(self.base_job_embeddings[cat_mask], axis=0)
            job_category_embeddings_ft[category] = np.mean(self.ft_job_embeddings[cat_mask], axis=0)
        
        # Calculate average embeddings for each course department
        course_dept_embeddings_base = {}
        course_dept_embeddings_ft = {}
        
        top_depts = self.course_df['Departemen'].value_counts().head(8).index
        for dept in top_depts:
            dept_mask = self.course_df['Departemen'] == dept
            course_dept_embeddings_base[dept] = np.mean(self.base_course_embeddings[dept_mask], axis=0)
            course_dept_embeddings_ft[dept] = np.mean(self.ft_course_embeddings[dept_mask], axis=0)
        
        # Calculate similarity matrices
        base_similarity_matrix = self._calculate_cross_similarity(
            course_dept_embeddings_base, job_category_embeddings_base
        )
        ft_similarity_matrix = self._calculate_cross_similarity(
            course_dept_embeddings_ft, job_category_embeddings_ft
        )
        
        # Create heatmaps
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Base model heatmap
        sns.heatmap(base_similarity_matrix, 
                   xticklabels=list(job_category_embeddings_base.keys()),
                   yticklabels=list(course_dept_embeddings_base.keys()),
                   annot=True, fmt='.3f', cmap='viridis', ax=ax1, cbar_kws={'shrink': .8})
        ax1.set_title('Base Model: Course-Job Semantic Similarity', fontweight='bold')
        ax1.set_xlabel('Job Categories')
        ax1.set_ylabel('Course Departments')
        
        # Fine-tuned model heatmap
        sns.heatmap(ft_similarity_matrix, 
                   xticklabels=list(job_category_embeddings_ft.keys()),
                   yticklabels=list(course_dept_embeddings_ft.keys()),
                   annot=True, fmt='.3f', cmap='viridis', ax=ax2, cbar_kws={'shrink': .8})
        ax2.set_title('Fine-tuned Model: Course-Job Semantic Similarity', fontweight='bold')
        ax2.set_xlabel('Job Categories')
        ax2.set_ylabel('Course Departments')
        
        plt.tight_layout()
        
        # Save
        plot_path = f"{self.output_dir}/course_job_alignment.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Saved: {plot_path}")
        
        # Find most aligned course-job pairs
        self._analyze_top_alignments(base_similarity_matrix, ft_similarity_matrix, 
                                   list(course_dept_embeddings_base.keys()),
                                   list(job_category_embeddings_base.keys()))
        
        return base_similarity_matrix, ft_similarity_matrix
    
    def _calculate_cross_similarity(self, course_embeddings, job_embeddings):
        """Calculate cross-domain similarity matrix."""
        courses = list(course_embeddings.keys())
        jobs = list(job_embeddings.keys())
        
        similarity_matrix = np.zeros((len(courses), len(jobs)))
        
        for i, course in enumerate(courses):
            for j, job in enumerate(jobs):
                sim = 1 - cosine(course_embeddings[course], job_embeddings[job])
                similarity_matrix[i, j] = sim
        
        return similarity_matrix
    
    def _analyze_top_alignments(self, base_sim, ft_sim, courses, jobs):
        """Analyze top course-job alignments."""
        print("\n📈 Top Course-Job Semantic Alignments:")
        print("-" * 60)
        
        # Find top alignments in fine-tuned model
        ft_flat = ft_sim.flatten()
        top_indices = np.argsort(ft_flat)[-10:][::-1]  # Top 10
        
        print("FINE-TUNED MODEL - Top 10 Alignments:")
        for idx in top_indices:
            row, col = np.unravel_index(idx, ft_sim.shape)
            course = courses[row]
            job = jobs[col]
            ft_score = ft_sim[row, col]
            base_score = base_sim[row, col]
            improvement = ft_score - base_score
            
            print(f"   {course[:25]:25} ↔ {job:15} | "
                  f"Base: {base_score:.3f} → FT: {ft_score:.3f} ({improvement:+.3f})")
    
    def analyze_course_categories(self):
        """Analyze course category similarities."""
        print("\n📚 Analyzing course category similarities...")
        
        # Get course categories
        categories = self.course_df['Kategori Mata Kuliah'].unique()
        
        # Calculate average embeddings for each category
        cat_embeddings_base = {}
        cat_embeddings_ft = {}
        
        for category in categories:
            cat_mask = self.course_df['Kategori Mata Kuliah'] == category
            if cat_mask.sum() > 1:  # Only categories with multiple courses
                cat_embeddings_base[category] = np.mean(self.base_course_embeddings[cat_mask], axis=0)
                cat_embeddings_ft[category] = np.mean(self.ft_course_embeddings[cat_mask], axis=0)
        
        # Calculate category similarity matrices
        base_cat_sim = self._calculate_category_similarity(cat_embeddings_base)
        ft_cat_sim = self._calculate_category_similarity(cat_embeddings_ft)
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
        
        category_names = list(cat_embeddings_base.keys())
        
        # Base model
        sns.heatmap(base_cat_sim, xticklabels=category_names, yticklabels=category_names,
                   annot=True, fmt='.3f', cmap='coolwarm', ax=ax1, cbar_kws={'shrink': .8})
        ax1.set_title('Base Model: Course Category Similarity', fontweight='bold')
        
        # Fine-tuned model
        sns.heatmap(ft_cat_sim, xticklabels=category_names, yticklabels=category_names,
                   annot=True, fmt='.3f', cmap='coolwarm', ax=ax2, cbar_kws={'shrink': .8})
        ax2.set_title('Fine-tuned Model: Course Category Similarity', fontweight='bold')
        
        plt.tight_layout()
        
        # Save
        plot_path = f"{self.output_dir}/course_category_similarity.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Saved: {plot_path}")
        
    def _calculate_category_similarity(self, category_embeddings):
        """Calculate similarity matrix for categories."""
        categories = list(category_embeddings.keys())
        n = len(categories)
        similarity_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i == j:
                    similarity_matrix[i, j] = 1.0
                else:
                    sim = 1 - cosine(category_embeddings[categories[i]], 
                                   category_embeddings[categories[j]])
                    similarity_matrix[i, j] = sim
        
        return similarity_matrix
    
    def run_complete_analysis(self):
        """Run complete IPB course analysis."""
        print("="*60)
        print("📚 IPB COURSE EMBEDDING ANALYSIS")
        print("="*60)
        
        # 1. Course distribution analysis
        self.analyze_course_distribution()
        
        # 2. Course embedding visualization
        self.create_course_embedding_visualization()
        
        # 3. Course-job alignment analysis
        base_sim, ft_sim = self.analyze_course_job_alignment()
        
        # 4. Course category analysis
        self.analyze_course_categories()
        
        print("\n" + "="*60)
        print("✅ IPB COURSE ANALYSIS COMPLETED!")
        print("="*60)
        print(f"📁 Output directory: {self.output_dir}/")
        print("📊 Generated files:")
        print(f"   • course_distribution.png - Course dataset overview")
        print(f"   • course_embedding_tsne.png - Course embedding visualization")
        print(f"   • course_job_alignment.png - Academic-Industry semantic alignment")
        print(f"   • course_category_similarity.png - Course category relationships")
        
        print(f"\n🎓 Course Analysis Summary:")
        print(f"   • Total courses: {len(self.course_df)}")
        print(f"   • Departments: {self.course_df['Departemen'].nunique()}")
        print(f"   • Categories: {self.course_df['Kategori Mata Kuliah'].nunique()}")
        print(f"   • Cross-domain alignment analysis completed!")
        
        return {
            'base_similarity': base_sim,
            'finetuned_similarity': ft_sim,
            'course_count': len(self.course_df),
            'department_count': self.course_df['Departemen'].nunique(),
            'category_count': self.course_df['Kategori Mata Kuliah'].nunique()
        }

if __name__ == "__main__":
    analyzer = IPBCourseAnalyzer()
    results = analyzer.run_complete_analysis()
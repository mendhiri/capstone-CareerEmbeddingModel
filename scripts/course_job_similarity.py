#!/usr/bin/env python3
"""
Simple analysis of IPB course similarity to jobs.
Find top 5 most similar jobs for each IPB course.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from sentence_transformers import SentenceTransformer

class CourseJobSimilarityAnalyzer:
    """Analyze similarity between IPB courses and job descriptions."""
    
    def __init__(self):
        self.data_dir = "src/data"
        self.output_dir = "figure/analysis/course_job_similarity"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Load data
        self.load_data()
        
    def load_data(self):
        """Load course and job data."""
        print("📚 Loading data...")
        
        # Load IPB course data
        try:
            self.course_df = pd.read_csv(f"{self.data_dir}/raw/ipb_mk.csv", encoding='utf-8')
        except UnicodeDecodeError:
            self.course_df = pd.read_csv(f"{self.data_dir}/raw/ipb_mk.csv", encoding='latin-1')
        
        # Clean course data
        self.course_df = self.course_df.dropna(subset=['Nama Mata Kuliah']).copy()
        print(f"   • IPB courses: {len(self.course_df)}")
        
        # Load job test data (sample for analysis)
        job_df_full = pd.read_pickle(f"{self.data_dir}/processed/test_split.pkl")
        
        # Sample jobs (500 from each major category for speed)
        top_categories = job_df_full['Primary Keyword'].value_counts().head(10).index
        sampled_jobs = []
        
        for category in top_categories:
            cat_jobs = job_df_full[job_df_full['Primary Keyword'] == category].sample(
                min(50, len(job_df_full[job_df_full['Primary Keyword'] == category])), 
                random_state=42
            )
            sampled_jobs.append(cat_jobs)
        
        self.job_df = pd.concat(sampled_jobs, ignore_index=True)
        print(f"   • Job samples: {len(self.job_df)} (from {self.job_df['Primary Keyword'].nunique()} categories)")
        
    def generate_embeddings(self):
        """Generate embeddings for courses and jobs."""
        print("\n🔮 Generating embeddings...")
        
        # Load both models
        print("   • Loading base model...")
        base_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
        print("   • Loading fine-tuned model...")
        ft_model = SentenceTransformer('models/finetuned_model')
        
        # Prepare course texts
        course_texts = []
        for _, row in self.course_df.iterrows():
            name = str(row['Nama Mata Kuliah']).strip()
            desc = str(row.get('Deskripsi', '')).strip()
            if desc and desc != 'nan':
                course_text = f"{name}: {desc}"
            else:
                course_text = name
            course_texts.append(course_text)
        
        # Prepare job texts
        job_texts = []
        for _, row in self.job_df.iterrows():
            position = str(row['Position']).strip()
            description = str(row['Long Description']).strip()
            job_text = f"{position}: {description}"
            job_texts.append(job_text)
        
        # Generate embeddings
        print("   • Generating course embeddings...")
        self.course_embeddings_base = base_model.encode(course_texts, show_progress_bar=True)
        self.course_embeddings_ft = ft_model.encode(course_texts, show_progress_bar=True)
        
        print("   • Generating job embeddings...")
        self.job_embeddings_base = base_model.encode(job_texts, show_progress_bar=True)
        self.job_embeddings_ft = ft_model.encode(job_texts, show_progress_bar=True)
        
        print(f"   ✅ Course embeddings: {self.course_embeddings_base.shape}")
        print(f"   ✅ Job embeddings: {self.job_embeddings_base.shape}")
        
    def find_similar_jobs(self, top_k=5):
        """Find top-k similar jobs for each course."""
        print(f"\n🎯 Finding top {top_k} similar jobs for each course...")
        
        # Calculate similarities for both models
        base_similarities = cosine_similarity(self.course_embeddings_base, self.job_embeddings_base)
        ft_similarities = cosine_similarity(self.course_embeddings_ft, self.job_embeddings_ft)
        
        results = []
        
        for i, (_, course_row) in enumerate(self.course_df.iterrows()):
            course_name = course_row['Nama Mata Kuliah']
            course_dept = course_row['Departemen']
            course_category = course_row.get('Kategori Mata Kuliah', 'Unknown')
            
            # Get top similar jobs for base model
            base_top_indices = np.argsort(base_similarities[i])[::-1][:top_k]
            base_top_jobs = []
            for idx in base_top_indices:
                job_row = self.job_df.iloc[idx]
                similarity = base_similarities[i, idx]
                base_top_jobs.append({
                    'position': job_row['Position'],
                    'category': job_row['Primary Keyword'],
                    'similarity': similarity
                })
            
            # Get top similar jobs for fine-tuned model
            ft_top_indices = np.argsort(ft_similarities[i])[::-1][:top_k]
            ft_top_jobs = []
            for idx in ft_top_indices:
                job_row = self.job_df.iloc[idx]
                similarity = ft_similarities[i, idx]
                ft_top_jobs.append({
                    'position': job_row['Position'],
                    'category': job_row['Primary Keyword'],
                    'similarity': similarity
                })
            
            results.append({
                'course_name': course_name,
                'course_department': course_dept,
                'course_category': course_category,
                'base_top_jobs': base_top_jobs,
                'ft_top_jobs': ft_top_jobs
            })
        
        self.similarity_results = results
        return results
        
    def create_similarity_report(self):
        """Create detailed similarity report."""
        print("\n📊 Creating similarity report...")
        
        # Create figure for visualization
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        fig.suptitle('IPB Course - Job Similarity Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Average similarity by department
        dept_similarities = {'Matematika': [], 'Ilmu Komputer': []}
        
        for result in self.similarity_results:
            dept = result['course_department']
            if dept in dept_similarities:
                # Average of top 3 similarities for fine-tuned model
                top3_sims = [job['similarity'] for job in result['ft_top_jobs'][:3]]
                avg_sim = np.mean(top3_sims)
                dept_similarities[dept].append(avg_sim)
        
        dept_names = list(dept_similarities.keys())
        dept_avg_sims = [np.mean(dept_similarities[dept]) for dept in dept_names]
        
        bars = axes[0,0].bar(dept_names, dept_avg_sims, color=['skyblue', 'lightcoral'], alpha=0.8)
        axes[0,0].set_title('Average Job Similarity by Department', fontweight='bold')
        axes[0,0].set_ylabel('Average Cosine Similarity')
        
        for bar, avg_sim in zip(bars, dept_avg_sims):
            height = bar.get_height()
            axes[0,0].annotate(f'{avg_sim:.3f}',
                              xy=(bar.get_x() + bar.get_width() / 2, height),
                              xytext=(0, 3), textcoords="offset points",
                              ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Top job categories for each department
        math_job_categories = {}
        cs_job_categories = {}
        
        for result in self.similarity_results:
            dept = result['course_department']
            for job in result['ft_top_jobs'][:3]:  # Top 3 jobs
                category = job['category']
                if dept == 'Matematika':
                    math_job_categories[category] = math_job_categories.get(category, 0) + 1
                elif dept == 'Ilmu Komputer':
                    cs_job_categories[category] = cs_job_categories.get(category, 0) + 1
        
        # Plot for Math department
        if math_job_categories:
            top_math_cats = sorted(math_job_categories.items(), key=lambda x: x[1], reverse=True)[:5]
            categories, counts = zip(*top_math_cats)
            axes[0,1].barh(categories, counts, color='skyblue', alpha=0.8)
            axes[0,1].set_title('Top Job Categories for Math Courses', fontweight='bold')
            axes[0,1].set_xlabel('Frequency in Top 3 Matches')
        
        # Plot for CS department
        if cs_job_categories:
            top_cs_cats = sorted(cs_job_categories.items(), key=lambda x: x[1], reverse=True)[:5]
            categories, counts = zip(*top_cs_cats)
            axes[1,0].barh(categories, counts, color='lightcoral', alpha=0.8)
            axes[1,0].set_title('Top Job Categories for CS Courses', fontweight='bold')
            axes[1,0].set_xlabel('Frequency in Top 3 Matches')
        
        # Plot 4: Base vs Fine-tuned comparison
        base_avg_sims = []
        ft_avg_sims = []
        
        for result in self.similarity_results:
            base_avg = np.mean([job['similarity'] for job in result['base_top_jobs'][:3]])
            ft_avg = np.mean([job['similarity'] for job in result['ft_top_jobs'][:3]])
            base_avg_sims.append(base_avg)
            ft_avg_sims.append(ft_avg)
        
        x = np.arange(len(self.similarity_results))
        width = 0.35
        
        axes[1,1].bar(x - width/2, base_avg_sims, width, label='Base Model', alpha=0.8, color='lightgray')
        axes[1,1].bar(x + width/2, ft_avg_sims, width, label='Fine-tuned Model', alpha=0.8, color='orange')
        
        axes[1,1].set_title('Base vs Fine-tuned Model Similarity', fontweight='bold')
        axes[1,1].set_xlabel('Courses')
        axes[1,1].set_ylabel('Average Top-3 Similarity')
        axes[1,1].legend()
        axes[1,1].set_xticks(x)
        axes[1,1].set_xticklabels([f"C{i+1}" for i in range(len(self.similarity_results))], rotation=45)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = f"{self.output_dir}/similarity_analysis.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Saved: {plot_path}")
        
    def print_detailed_results(self, top_k=5):
        """Print detailed similarity results."""
        print("\n" + "="*80)
        print("🎓 DETAILED COURSE-JOB SIMILARITY RESULTS")
        print("="*80)
        
        for i, result in enumerate(self.similarity_results):
            print(f"\n📚 COURSE {i+1}: {result['course_name']}")
            print(f"   Department: {result['course_department']}")
            print(f"   Category: {result['course_category']}")
            print("-" * 60)
            
            print(f"\n🔥 TOP {top_k} SIMILAR JOBS (Fine-tuned Model):")
            for j, job in enumerate(result['ft_top_jobs'][:top_k]):
                similarity = job['similarity']
                position = job['position'][:50]  # Truncate long names
                category = job['category']
                print(f"   {j+1}. {similarity:.3f} | {position} [{category}]")
            
            # Compare with base model for top job
            base_top = result['base_top_jobs'][0]
            ft_top = result['ft_top_jobs'][0]
            
            print(f"\n📊 Model Comparison (Top Match):")
            print(f"   Base Model:      {base_top['similarity']:.3f} | {base_top['position'][:40]} [{base_top['category']}]")
            print(f"   Fine-tuned Model: {ft_top['similarity']:.3f} | {ft_top['position'][:40]} [{ft_top['category']}]")
            improvement = ft_top['similarity'] - base_top['similarity']
            print(f"   Improvement: {improvement:+.3f}")
        
    def analyze_department_alignment(self):
        """Analyze which job categories align best with each department."""
        print("\n🏢 Analyzing department-job category alignment...")
        
        dept_alignments = {}
        
        for result in self.similarity_results:
            dept = result['course_department']
            if dept not in dept_alignments:
                dept_alignments[dept] = {}
            
            # Count top job categories for this course
            for job in result['ft_top_jobs'][:3]:  # Top 3 most similar jobs
                category = job['category']
                similarity = job['similarity']
                
                if category not in dept_alignments[dept]:
                    dept_alignments[dept][category] = []
                dept_alignments[dept][category].append(similarity)
        
        # Calculate average similarities
        print("\n📈 Department-Job Category Alignments:")
        print("-" * 50)
        
        for dept, categories in dept_alignments.items():
            print(f"\n🏛️  {dept.upper()} DEPARTMENT:")
            
            # Sort by average similarity
            cat_avg_sims = [(cat, np.mean(sims)) for cat, sims in categories.items()]
            cat_avg_sims.sort(key=lambda x: x[1], reverse=True)
            
            for category, avg_sim in cat_avg_sims[:5]:  # Top 5
                count = len(categories[category])
                print(f"   {avg_sim:.3f} | {category:20} (appeared {count} times)")
        
        return dept_alignments
    
    def run_analysis(self):
        """Run complete course-job similarity analysis."""
        print("="*60)
        print("🎯 IPB COURSE - JOB SIMILARITY ANALYSIS")
        print("="*60)
        
        # 1. Generate embeddings
        self.generate_embeddings()
        
        # 2. Find similar jobs
        results = self.find_similar_jobs(top_k=5)
        
        # 3. Create visualizations
        self.create_similarity_report()
        
        # 4. Print detailed results
        self.print_detailed_results()
        
        # 5. Analyze department alignments
        alignments = self.analyze_department_alignment()
        
        print("\n" + "="*60)
        print("✅ ANALYSIS COMPLETED!")
        print("="*60)
        print(f"📁 Results saved to: {self.output_dir}/")
        print(f"📊 Analyzed {len(self.course_df)} courses against {len(self.job_df)} jobs")
        print("🎯 Top job matches identified for each IPB course!")
        
        return results, alignments

if __name__ == "__main__":
    analyzer = CourseJobSimilarityAnalyzer()
    results, alignments = analyzer.run_analysis()
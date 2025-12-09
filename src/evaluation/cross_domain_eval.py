"""
Cross-domain evaluation for academic-industry semantic alignment analysis.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from typing import Dict, List, Tuple, Any, Optional
import re
import warnings
warnings.filterwarnings('ignore')


class CrossDomainEvaluator:
    """Evaluate cross-domain semantic alignment between courses and jobs."""
    
    def __init__(self, course_embeddings: np.ndarray, job_embeddings: np.ndarray,
                 course_df: pd.DataFrame, job_df: pd.DataFrame):
        """
        Args:
            course_embeddings: Course description embeddings
            job_embeddings: Job description embeddings
            course_df: DataFrame with course data
            job_df: DataFrame with job data
        """
        self.course_embeddings = course_embeddings
        self.job_embeddings = job_embeddings
        self.course_df = course_df.reset_index(drop=True)
        self.job_df = job_df.reset_index(drop=True)
        
    def compute_course_job_similarity_matrix(self) -> np.ndarray:
        """Compute similarity matrix between all courses and jobs."""
        similarity_matrix = cosine_similarity(self.course_embeddings, self.job_embeddings)
        return similarity_matrix
    
    def evaluate_course_to_job_mapping(self, top_k: int = 10) -> Dict[str, Any]:
        """
        For each course, find the most similar jobs and analyze relevance.
        """
        
        similarity_matrix = self.compute_course_job_similarity_matrix()
        
        mapping_results = []
        
        for course_idx in range(len(self.course_df)):
            course_info = self.course_df.iloc[course_idx]
            course_similarities = similarity_matrix[course_idx]
            
            # Get top-k most similar jobs
            top_k_job_indices = np.argsort(course_similarities)[-top_k:][::-1]
            
            course_result = {
                "course_name": course_info["Nama Mata Kuliah"],
                "course_department": course_info.get("Departemen", ""),
                "course_category": course_info.get("Kategori", ""),
                "top_similar_jobs": []
            }
            
            for job_idx in top_k_job_indices:
                job_info = self.job_df.iloc[job_idx]
                similarity = float(course_similarities[job_idx])
                
                course_result["top_similar_jobs"].append({
                    "job_position": job_info["Position"],
                    "job_keyword": job_info["Primary Keyword"],
                    "similarity_score": similarity
                })
            
            mapping_results.append(course_result)
        
        return {
            "course_to_job_mappings": mapping_results,
            "average_top_similarity": float(np.mean([max(similarity_matrix[i]) for i in range(len(self.course_df))]))
        }
    
    def analyze_domain_specific_alignment(self) -> Dict[str, Any]:
        """
        Analyze alignment for specific domains (e.g., Math courses to Data Science jobs).
        """
        
        similarity_matrix = self.compute_course_job_similarity_matrix()
        
        # Define domain mappings
        domain_mappings = {
            "mathematics": {
                "course_keywords": ["matematika", "aljabar", "kalkulus", "statistik", "geometri", "analisis"],
                "job_keywords": ["data scientist", "machine learning", "data analyst", "statistician", "quantitative"]
            },
            "computer_science": {
                "course_keywords": ["komputer", "pemrograman", "algoritma", "struktur data", "database"],
                "job_keywords": ["software engineer", "developer", "programmer", "backend", "frontend"]
            },
            "statistics": {
                "course_keywords": ["statistik", "probabilitas", "regresi", "analisis data"],
                "job_keywords": ["data scientist", "data analyst", "business analyst", "statistician"]
            }
        }
        
        domain_results = {}
        
        for domain, mapping in domain_mappings.items():
            # Find relevant courses
            course_indices = []
            for i, course in self.course_df.iterrows():
                course_text = f"{course['Nama Mata Kuliah']} {course.get('Deskripsi', '')}".lower()
                if any(keyword in course_text for keyword in mapping["course_keywords"]):
                    course_indices.append(i)
            
            # Find relevant jobs
            job_indices = []
            for i, job in self.job_df.iterrows():
                job_text = f"{job['Position']} {job.get('Long Description', '')}".lower()
                if any(keyword in job_text for keyword in mapping["job_keywords"]):
                    job_indices.append(i)
            
            if course_indices and job_indices:
                # Compute domain-specific similarities
                domain_similarities = []
                for course_idx in course_indices:
                    for job_idx in job_indices:
                        domain_similarities.append(similarity_matrix[course_idx, job_idx])
                
                domain_results[domain] = {
                    "num_courses": len(course_indices),
                    "num_jobs": len(job_indices),
                    "average_similarity": float(np.mean(domain_similarities)),
                    "max_similarity": float(np.max(domain_similarities)),
                    "std_similarity": float(np.std(domain_similarities))
                }
        
        return domain_results
    
    def evaluate_semantic_preservation(self, base_course_embeddings: np.ndarray,
                                     base_job_embeddings: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate how fine-tuning affects cross-domain semantic preservation.
        Compare base model vs fine-tuned model cross-domain similarities.
        """
        
        # Compute similarities for both models
        base_similarity_matrix = cosine_similarity(base_course_embeddings, base_job_embeddings)
        finetuned_similarity_matrix = cosine_similarity(self.course_embeddings, self.job_embeddings)
        
        # Analyze changes in cross-domain similarities
        similarity_changes = finetuned_similarity_matrix - base_similarity_matrix
        
        # Find courses that became more/less similar to jobs
        increased_similarity_pairs = []
        decreased_similarity_pairs = []
        
        for course_idx in range(len(self.course_df)):
            for job_idx in range(len(self.job_df)):
                change = similarity_changes[course_idx, job_idx]
                
                if change > 0.1:  # Significant increase
                    increased_similarity_pairs.append({
                        "course": self.course_df.iloc[course_idx]["Nama Mata Kuliah"],
                        "job": self.job_df.iloc[job_idx]["Position"],
                        "change": float(change)
                    })
                elif change < -0.1:  # Significant decrease
                    decreased_similarity_pairs.append({
                        "course": self.course_df.iloc[course_idx]["Nama Mata Kuliah"],
                        "job": self.job_df.iloc[job_idx]["Position"],
                        "change": float(change)
                    })
        
        # Overall preservation statistics
        preservation_stats = {
            "mean_similarity_change": float(np.mean(similarity_changes)),
            "std_similarity_change": float(np.std(similarity_changes)),
            "num_increased_pairs": len(increased_similarity_pairs),
            "num_decreased_pairs": len(decreased_similarity_pairs),
            "correlation_with_base": float(np.corrcoef(
                base_similarity_matrix.flatten(),
                finetuned_similarity_matrix.flatten()
            )[0, 1])
        }
        
        return {
            "preservation_statistics": preservation_stats,
            "increased_similarity_examples": increased_similarity_pairs[:10],  # Top 10
            "decreased_similarity_examples": decreased_similarity_pairs[:10]   # Top 10
        }
    
    def analyze_skill_alignment(self) -> Dict[str, Any]:
        """
        Analyze how well course content aligns with job skill requirements.
        """
        
        # Define skill-related keywords
        technical_skills = {
            "programming": ["python", "java", "javascript", "c++", "programming", "coding"],
            "data_analysis": ["statistics", "data analysis", "machine learning", "sql", "analytics"],
            "mathematics": ["calculus", "linear algebra", "statistics", "probability", "optimization"],
            "web_development": ["html", "css", "web", "frontend", "backend", "api"],
            "databases": ["database", "sql", "nosql", "data management"]
        }
        
        similarity_matrix = self.compute_course_job_similarity_matrix()
        
        skill_alignment_results = {}
        
        for skill, keywords in technical_skills.items():
            skill_alignments = []
            
            # Find courses that mention this skill
            skill_course_indices = []
            for i, course in self.course_df.iterrows():
                course_text = f"{course['Nama Mata Kuliah']} {course.get('Deskripsi', '')}".lower()
                if any(keyword in course_text for keyword in keywords):
                    skill_course_indices.append(i)
            
            # Find jobs that require this skill
            skill_job_indices = []
            for i, job in self.job_df.iterrows():
                job_text = f"{job['Position']} {job.get('Long Description', '')}".lower()
                if any(keyword in job_text for keyword in keywords):
                    skill_job_indices.append(i)
            
            # Compute skill-specific alignment
            if skill_course_indices and skill_job_indices:
                for course_idx in skill_course_indices:
                    job_similarities = [similarity_matrix[course_idx, job_idx] for job_idx in skill_job_indices]
                    skill_alignments.append(np.max(job_similarities))  # Best alignment for this course
                
                skill_alignment_results[skill] = {
                    "num_relevant_courses": len(skill_course_indices),
                    "num_relevant_jobs": len(skill_job_indices),
                    "average_alignment": float(np.mean(skill_alignments)),
                    "best_alignment": float(np.max(skill_alignments))
                }
        
        return skill_alignment_results


def run_cross_domain_evaluation(course_embeddings: np.ndarray,
                               job_embeddings: np.ndarray,
                               course_df: pd.DataFrame,
                               job_df: pd.DataFrame,
                               base_course_embeddings: Optional[np.ndarray] = None,
                               base_job_embeddings: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Run comprehensive cross-domain evaluation.
    
    Args:
        course_embeddings: Fine-tuned model course embeddings
        job_embeddings: Fine-tuned model job embeddings  
        course_df: Course data DataFrame
        job_df: Job data DataFrame
        base_course_embeddings: Base model course embeddings (optional)
        base_job_embeddings: Base model job embeddings (optional)
        
    Returns:
        Dictionary with all cross-domain analysis results
    """
    
    evaluator = CrossDomainEvaluator(course_embeddings, job_embeddings, course_df, job_df)
    
    print("Running cross-domain evaluation...")
    
    results = {
        "course_job_mapping": evaluator.evaluate_course_to_job_mapping(),
        "domain_specific_alignment": evaluator.analyze_domain_specific_alignment(),
        "skill_alignment": evaluator.analyze_skill_alignment()
    }
    
    # Add semantic preservation analysis if base embeddings are provided
    if base_course_embeddings is not None and base_job_embeddings is not None:
        print("Analyzing semantic preservation...")
        results["semantic_preservation"] = evaluator.evaluate_semantic_preservation(
            base_course_embeddings, base_job_embeddings
        )
    
    print("Cross-domain evaluation complete!")
    return results


def create_academic_industry_alignment_matrix(course_embeddings: np.ndarray,
                                            job_embeddings: np.ndarray,
                                            course_df: pd.DataFrame,
                                            job_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a comprehensive alignment matrix between academic departments and industry domains.
    """
    
    similarity_matrix = cosine_similarity(course_embeddings, job_embeddings)
    
    # Group courses by department
    department_similarities = {}
    for dept in course_df['Departemen'].unique():
        dept_course_indices = course_df[course_df['Departemen'] == dept].index.tolist()
        dept_similarities = []
        
        for course_idx in dept_course_indices:
            dept_similarities.extend(similarity_matrix[course_idx])
        
        department_similarities[dept] = np.mean(dept_similarities) if dept_similarities else 0.0
    
    # Group jobs by primary keyword
    keyword_similarities = {}
    for keyword in job_df['Primary Keyword'].unique():
        keyword_job_indices = job_df[job_df['Primary Keyword'] == keyword].index.tolist()
        keyword_similarities_list = []
        
        for job_idx in keyword_job_indices:
            keyword_similarities_list.extend(similarity_matrix[:, job_idx])
        
        keyword_similarities[keyword] = np.mean(keyword_similarities_list) if keyword_similarities_list else 0.0
    
    # Create alignment matrix DataFrame
    alignment_data = []
    for dept in course_df['Departemen'].unique():
        for keyword in job_df['Primary Keyword'].unique():
            dept_course_indices = course_df[course_df['Departemen'] == dept].index.tolist()
            keyword_job_indices = job_df[job_df['Primary Keyword'] == keyword].index.tolist()
            
            if dept_course_indices and keyword_job_indices:
                similarities = []
                for course_idx in dept_course_indices:
                    for job_idx in keyword_job_indices:
                        similarities.append(similarity_matrix[course_idx, job_idx])
                
                alignment_data.append({
                    'Department': dept,
                    'Job_Domain': keyword,
                    'Average_Similarity': np.mean(similarities),
                    'Max_Similarity': np.max(similarities),
                    'Num_Course_Job_Pairs': len(similarities)
                })
    
    return pd.DataFrame(alignment_data)


if __name__ == "__main__":
    # Example usage
    try:
        course_df = pd.read_csv("src/data/raw/ipb_mk.csv", encoding='utf-8')
    except UnicodeDecodeError:
        course_df = pd.read_csv("src/data/raw/ipb_mk.csv", encoding='latin-1')
    job_df = pd.read_pickle("src/data/processed/test_split.pkl")
    
    # Load embeddings (example paths)
    course_embeddings = np.load("src/data/processed/finetuned_course_embeddings.npy")
    job_embeddings = np.load("src/data/processed/finetuned_job_embeddings.npy")
    
    results = run_cross_domain_evaluation(course_embeddings, job_embeddings, course_df, job_df)
    print("Cross-Domain Evaluation Results:", list(results.keys()))
"""
Cross-domain study: Course-Job semantic mapping analysis.
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
import mlflow
import argparse
from pathlib import Path
from typing import Dict, Any

# Import evaluation modules
from src.embeddings.model_utils import EmbeddingGenerator, load_base_model, load_finetuned_model
from src.evaluation.cross_domain_eval import run_cross_domain_evaluation, create_academic_industry_alignment_matrix


class CrossDomainStudy:
    """Cross-domain study for academic-industry alignment analysis."""
    
    def __init__(self, experiment_name: str = "cross_domain_study",
                 base_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 finetuned_model_path: str = "models/finetuned_model"):
        
        self.experiment_name = experiment_name
        self.base_model_name = base_model_name
        self.finetuned_model_path = finetuned_model_path
        
        # Paths
        self.data_dir = "src/data"
        self.processed_dir = "src/data/processed"
        self.results_dir = "experiments/cross_domain_results"
        
        # Ensure directories exist
        os.makedirs(self.results_dir, exist_ok=True)
    
    def load_cross_domain_data(self):
        """Load course and job data for cross-domain analysis."""
        
        print("Loading cross-domain data...")
        
        # Load course data
        try:
            course_df = pd.read_csv(os.path.join(self.data_dir, "raw/ipb_mk.csv"), encoding='utf-8')
        except UnicodeDecodeError:
            course_df = pd.read_csv(os.path.join(self.data_dir, "raw/ipb_mk.csv"), encoding='latin-1')
        
        # Load job data
        job_df = pd.read_pickle(os.path.join(self.processed_dir, "test_split.pkl"))
        
        print(f"Loaded {len(course_df)} courses and {len(job_df)} jobs")
        return course_df, job_df
    
    def generate_cross_domain_embeddings(self, course_df: pd.DataFrame, job_df: pd.DataFrame):
        """Generate embeddings for both domains using base and fine-tuned models."""
        
        print("=== Generating Cross-Domain Embeddings ===")
        
        # Initialize models
        base_generator = load_base_model(self.base_model_name)
        
        try:
            finetuned_generator = load_finetuned_model(self.finetuned_model_path)
            has_finetuned = True
        except FileNotFoundError:
            print(f"Fine-tuned model not found at {self.finetuned_model_path}")
            has_finetuned = False
            return None
        
        # Prepare course texts
        course_texts = []
        for _, course in course_df.iterrows():
            course_text = f"{course['Nama Mata Kuliah']}: {course.get('Deskripsi', '')}"
            course_texts.append(course_text)
        
        # Prepare job texts
        job_texts = []
        for _, job in job_df.iterrows():
            job_text = f"{job['Position']}: {job['Long Description']}"
            job_texts.append(job_text)
        
        print("Generating base model embeddings...")
        base_course_embeddings = base_generator.encode_texts(course_texts)
        base_job_embeddings = base_generator.encode_texts(job_texts)
        
        print("Generating fine-tuned model embeddings...")
        finetuned_course_embeddings = finetuned_generator.encode_texts(course_texts)
        finetuned_job_embeddings = finetuned_generator.encode_texts(job_texts)
        
        # Save embeddings for future use
        embeddings_dir = os.path.join(self.processed_dir, "cross_domain_embeddings")
        os.makedirs(embeddings_dir, exist_ok=True)
        
        np.save(os.path.join(embeddings_dir, "base_course_embeddings.npy"), base_course_embeddings)
        np.save(os.path.join(embeddings_dir, "base_job_embeddings.npy"), base_job_embeddings)
        np.save(os.path.join(embeddings_dir, "finetuned_course_embeddings.npy"), finetuned_course_embeddings)
        np.save(os.path.join(embeddings_dir, "finetuned_job_embeddings.npy"), finetuned_job_embeddings)
        
        return {
            "base_course": base_course_embeddings,
            "base_job": base_job_embeddings,
            "finetuned_course": finetuned_course_embeddings,
            "finetuned_job": finetuned_job_embeddings
        }
    
    def analyze_academic_industry_alignment(self, embeddings: Dict[str, np.ndarray],
                                          course_df: pd.DataFrame, job_df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze alignment between academic departments and industry domains."""
        
        print("=== Analyzing Academic-Industry Alignment ===")
        
        results = {}
        
        # Base model analysis
        print("Analyzing base model alignment...")
        base_alignment_matrix = create_academic_industry_alignment_matrix(
            embeddings["base_course"], embeddings["base_job"], course_df, job_df
        )
        
        base_cross_domain_results = run_cross_domain_evaluation(
            embeddings["base_course"], embeddings["base_job"],
            course_df, job_df
        )
        
        results["base_model"] = {
            "alignment_matrix": base_alignment_matrix.to_dict('records'),
            "cross_domain_evaluation": base_cross_domain_results
        }
        
        # Fine-tuned model analysis
        print("Analyzing fine-tuned model alignment...")
        finetuned_alignment_matrix = create_academic_industry_alignment_matrix(
            embeddings["finetuned_course"], embeddings["finetuned_job"], course_df, job_df
        )
        
        finetuned_cross_domain_results = run_cross_domain_evaluation(
            embeddings["finetuned_course"], embeddings["finetuned_job"],
            course_df, job_df,
            embeddings["base_course"], embeddings["base_job"]
        )
        
        results["finetuned_model"] = {
            "alignment_matrix": finetuned_alignment_matrix.to_dict('records'),
            "cross_domain_evaluation": finetuned_cross_domain_results
        }
        
        # Comparative analysis
        results["comparison"] = self.compare_alignment_matrices(
            base_alignment_matrix, finetuned_alignment_matrix
        )
        
        return results
    
    def compare_alignment_matrices(self, base_matrix: pd.DataFrame, 
                                 finetuned_matrix: pd.DataFrame) -> Dict[str, Any]:
        """Compare alignment matrices between base and fine-tuned models."""
        
        print("Comparing alignment matrices...")
        
        # Merge matrices for comparison
        comparison_df = base_matrix.merge(
            finetuned_matrix, 
            on=['Department', 'Job_Domain'], 
            suffixes=('_base', '_finetuned')
        )
        
        # Calculate improvements
        comparison_df['similarity_improvement'] = (
            comparison_df['Average_Similarity_finetuned'] - 
            comparison_df['Average_Similarity_base']
        )
        
        # Find top improvements and declines
        top_improvements = comparison_df.nlargest(10, 'similarity_improvement')[
            ['Department', 'Job_Domain', 'similarity_improvement']
        ].to_dict('records')
        
        top_declines = comparison_df.nsmallest(10, 'similarity_improvement')[
            ['Department', 'Job_Domain', 'similarity_improvement']  
        ].to_dict('records')
        
        # Overall statistics
        overall_stats = {
            "mean_improvement": float(comparison_df['similarity_improvement'].mean()),
            "std_improvement": float(comparison_df['similarity_improvement'].std()),
            "num_improved_pairs": int((comparison_df['similarity_improvement'] > 0).sum()),
            "num_declined_pairs": int((comparison_df['similarity_improvement'] < 0).sum()),
            "num_unchanged_pairs": int((comparison_df['similarity_improvement'] == 0).sum())
        }
        
        return {
            "overall_statistics": overall_stats,
            "top_improvements": top_improvements,
            "top_declines": top_declines,
            "detailed_comparison": comparison_df.to_dict('records')
        }
    
    def analyze_specific_domain_cases(self, embeddings: Dict[str, np.ndarray],
                                    course_df: pd.DataFrame, job_df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze specific interesting cases of domain alignment."""
        
        print("=== Analyzing Specific Domain Cases ===")
        
        # Define interesting cases
        interesting_cases = {
            "mathematics_to_data_science": {
                "course_keywords": ["matematika", "statistik", "aljabar", "kalkulus"],
                "job_keywords": ["data scientist", "machine learning", "data analyst"]
            },
            "computer_science_to_software": {
                "course_keywords": ["komputer", "pemrograman", "algoritma"],
                "job_keywords": ["software engineer", "developer", "programmer"]
            },
            "statistics_to_analytics": {
                "course_keywords": ["statistik", "probabilitas"],
                "job_keywords": ["analyst", "analytics", "business intelligence"]
            }
        }
        
        case_results = {}
        
        for case_name, case_def in interesting_cases.items():
            print(f"Analyzing case: {case_name}")
            
            # Find relevant courses
            relevant_courses = []
            for i, course in course_df.iterrows():
                course_text = f"{course['Nama Mata Kuliah']} {course.get('Deskripsi', '')}".lower()
                if any(keyword in course_text for keyword in case_def["course_keywords"]):
                    relevant_courses.append(i)
            
            # Find relevant jobs
            relevant_jobs = []
            for i, job in job_df.iterrows():
                job_text = f"{job['Position']} {job['Long Description']}".lower()
                if any(keyword in job_text for keyword in case_def["job_keywords"]):
                    relevant_jobs.append(i)
            
            if relevant_courses and relevant_jobs:
                # Calculate similarities for this case
                base_similarities = []
                finetuned_similarities = []
                
                from sklearn.metrics.pairwise import cosine_similarity
                
                for course_idx in relevant_courses:
                    for job_idx in relevant_jobs:
                        # Base model similarity
                        base_sim = cosine_similarity(
                            embeddings["base_course"][course_idx].reshape(1, -1),
                            embeddings["base_job"][job_idx].reshape(1, -1)
                        )[0, 0]
                        base_similarities.append(float(base_sim))
                        
                        # Fine-tuned model similarity
                        finetuned_sim = cosine_similarity(
                            embeddings["finetuned_course"][course_idx].reshape(1, -1),
                            embeddings["finetuned_job"][job_idx].reshape(1, -1)
                        )[0, 0]
                        finetuned_similarities.append(float(finetuned_sim))
                
                case_results[case_name] = {
                    "num_courses": len(relevant_courses),
                    "num_jobs": len(relevant_jobs),
                    "num_pairs": len(base_similarities),
                    "base_model": {
                        "mean_similarity": float(np.mean(base_similarities)),
                        "max_similarity": float(np.max(base_similarities)),
                        "std_similarity": float(np.std(base_similarities))
                    },
                    "finetuned_model": {
                        "mean_similarity": float(np.mean(finetuned_similarities)),
                        "max_similarity": float(np.max(finetuned_similarities)),
                        "std_similarity": float(np.std(finetuned_similarities))
                    },
                    "improvement": {
                        "mean_improvement": float(np.mean(finetuned_similarities) - np.mean(base_similarities)),
                        "max_improvement": float(np.max(finetuned_similarities) - np.max(base_similarities))
                    }
                }
        
        return case_results
    
    def save_cross_domain_results(self, results: Dict[str, Any]):
        """Save cross-domain study results."""
        
        print("=== Saving Cross-Domain Results ===")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save complete results
        results_file = os.path.join(self.results_dir, f"cross_domain_study_results_{timestamp}.json")
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Generate summary report
        self.generate_cross_domain_report(results, timestamp)
        
        print(f"Cross-domain results saved to {results_file}")
        return results_file
    
    def generate_cross_domain_report(self, results: Dict[str, Any], timestamp: str):
        """Generate human-readable cross-domain study report."""
        
        report_file = os.path.join(self.results_dir, f"cross_domain_report_{timestamp}.md")
        
        with open(report_file, 'w') as f:
            f.write("# Cross-Domain Study Results\n\n")
            f.write(f"**Study Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Base Model:** {self.base_model_name}\n")
            f.write(f"**Fine-tuned Model:** {self.finetuned_model_path}\n\n")
            
            # Alignment analysis summary
            alignment_results = results.get("alignment_analysis", {})
            comparison = alignment_results.get("comparison", {})
            
            if comparison:
                stats = comparison.get("overall_statistics", {})
                
                f.write("## Academic-Industry Alignment Summary\n\n")
                f.write(f"- **Mean Alignment Improvement:** {stats.get('mean_improvement', 0):.4f}\n")
                f.write(f"- **Improved Pairs:** {stats.get('num_improved_pairs', 0)}\n")
                f.write(f"- **Declined Pairs:** {stats.get('num_declined_pairs', 0)}\n")
                f.write(f"- **Unchanged Pairs:** {stats.get('num_unchanged_pairs', 0)}\n\n")
                
                # Top improvements
                improvements = comparison.get("top_improvements", [])
                if improvements:
                    f.write("### Top 5 Alignment Improvements\n\n")
                    f.write("| Department | Job Domain | Improvement |\n")
                    f.write("|------------|------------|-------------|\n")
                    
                    for imp in improvements[:5]:
                        f.write(f"| {imp['Department']} | {imp['Job_Domain']} | {imp['similarity_improvement']:+.4f} |\n")
                    f.write("\n")
            
            # Specific domain cases
            domain_cases = results.get("specific_cases", {})
            if domain_cases:
                f.write("## Specific Domain Case Analysis\n\n")
                
                for case_name, case_data in domain_cases.items():
                    improvement = case_data.get("improvement", {})
                    
                    f.write(f"### {case_name.replace('_', ' ').title()}\n")
                    f.write(f"- **Course-Job Pairs:** {case_data.get('num_pairs', 0)}\n")
                    f.write(f"- **Mean Similarity Improvement:** {improvement.get('mean_improvement', 0):+.4f}\n")
                    f.write(f"- **Max Similarity Improvement:** {improvement.get('max_improvement', 0):+.4f}\n\n")
            
            f.write("---\n")
            f.write("*This report was automatically generated by the cross-domain study framework.*\n")
        
        print(f"Cross-domain report saved to {report_file}")
    
    def run_complete_cross_domain_study(self):
        """Run complete cross-domain study."""
        
        print(f"Starting Cross-Domain Study: {self.experiment_name}")
        print("=" * 60)
        
        mlflow.set_experiment(self.experiment_name)
        
        with mlflow.start_run():
            mlflow.log_param("base_model", self.base_model_name)
            mlflow.log_param("finetuned_model_path", self.finetuned_model_path)
            
            try:
                # Load data
                course_df, job_df = self.load_cross_domain_data()
                
                # Generate embeddings
                embeddings = self.generate_cross_domain_embeddings(course_df, job_df)
                
                if embeddings is None:
                    raise FileNotFoundError("Could not load fine-tuned model")
                
                # Run alignment analysis
                alignment_results = self.analyze_academic_industry_alignment(embeddings, course_df, job_df)
                
                # Analyze specific cases
                specific_cases = self.analyze_specific_domain_cases(embeddings, course_df, job_df)
                
                # Combine results
                results = {
                    "alignment_analysis": alignment_results,
                    "specific_cases": specific_cases,
                    "metadata": {
                        "num_courses": len(course_df),
                        "num_jobs": len(job_df),
                        "num_departments": course_df['Departemen'].nunique(),
                        "num_job_domains": job_df['Primary Keyword'].nunique()
                    }
                }
                
                # Log key metrics
                comparison = alignment_results.get("comparison", {})
                stats = comparison.get("overall_statistics", {})
                
                mlflow.log_metric("mean_alignment_improvement", stats.get("mean_improvement", 0))
                mlflow.log_metric("num_improved_pairs", stats.get("num_improved_pairs", 0))
                mlflow.log_metric("num_declined_pairs", stats.get("num_declined_pairs", 0))
                
                # Save results
                results_file = self.save_cross_domain_results(results)
                mlflow.log_artifact(results_file)
                
                print("=" * 60)
                print("Cross-Domain Study Completed Successfully!")
                print(f"Results saved to: {results_file}")
                
                return results
                
            except Exception as e:
                print(f"Cross-domain study failed: {e}")
                mlflow.log_param("status", "failed")
                raise


def main():
    """Main function for command-line execution."""
    
    parser = argparse.ArgumentParser(description="Run cross-domain semantic alignment study")
    parser.add_argument("--experiment-name", default="cross_domain_study", 
                       help="Name of the cross-domain experiment")
    parser.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2",
                       help="Base sentence transformer model")
    parser.add_argument("--finetuned-model", default="models/finetuned_model",
                       help="Path to fine-tuned model")
    
    args = parser.parse_args()
    
    # Create and run cross-domain study
    study = CrossDomainStudy(
        experiment_name=args.experiment_name,
        base_model_name=args.base_model,
        finetuned_model_path=args.finetuned_model
    )
    
    results = study.run_complete_cross_domain_study()
    
    print("\nCross-domain study completed successfully!")
    return results


if __name__ == "__main__":
    main()
"""
Course-to-Career Reasoning Dataset Builder for LLM Fine-tuning.
Creates training data that maps college courses to job requirements with reasoning.
"""

import pandas as pd
import re
import json
from typing import Dict, List, Tuple, Any
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class CourseCareerReasoningDataset:
    """Build dataset for fine-tuning LLM on course-to-career reasoning"""
    
    def __init__(self, job_data_path: str = "src/data/raw/djinni.parquet"):
        self.job_data_path = job_data_path
        
        # Academic subject to course mapping
        self.course_mappings = {
            'Mathematics': {
                'courses': [
                    'Calculus I & II', 'Linear Algebra', 'Discrete Mathematics', 
                    'Statistics & Probability', 'Mathematical Analysis', 'Numerical Methods'
                ],
                'job_keywords': ['math', 'calculus', 'linear algebra', 'statistics', 'probability', 'algorithms', 'optimization']
            },
            'Programming Fundamentals': {
                'courses': [
                    'Introduction to Programming', 'Object-Oriented Programming', 
                    'Data Structures', 'Algorithms', 'Programming Languages Theory'
                ],
                'job_keywords': ['programming', 'coding', 'oop', 'data structures', 'algorithms', 'python', 'java', 'c++']
            },
            'Database Systems': {
                'courses': [
                    'Database Design', 'Database Management Systems', 'SQL Fundamentals',
                    'Data Modeling', 'Database Administration'
                ],
                'job_keywords': ['database', 'sql', 'postgresql', 'mysql', 'mongodb', 'data modeling', 'crud']
            },
            'Software Engineering': {
                'courses': [
                    'Software Engineering Principles', 'Software Architecture', 
                    'Design Patterns', 'Software Testing', 'Agile Development'
                ],
                'job_keywords': ['software engineering', 'architecture', 'design patterns', 'testing', 'agile', 'scrum']
            },
            'Web Technologies': {
                'courses': [
                    'Web Development', 'Frontend Development', 'Backend Development',
                    'Web Services & APIs', 'Internet Programming'
                ],
                'job_keywords': ['html', 'css', 'javascript', 'react', 'vue', 'angular', 'api', 'rest', 'web development']
            },
            'Computer Networks': {
                'courses': [
                    'Computer Networks', 'Network Programming', 'Internet Protocols',
                    'Network Security', 'Distributed Systems'
                ],
                'job_keywords': ['networking', 'tcp/ip', 'http', 'protocols', 'distributed', 'microservices']
            },
            'Machine Learning & AI': {
                'courses': [
                    'Machine Learning', 'Artificial Intelligence', 'Deep Learning',
                    'Data Mining', 'Neural Networks', 'Computer Vision'
                ],
                'job_keywords': ['machine learning', 'ai', 'deep learning', 'tensorflow', 'pytorch', 'neural networks']
            },
            'Computer Graphics & UI': {
                'courses': [
                    'Computer Graphics', 'Human-Computer Interaction', 'UI/UX Design',
                    'Visualization', 'Interactive Systems'
                ],
                'job_keywords': ['graphics', 'ui', 'ux', 'design', 'visualization', 'frontend', 'user interface']
            },
            'Systems Programming': {
                'courses': [
                    'Operating Systems', 'System Programming', 'Computer Architecture',
                    'Embedded Systems', 'Low-level Programming'
                ],
                'job_keywords': ['systems', 'os', 'embedded', 'low-level', 'c++', 'performance', 'memory management']
            },
            'Mobile Development': {
                'courses': [
                    'Mobile App Development', 'Android Programming', 'iOS Development',
                    'Cross-platform Development', 'Mobile UI Design'
                ],
                'job_keywords': ['mobile', 'android', 'ios', 'flutter', 'react native', 'swift', 'kotlin']
            }
        }
        
    def load_job_data(self) -> pd.DataFrame:
        """Load and clean job data"""
        logger.info("Loading job data...")
        df = pd.read_parquet(self.job_data_path)
        
        # Clean data
        df = df.dropna(subset=['Position', 'Long Description'])
        df = df[df['Position'].str.len() > 3]
        df = df[df['Long Description'].str.len() > 50]
        
        logger.info(f"Loaded {len(df)} valid job postings")
        return df
        
    def extract_relevant_skills(self, job_description: str, job_title: str) -> Dict[str, List[str]]:
        """Extract skills from job description that map to academic courses"""
        text = f"{job_title} {job_description}".lower()
        
        relevant_courses = {}
        
        for subject, mapping in self.course_mappings.items():
            matched_keywords = []
            
            for keyword in mapping['job_keywords']:
                if re.search(rf'\b{re.escape(keyword)}\b', text):
                    matched_keywords.append(keyword)
            
            if matched_keywords:
                relevant_courses[subject] = {
                    'courses': mapping['courses'],
                    'matched_keywords': matched_keywords
                }
                
        return relevant_courses
        
    def generate_reasoning_prompt(self, job_title: str, job_description: str, 
                                relevant_courses: Dict[str, Any]) -> str:
        """Generate reasoning prompt for why certain courses are relevant"""
        
        if not relevant_courses:
            return None
            
        # Create course list
        course_list = []
        for subject, details in relevant_courses.items():
            for course in details['courses']:
                course_list.append(f"- {course} ({subject})")
        
        prompt = f"""Based on this job posting, explain why the following college courses are relevant and valuable:

**Job Title:** {job_title}

**Job Requirements:** {job_description[:500]}...

**Relevant Courses:**
{chr(10).join(course_list)}

**Question:** For each course listed above, provide a detailed explanation of:
1. How the course content directly applies to this job
2. What specific skills from the course are needed
3. Real-world examples of how this knowledge would be used in daily work

Please provide practical, specific reasoning for each course's relevance."""

        return prompt
        
    def generate_reasoning_response(self, job_title: str, job_description: str,
                                  relevant_courses: Dict[str, Any]) -> str:
        """Generate high-quality reasoning response"""
        
        response_parts = []
        
        for subject, details in relevant_courses.items():
            courses = details['courses']
            keywords = details['matched_keywords']
            
            # Generate reasoning based on subject area
            if subject == 'Mathematics':
                reasoning = f"""**Mathematics Courses ({', '.join(courses[:2])}):**
These mathematical foundations are crucial because:
- Algorithm optimization requires calculus and linear algebra for performance analysis
- Statistical methods help in data analysis and A/B testing
- Probability theory is essential for machine learning and risk assessment
- Discrete math provides the logical foundation for computer science problems
- Mathematical thinking develops problem-solving skills needed for complex technical challenges"""

            elif subject == 'Programming Fundamentals':
                reasoning = f"""**Programming Courses ({', '.join(courses[:2])}):**
These courses provide the core technical foundation:
- Object-oriented programming principles are used daily in software design
- Data structures knowledge is essential for efficient code implementation  
- Algorithm understanding helps optimize performance and solve complex problems
- Programming language theory enables learning new technologies quickly
- These skills are directly applied in coding interviews and daily development work"""

            elif subject == 'Database Systems':
                reasoning = f"""**Database Courses ({', '.join(courses[:2])}):**
Database knowledge is essential for this role because:
- Most applications require data storage and retrieval functionality
- SQL skills are needed for querying, reporting, and data analysis
- Database design principles prevent performance issues in production systems
- Understanding of transactions ensures data consistency in applications
- Knowledge of different database types (SQL/NoSQL) helps choose the right tool"""

            elif subject == 'Web Technologies':
                reasoning = f"""**Web Development Courses ({', '.join(courses[:2])}):**
Web technologies are fundamental to modern development:
- HTML/CSS/JavaScript form the basis of all web interfaces
- Frontend frameworks (React/Vue/Angular) mentioned in job requirements
- API design and REST principles are needed for system integration
- Web security concepts protect against common vulnerabilities
- Understanding of web protocols optimizes application performance"""

            elif subject == 'Software Engineering':
                reasoning = f"""**Software Engineering Courses ({', '.join(courses[:2])}):**
These courses teach professional development practices:
- Design patterns help create maintainable and scalable code
- Software architecture knowledge is crucial for system design decisions
- Testing methodologies ensure code quality and reliability
- Agile/Scrum practices are standard in most development teams
- Version control and collaboration skills are essential for team projects"""

            elif subject == 'Machine Learning & AI':
                reasoning = f"""**AI/ML Courses ({', '.join(courses[:2])}):**
Machine learning skills are increasingly valuable:
- Data analysis and pattern recognition solve business problems
- ML algorithms can automate decision-making processes
- Understanding of neural networks enables deep learning applications
- Statistical foundations help interpret model results correctly
- These skills are directly applicable to data science and AI product development"""

            else:
                # Generic reasoning for other subjects
                reasoning = f"""**{subject} Courses ({', '.join(courses[:2])}):**
These courses provide specialized knowledge relevant to this position:
- The technical concepts learned directly apply to job requirements
- Hands-on experience with tools and technologies mentioned in the posting
- Problem-solving skills developed through coursework translate to work challenges
- Theoretical understanding provides foundation for learning new related technologies"""

            response_parts.append(reasoning)
        
        return "\\n\\n".join(response_parts)
        
    def create_training_dataset(self, max_samples: int = 10000, output_path: str = "src/data/processed/course_reasoning_dataset.json") -> List[Dict]:
        """Create complete training dataset for LLM fine-tuning"""
        
        logger.info("Creating course reasoning training dataset...")
        
        df = self.load_job_data()
        logger.info(f"Loaded {len(df)} job records")
        
        # Sample diverse jobs
        sampled_jobs = df.sample(n=min(max_samples, len(df)), random_state=42)
        logger.info(f"Processing {len(sampled_jobs)} jobs...")
        
        training_data = []
        valid_samples = 0
        processed_jobs = 0
        
        for _, job in sampled_jobs.iterrows():
            processed_jobs += 1
            
            job_title = job['Position']
            job_description = job['Long Description']
            
            if processed_jobs % 1000 == 0:
                logger.info(f"Processed {processed_jobs} jobs, found {valid_samples} valid samples")
            
            # Extract relevant courses
            relevant_courses = self.extract_relevant_skills(job_description, job_title)
            
            if not relevant_courses:
                continue
                
            # Generate prompt and response
            prompt = self.generate_reasoning_prompt(job_title, job_description, relevant_courses)
            response = self.generate_reasoning_response(job_title, job_description, relevant_courses)
            
            if prompt and response:
                training_sample = {
                    "instruction": "You are an academic advisor helping students understand how their college courses relate to real-world career opportunities. Provide detailed, practical explanations.",
                    "input": prompt,
                    "output": response,
                    "metadata": {
                        "job_title": job_title,
                        "company": job['Company Name'],
                        "primary_keyword": job['Primary Keyword'],
                        "experience_required": job['Exp Years'],
                        "relevant_subjects": list(relevant_courses.keys())
                    }
                }
                
                training_data.append(training_sample)
                valid_samples += 1
                
                if valid_samples % 100 == 0:
                    logger.info(f"Generated {valid_samples} training samples...")
        
        # Save dataset
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(training_data, f, indent=2, ensure_ascii=False)
            
        logger.info(f"Training dataset created with {len(training_data)} samples")
        logger.info(f"Saved to: {output_path}")
        
        return training_data
        
    def analyze_dataset_coverage(self, training_data: List[Dict]) -> Dict[str, Any]:
        """Analyze the coverage and quality of the generated dataset"""
        
        if not training_data:
            logger.warning("No training data found for analysis")
            return {
                'total_samples': 0,
                'error': 'No training data generated'
            }
        
        # Subject coverage
        subject_counts = {}
        for sample in training_data:
            for subject in sample['metadata']['relevant_subjects']:
                subject_counts[subject] = subject_counts.get(subject, 0) + 1
                
        # Experience level distribution
        exp_levels = [sample['metadata']['experience_required'] for sample in training_data]
        exp_distribution = pd.Series(exp_levels).value_counts()
        
        # Job category distribution  
        job_categories = [sample['metadata']['primary_keyword'] for sample in training_data]
        category_distribution = pd.Series(job_categories).value_counts()
        
        analysis = {
            'total_samples': len(training_data),
            'subject_coverage': subject_counts,
            'experience_distribution': exp_distribution.to_dict(),
            'category_distribution': category_distribution.head(10).to_dict(),
            'avg_prompt_length': sum(len(s['input']) for s in training_data) / len(training_data),
            'avg_response_length': sum(len(s['output']) for s in training_data) / len(training_data)
        }
        
        return analysis


def main():
    """Generate the course reasoning dataset"""
    
    dataset_builder = CourseCareerReasoningDataset()
    
    # Create training dataset
    training_data = dataset_builder.create_training_dataset(
        max_samples=5000,  # Start with 5K samples
        output_path="src/data/processed/course_reasoning_dataset.json"
    )
    
    # Analyze dataset quality
    analysis = dataset_builder.analyze_dataset_coverage(training_data)
    
    print("\\n" + "="*60)
    print("DATASET ANALYSIS")
    print("="*60)
    print(f"Total training samples: {analysis['total_samples']:,}")
    print(f"Average prompt length: {analysis['avg_prompt_length']:.0f} characters")
    print(f"Average response length: {analysis['avg_response_length']:.0f} characters")
    
    print("\\nSubject Coverage:")
    for subject, count in sorted(analysis['subject_coverage'].items(), key=lambda x: x[1], reverse=True):
        print(f"  {subject}: {count:,} samples")
        
    print("\\nTop Job Categories:")
    for category, count in analysis['category_distribution'].items():
        print(f"  {category}: {count:,} samples")
    
    # Save analysis
    with open("src/data/processed/dataset_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)
    
    print(f"\\nDataset ready for LLM fine-tuning!")
    print(f"Training data: src/data/processed/course_reasoning_dataset.json")


if __name__ == "__main__":
    main()
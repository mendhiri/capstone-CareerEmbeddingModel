"""
Career data utilities for Dash app
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any
import re

def load_real_career_data(data_path: str = "src/data/raw/djinni.parquet") -> pd.DataFrame:
    """Load real career data from parquet file"""
    try:
        df = pd.read_parquet(data_path)
        print(f"✅ Loaded {len(df)} real job postings from {data_path}")
        
        # Basic data cleaning
        if 'position' in df.columns:
            df = df.dropna(subset=['position'])
            df = df[df['position'].str.len() > 3]  # Filter very short titles
        
        if 'description' in df.columns:
            df = df.dropna(subset=['description']) 
            df = df[df['description'].str.len() > 50]  # Filter very short descriptions
            
        print(f"📊 After cleaning: {len(df)} valid job postings")
        return df
    except Exception as e:
        print(f"❌ Error loading real data: {e}")
        return pd.DataFrame()

def process_real_jobs_for_search(df: pd.DataFrame, sample_size: int = 100) -> List[Dict]:
    """Process real job data for semantic search"""
    if df.empty:
        print("❌ Empty dataframe provided")
        return []
    
    # Sample jobs for demo (to avoid overwhelming the UI)
    sample_df = df.sample(n=min(sample_size, len(df)), random_state=42)
    print(f"🔄 Processing {len(sample_df)} sampled jobs...")
    
    jobs = []
    for idx, row in sample_df.iterrows():
        try:
            # Clean and extract job info - use correct column names
            title = str(row.get('Position', 'Unknown Position')).strip()
            description = str(row.get('Long Description', '')).strip()
            company = str(row.get('Company Name', 'Unknown Company')).strip()
            
            # Skip if essential fields are missing
            if not title or title == 'Unknown Position' or len(description) < 50:
                continue
            
            # Clean description
            description_cleaned = clean_description(description)
            if len(description_cleaned) < 50:
                continue
                
            # Extract keywords from description
            keywords = extract_keywords_from_description(description_cleaned)
            
            job = {
                'id': idx,
                'title': title,
                'company': company,
                'description': description_cleaned[:500] + "..." if len(description_cleaned) > 500 else description_cleaned,
                'keywords': keywords,
                'original_data': True
            }
            jobs.append(job)
            
        except Exception as e:
            print(f"⚠️ Error processing job {idx}: {e}")
            continue
    
    print(f"✅ Successfully processed {len(jobs)} real jobs for search")
    return jobs

def clean_description(description: str) -> str:
    """Clean job description text"""
    # Remove HTML tags if any
    description = re.sub(r'<[^>]+>', '', description)
    
    # Remove excessive whitespace
    description = re.sub(r'\s+', ' ', description)
    
    # Remove special characters but keep basic punctuation
    description = re.sub(r'[^\w\s\.\,\!\?\-\+\#\(\)]', ' ', description)
    
    return description.strip()

def extract_keywords_from_description(description: str, max_keywords: int = 8) -> List[str]:
    """Extract key technologies and skills from job description"""
    # Common tech keywords to look for (expanded list)
    tech_keywords = [
        # Programming Languages
        'Python', 'JavaScript', 'Java', 'C++', 'C#', 'Go', 'Rust', 'Swift', 'Kotlin', 'PHP', 'Ruby', 'Scala',
        'TypeScript', 'Dart', 'R', 'MATLAB', 'Julia', 'Perl', 'Objective-C',
        
        # Frontend Frameworks/Libraries
        'React', 'Vue', 'Angular', 'Svelte', 'jQuery', 'Bootstrap', 'Tailwind', 'Material-UI', 'Sass', 'LESS',
        
        # Backend Frameworks
        'Django', 'Flask', 'FastAPI', 'Spring', 'Spring Boot', 'Node.js', 'Express', 'Nest.js', 'Laravel', 'Rails',
        'ASP.NET', 'Gin', 'Echo', 'Fiber',
        
        # Databases
        'PostgreSQL', 'MySQL', 'MongoDB', 'Redis', 'Elasticsearch', 'SQLite', 'Oracle', 'SQL Server', 'Cassandra',
        'DynamoDB', 'Firebase', 'Supabase', 'InfluxDB',
        
        # Cloud & Infrastructure
        'AWS', 'Azure', 'GCP', 'Google Cloud', 'Docker', 'Kubernetes', 'Terraform', 'Ansible', 'Jenkins',
        'GitLab CI', 'GitHub Actions', 'Helm', 'Istio', 'Prometheus', 'Grafana',
        
        # Machine Learning & AI
        'Machine Learning', 'Deep Learning', 'AI', 'TensorFlow', 'PyTorch', 'scikit-learn', 'Pandas', 'NumPy',
        'Keras', 'OpenCV', 'NLTK', 'SpaCy', 'Hugging Face', 'MLflow', 'Airflow',
        
        # DevOps & Tools
        'DevOps', 'CI/CD', 'Git', 'Linux', 'Unix', 'Bash', 'Nginx', 'Apache', 'Microservices', 'Serverless',
        'Lambda', 'API Gateway', 'Load Balancing',
        
        # APIs & Protocols
        'REST API', 'GraphQL', 'gRPC', 'WebSocket', 'OAuth', 'JWT', 'SOAP',
        
        # Methodologies & Practices
        'Agile', 'Scrum', 'Kanban', 'TDD', 'BDD', 'Clean Code', 'SOLID', 'Design Patterns',
        
        # Data & Analytics
        'SQL', 'NoSQL', 'ETL', 'Data Warehouse', 'Big Data', 'Hadoop', 'Spark', 'Kafka', 'Tableau', 'Power BI',
        'Looker', 'Snowflake', 'Databricks',
        
        # Mobile Development
        'React Native', 'Flutter', 'iOS', 'Android', 'Xamarin', 'Ionic',
        
        # Testing
        'Jest', 'Cypress', 'Selenium', 'Pytest', 'JUnit', 'Mocha', 'Testing', 'Unit Testing', 'Integration Testing'
    ]
    
    found_keywords = []
    description_upper = description.upper()
    
    # Look for exact matches (case-insensitive)
    for keyword in tech_keywords:
        if keyword.upper() in description_upper:
            found_keywords.append(keyword)
        
        if len(found_keywords) >= max_keywords:
            break
    
    # If no tech keywords found, try to extract from common patterns
    if not found_keywords:
        # Look for common programming patterns
        patterns = [
            r'\b(python|java|javascript|react|angular|vue)\b',
            r'\b(sql|database|api)\b',
            r'\b(cloud|aws|azure|docker)\b'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, description.lower())
            for match in matches:
                if match.title() not in found_keywords:
                    found_keywords.append(match.title())
                    
                if len(found_keywords) >= max_keywords:
                    break
    
    return found_keywords if found_keywords else ['General']

def create_career_categories() -> Dict[str, List[str]]:
    """Define career categories for filtering"""
    return {
        'Development': ['Developer', 'Engineer', 'Programmer', 'Frontend', 'Backend', 'Full Stack', 'Software'],
        'Data Science': ['Data Scientist', 'ML Engineer', 'AI', 'Analytics', 'Business Intelligence', 'Data Engineer'],
        'DevOps': ['DevOps', 'Cloud', 'Infrastructure', 'SRE', 'Platform Engineer', 'System Administrator'],
        'Management': ['Manager', 'Lead', 'Director', 'CTO', 'Team Lead', 'Product Manager', 'Tech Lead'],
        'Design': ['Designer', 'UX', 'UI', 'Product Designer', 'Visual Designer', 'Graphic Designer'],
        'QA': ['QA', 'Test', 'Quality Assurance', 'SDET', 'Automation', 'Testing'],
        'Mobile': ['Mobile', 'iOS', 'Android', 'React Native', 'Flutter', 'App Developer'],
        'Security': ['Security', 'Cybersecurity', 'InfoSec', 'Penetration', 'Security Engineer']
    }

def categorize_job(job_title: str) -> str:
    """Categorize job based on title"""
    categories = create_career_categories()
    title_upper = job_title.upper()
    
    for category, keywords in categories.items():
        for keyword in keywords:
            if keyword.upper() in title_upper:
                return category
    
    return 'Other'

def get_job_statistics(jobs: List[Dict]) -> Dict[str, Any]:
    """Get statistics about job data"""
    if not jobs:
        return {'total_jobs': 0, 'categories': {}, 'top_companies': {}, 'top_keywords': {}}
    
    categories = {}
    companies = {}
    keyword_counts = {}
    
    for job in jobs:
        # Count categories
        category = categorize_job(job['title'])
        categories[category] = categories.get(category, 0) + 1
        
        # Count companies
        company = job.get('company', 'Unknown')
        companies[company] = companies.get(company, 0) + 1
        
        # Count keywords
        for keyword in job.get('keywords', []):
            keyword_counts[keyword] = keyword_counts.get(keyword, 0) + 1
    
    return {
        'total_jobs': len(jobs),
        'categories': dict(sorted(categories.items(), key=lambda x: x[1], reverse=True)),
        'top_companies': dict(sorted(companies.items(), key=lambda x: x[1], reverse=True)[:10]),
        'top_keywords': dict(sorted(keyword_counts.items(), key=lambda x: x[1], reverse=True)[:15])
    }

def format_similarity_score(score: float) -> str:
    """Format similarity score with appropriate emoji and description"""
    if score >= 0.9:
        return f"🏆 {score:.1%} Perfect"
    elif score >= 0.8:
        return f"🥇 {score:.1%} Excellent" 
    elif score >= 0.7:
        return f"🥈 {score:.1%} Very Good"
    elif score >= 0.6:
        return f"🥉 {score:.1%} Good"
    elif score >= 0.5:
        return f"📊 {score:.1%} Fair"
    else:
        return f"📈 {score:.1%} Match"

def get_sample_queries() -> List[Dict[str, str]]:
    """Get sample search queries for different career domains"""
    return [
        {
            'query': 'Senior Python developer with Django and PostgreSQL experience',
            'description': 'Backend development with database expertise',
            'emoji': '🐍'
        },
        {
            'query': 'React frontend engineer with TypeScript and modern CSS frameworks',
            'description': 'Modern frontend development stack',
            'emoji': '⚛️'
        },
        {
            'query': 'Data scientist with machine learning and Python analytics experience',
            'description': 'Data science and ML engineering',
            'emoji': '📊'
        },
        {
            'query': 'DevOps engineer with Kubernetes, AWS, and CI/CD pipeline experience',
            'description': 'Cloud infrastructure and automation',
            'emoji': '☁️'
        },
        {
            'query': 'Full stack developer with both frontend and backend JavaScript skills',
            'description': 'End-to-end web development',
            'emoji': '🔧'
        },
        {
            'query': 'Mobile app developer with React Native or Flutter experience',
            'description': 'Cross-platform mobile development',
            'emoji': '📱'
        },
        {
            'query': 'AI engineer with deep learning and computer vision expertise',
            'description': 'Artificial intelligence and ML specialization',
            'emoji': '🤖'
        },
        {
            'query': 'Product manager with technical background and agile methodology experience',
            'description': 'Technical product management and strategy',
            'emoji': '📋'
        }
    ]

def filter_jobs_by_similarity_threshold(results: List[Dict], min_similarity: float = 0.3) -> List[Dict]:
    """Filter search results by minimum similarity threshold"""
    return [job for job in results if job['similarity'] >= min_similarity]

def get_top_companies_in_results(results: List[Dict]) -> Dict[str, int]:
    """Get company distribution in search results"""
    companies = {}
    for job in results:
        company = job.get('company', 'Unknown')
        companies[company] = companies.get(company, 0) + 1
    return dict(sorted(companies.items(), key=lambda x: x[1], reverse=True))

def analyze_search_query(query: str) -> Dict[str, Any]:
    """Analyze the search query to extract intent and keywords"""
    query_lower = query.lower()
    
    # Detect seniority level
    seniority = 'Not specified'
    if any(word in query_lower for word in ['senior', 'lead', 'principal', 'staff']):
        seniority = 'Senior'
    elif any(word in query_lower for word in ['junior', 'entry', 'intern']):
        seniority = 'Junior'
    elif any(word in query_lower for word in ['mid', 'middle']):
        seniority = 'Mid-level'
    
    # Detect domain
    domain = 'General'
    if any(word in query_lower for word in ['frontend', 'frontend', 'react', 'vue', 'angular']):
        domain = 'Frontend'
    elif any(word in query_lower for word in ['backend', 'api', 'server', 'database']):
        domain = 'Backend'
    elif any(word in query_lower for word in ['fullstack', 'full-stack', 'full stack']):
        domain = 'Full Stack'
    elif any(word in query_lower for word in ['data', 'scientist', 'analytics', 'ml', 'ai']):
        domain = 'Data Science'
    elif any(word in query_lower for word in ['devops', 'cloud', 'infrastructure', 'kubernetes']):
        domain = 'DevOps'
    elif any(word in query_lower for word in ['mobile', 'ios', 'android', 'flutter', 'react native']):
        domain = 'Mobile'
    
    return {
        'seniority': seniority,
        'domain': domain,
        'query_length': len(query.split()),
        'has_technologies': any(tech.lower() in query_lower for tech in [
            'python', 'javascript', 'react', 'vue', 'angular', 'node', 'django', 'flask',
            'aws', 'azure', 'docker', 'kubernetes', 'postgresql', 'mongodb'
        ])
    }
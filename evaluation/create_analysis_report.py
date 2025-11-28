"""
Comprehensive visualization and reporting for career embedding model training.
Includes EDA, pre/post fine-tuning analysis, and training metrics visualization.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import re
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any
import logging
from datetime import datetime
import mlflow
import mlflow.tracking
import sys
import os

sys.path.append(str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# Import evaluation metrics
try:
    from scripts.run_embed_simcse import extract_job_category
    from src.evaluation.metrics import CareerEmbeddingEvaluator
    EVALUATION_AVAILABLE = True
except ImportError:
    EVALUATION_AVAILABLE = False
    logger.warning("Evaluation metrics not available - some features will be disabled")

# Try to import UMAP, handle if not available
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    logger.warning("UMAP not available. Install with: pip install umap-learn")

class CareerEmbeddingAnalyzer:
    """Comprehensive analysis and visualization for career embedding models"""
    
    def __init__(
        self,
        data_path: str = "src/data/raw/djinni.parquet",
        base_model_path: str = "sentence-transformers/all-MiniLM-L6-v2",
        finetuned_model_path: str = "models/career-embedding-simcse-v4",
        output_dir: str = "figure/analysis"
    ):
        self.data_path = data_path
        self.base_model_path = base_model_path
        self.finetuned_model_path = finetuned_model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Data containers
        self.df = None
        self.base_model = None
        self.finetuned_model = None
        self.sample_jobs = None
        
        # Embeddings
        self.base_embeddings = None
        self.finetuned_embeddings = None
        
        # Analysis results
        self.analysis_results = {}
        self.evaluation_results = {}
        
        # Initialize evaluator if available
        if EVALUATION_AVAILABLE:
            self.evaluator = CareerEmbeddingEvaluator()
        else:
            self.evaluator = None
    
    def load_data(self):
        """Load and prepare career data"""
        logger.info("Loading career data...")
        
        self.df = pd.read_parquet(self.data_path)
        logger.info(f"Loaded {len(self.df)} job postings")
        
        # Basic cleaning
        self.df = self.df.dropna(subset=['Position', 'Long Description'])
        self.df = self.df[self.df['Position'].str.len() > 3]
        self.df = self.df[self.df['Long Description'].str.len() > 50]
        
        logger.info(f"After cleaning: {len(self.df)} valid jobs")
        
        # Sample for visualization (to manage computation)
        self.sample_jobs = self.df.sample(n=min(2000, len(self.df)), random_state=42)
        logger.info(f"Using {len(self.sample_jobs)} jobs for visualization")
        
    def load_models(self):
        """Load base and fine-tuned models"""
        logger.info("Loading models...")
        
        try:
            self.base_model = SentenceTransformer(self.base_model_path)
            logger.info(f"Loaded base model: {self.base_model_path}")
        except Exception as e:
            logger.error(f"Error loading base model: {e}")
            
        try:
            if Path(self.finetuned_model_path).exists():
                self.finetuned_model = SentenceTransformer(self.finetuned_model_path)
                logger.info(f"Loaded fine-tuned model: {self.finetuned_model_path}")
            else:
                logger.warning(f"Fine-tuned model not found: {self.finetuned_model_path}")
        except Exception as e:
            logger.error(f"Error loading fine-tuned model: {e}")
    
    def create_embedding_comparison(self):
        """Create comprehensive embedding comparison between base and fine-tuned models"""
        logger.info("Creating embedding comparison analysis...")
        
        # Check if both models are available
        if not self.base_model:
            logger.error("Base model not loaded. Cannot create comparison.")
            return
            
        if not self.finetuned_model:
            logger.error("Fine-tuned model not found. Cannot create comparison.")
            return
        
        # Generate embeddings for comparison
        self.generate_embeddings_comparison()
        
        # Create visualization plots
        if self.base_embeddings is not None and self.finetuned_embeddings is not None:
            self.create_embedding_visualizations()
        else:
            logger.error("Failed to generate embeddings for comparison")
    
    def save_embeddings_for_future_use(self):
        """Save generated embeddings for future analysis"""
        if self.base_embeddings is not None and self.finetuned_embeddings is not None:
            embedding_data = {
                'base_embeddings': self.base_embeddings,
                'finetuned_embeddings': self.finetuned_embeddings,
                'sample_jobs': self.sample_jobs.to_dict('records'),
                'categories': self._categorize_jobs(self.sample_jobs['Position'])
            }
            
            np.save(self.output_dir / 'embedding_comparison_data.npy', embedding_data)
            logger.info(f"Embeddings saved to {self.output_dir / 'embedding_comparison_data.npy'}")
    
    def create_eda_visualizations(self):
        """Create exploratory data analysis visualizations"""
        logger.info("Creating EDA visualizations...")
        
        # 1. Job distribution by position
        self._plot_job_distribution()
        
        # 2. Company distribution
        self._plot_company_distribution()
        
        # 3. Job description length analysis
        self._plot_description_analysis()
        
        # 4. Technology stack analysis
        self._plot_technology_stack()
        
        # 5. Geographic distribution
        self._plot_geographic_distribution()
        
        # 6. Career level analysis
        self._plot_career_levels()
        
        logger.info("EDA visualizations completed")
        """Create exploratory data analysis visualizations"""
        logger.info("Creating EDA visualizations...")
        
        # 1. Job distribution by position
        self._plot_job_distribution()
        
        # 2. Company distribution
        self._plot_company_distribution()
        
        # 3. Job description length analysis
        self._plot_description_analysis()
        
        # 4. Technology stack analysis
        self._plot_technology_stack()
        
        # 5. Geographic distribution
        self._plot_geographic_distribution()
        
        # 6. Career level analysis
        self._plot_career_levels()
        
        logger.info("EDA visualizations completed")
    
    def _plot_job_distribution(self):
        """Plot job position distribution"""
        # Check if plot already exists
        output_file = self.output_dir / "job_distribution.png"
        if output_file.exists():
            logger.info(f"Job distribution plot already exists at {output_file}, skipping...")
            return
            
        logger.info("Generating job distribution plot...")
        # Categorize jobs
        categories = self._categorize_jobs(self.df['Position'])
        category_counts = pd.Series(categories).value_counts()
        
        # Create plotly figure
        fig = px.bar(
            x=category_counts.values,
            y=category_counts.index,
            orientation='h',
            title="Distribution of Job Categories",
            labels={'x': 'Number of Jobs', 'y': 'Category'},
            color=category_counts.values,
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(
            height=600,
            showlegend=False,
            title_font_size=16,
            font_size=12
        )
        
        fig.write_image(self.output_dir / "job_distribution.png", width=1200, height=600)
        
        return category_counts
    
    def _plot_company_distribution(self):
        """Plot top companies distribution"""
        # Check if plot already exists
        output_file = self.output_dir / "company_distribution.png"
        if output_file.exists():
            logger.info(f"Company distribution plot already exists at {output_file}, skipping...")
            return
            
        logger.info("Generating company distribution plot...")
        company_counts = self.df['Company Name'].value_counts().head(20)
        
        fig = px.bar(
            x=company_counts.values,
            y=company_counts.index,
            orientation='h',
            title="Top 20 Companies by Job Postings",
            labels={'x': 'Number of Job Postings', 'y': 'Company'},
            color=company_counts.values,
            color_continuous_scale='plasma'
        )
        
        fig.update_layout(
            height=800,
            showlegend=False,
            title_font_size=16,
            font_size=12
        )
        
        fig.write_image(self.output_dir / "company_distribution.png", width=1200, height=600)
    
    def _plot_description_analysis(self):
        """Analyze job description characteristics"""
        # Check if plot already exists
        output_file = self.output_dir / "description_analysis.png"
        if output_file.exists():
            logger.info(f"Description analysis plot already exists at {output_file}, skipping...")
            return
            
        logger.info("Generating description analysis plot...")
        # Calculate description lengths
        self.df['desc_length'] = self.df['Long Description'].str.len()
        self.df['desc_words'] = self.df['Long Description'].str.split().str.len()
        
        # Create subplot figure
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Distribution of Description Length (Characters)',
                'Distribution of Description Length (Words)',
                'Description Length by Job Category',
                'Average Description Length by Company'
            ]
        )
        
        # Length distribution (characters)
        fig.add_trace(
            go.Histogram(x=self.df['desc_length'], nbinsx=50, name='Characters'),
            row=1, col=1
        )
        
        # Length distribution (words)
        fig.add_trace(
            go.Histogram(x=self.df['desc_words'], nbinsx=50, name='Words'),
            row=1, col=2
        )
        
        # Length by category
        categories = self._categorize_jobs(self.df['Position'])
        df_with_categories = self.df.copy()
        df_with_categories['Category'] = categories
        
        for category in df_with_categories['Category'].unique():
            if category != 'Other':  # Skip 'Other' to reduce clutter
                cat_data = df_with_categories[df_with_categories['Category'] == category]['desc_length']
                fig.add_trace(
                    go.Box(y=cat_data, name=category),
                    row=2, col=1
                )
        
        # Average length by top companies
        top_companies = self.df['Company Name'].value_counts().head(10).index
        company_avg_length = self.df[self.df['Company Name'].isin(top_companies)].groupby('Company Name')['desc_length'].mean().sort_values(ascending=False)
        
        fig.add_trace(
            go.Bar(x=company_avg_length.values, y=company_avg_length.index, orientation='h'),
            row=2, col=2
        )
        
        fig.update_layout(
            height=800,
            title="Job Description Analysis",
            showlegend=False
        )
        
        fig.write_image(self.output_dir / "description_analysis.png", width=1200, height=800)
    
    def _plot_technology_stack(self):
        """Analyze technology stack mentions"""
        # Check if plot already exists
        output_file = self.output_dir / "technology_stack.png"
        if output_file.exists():
            logger.info(f"Technology stack plot already exists at {output_file}, skipping...")
            return
            
        logger.info("Generating technology stack plot...")
        # Define technology categories
        tech_categories = {
            'Frontend': ['react', 'vue', 'angular', 'javascript', 'typescript', 'html', 'css'],
            'Backend': ['python', 'java', 'node', 'php', 'c#', 'go', 'rust'],
            'Database': ['postgresql', 'mysql', 'mongodb', 'redis', 'elasticsearch'],
            'DevOps': ['docker', 'kubernetes', 'aws', 'azure', 'jenkins', 'gitlab'],
            'ML/AI': ['tensorflow', 'pytorch', 'scikit', 'pandas', 'numpy']
        }
        
        # Count technology mentions
        tech_counts = {}
        all_descriptions = ' '.join(self.df['Long Description'].str.lower())
        
        for category, techs in tech_categories.items():
            category_count = 0
            for tech in techs:
                count = len(re.findall(rf'\b{tech}\b', all_descriptions))
                category_count += count
            tech_counts[category] = category_count
        
        # Create technology stack visualization
        fig = px.pie(
            values=list(tech_counts.values()),
            names=list(tech_counts.keys()),
            title="Technology Stack Distribution in Job Postings"
        )
        
        fig.update_layout(
            height=600,
            title_font_size=16,
            font_size=12
        )
        
        fig.write_image(self.output_dir / "technology_stack.png", width=1200, height=600)
        
        return tech_counts
    
    def _plot_geographic_distribution(self):
        """Analyze geographic distribution if location data is available"""
        # Check if plot already exists
        output_file = self.output_dir / "geographic_distribution.png"
        if output_file.exists():
            logger.info(f"Geographic distribution plot already exists at {output_file}, skipping...")
            return
            
        logger.info("Generating geographic distribution plot...")
        # Extract city information from job descriptions or titles
        ukraine_cities = ['київ', 'харків', 'львів', 'одеса', 'дніпро', 'запоріжжя']
        other_locations = ['remote', 'віддалено', 'office', 'офіс']
        
        city_counts = {}
        all_text = (self.df['Position'] + ' ' + self.df['Long Description']).str.lower()
        
        for city in ukraine_cities:
            count = all_text.str.contains(city, na=False).sum()
            if count > 0:
                city_counts[city.title()] = count
        
        for location in other_locations:
            count = all_text.str.contains(location, na=False).sum()
            if count > 0:
                city_counts[location.title()] = count
        
        if city_counts:
            fig = px.bar(
                x=list(city_counts.keys()),
                y=list(city_counts.values()),
                title="Geographic Distribution of Job Opportunities",
                labels={'x': 'Location', 'y': 'Number of Mentions'}
            )
            
            fig.update_layout(
                height=500,
                title_font_size=16,
                font_size=12,
                xaxis_tickangle=-45
            )
            
            fig.write_image(self.output_dir / "geographic_distribution.png", width=1200, height=600)
    
    def _plot_career_levels(self):
        """Analyze career levels distribution"""
        # Check if plot already exists
        output_file = self.output_dir / "career_levels.png"
        if output_file.exists():
            logger.info(f"Career levels plot already exists at {output_file}, skipping...")
            return
            
        logger.info("Generating career levels plot...")
        levels = ['junior', 'middle', 'senior', 'lead', 'principal', 'intern', 'trainee']
        level_counts = {}
        
        all_positions = self.df['Position'].str.lower()
        
        for level in levels:
            count = all_positions.str.contains(level, na=False).sum()
            if count > 0:
                level_counts[level.title()] = count
        
        if level_counts:
            fig = px.bar(
                x=list(level_counts.keys()),
                y=list(level_counts.values()),
                title="Career Level Distribution",
                labels={'x': 'Career Level', 'y': 'Number of Positions'},
                color=list(level_counts.values()),
                color_continuous_scale='blues'
            )
            
            fig.update_layout(
                height=500,
                showlegend=False,
                title_font_size=16,
                font_size=12
            )
            
            fig.write_image(self.output_dir / "career_levels.png", width=1200, height=600)
    
    def generate_embeddings_comparison(self):
        """Generate embeddings for pre/post fine-tuning comparison"""
        logger.info("Generating embeddings for comparison...")
        
        if not self.base_model or not self.finetuned_model:
            logger.error("Models not loaded. Cannot generate embeddings.")
            return
        
        # Prepare job texts
        job_texts = []
        for _, row in self.sample_jobs.iterrows():
            text = f"{row['Position']} - {row['Long Description'][:200]}"
            job_texts.append(text)
        
        # Generate embeddings
        logger.info("Generating base model embeddings...")
        self.base_embeddings = self.base_model.encode(job_texts, show_progress_bar=True)
        
        logger.info("Generating fine-tuned model embeddings...")
        self.finetuned_embeddings = self.finetuned_model.encode(job_texts, show_progress_bar=True)
        
        logger.info("Embeddings generated successfully")
    
    def create_embedding_visualizations(self):
        """Create pre/post fine-tuning embedding visualizations"""
        logger.info("Creating embedding visualizations...")
        
        if self.base_embeddings is None or self.finetuned_embeddings is None:
            logger.error("Embeddings not generated. Call generate_embeddings_comparison first.")
            return
        
        # Create categories for coloring
        categories = self._categorize_jobs(self.sample_jobs['Position'])
        
        # 1. t-SNE visualization
        self._plot_tsne_comparison(categories)
        
        # 2. PCA visualization
        self._plot_pca_comparison(categories)
        
        # 3. UMAP visualization
        self._plot_umap_comparison(categories)
        
        # 4. Similarity analysis
        self._plot_similarity_analysis()
        
        logger.info("Embedding visualizations completed")
    
    def _plot_tsne_comparison(self, categories):
        """Create t-SNE comparison plots"""
        # Check if plot already exists
        output_file = self.output_dir / "tsne_comparison.png"
        if output_file.exists():
            logger.info(f"t-SNE plot already exists at {output_file}, skipping...")
            return
            
        logger.info("Generating t-SNE visualization...")
        # Calculate t-SNE for both embeddings
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        
        base_tsne = tsne.fit_transform(self.base_embeddings)
        finetuned_tsne = tsne.fit_transform(self.finetuned_embeddings)
        
        # Create subplot
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['Base Model (t-SNE)', 'Fine-tuned Model (t-SNE)'],
            specs=[[{'type': 'scatter'}, {'type': 'scatter'}]]
        )
        
        # Color map for categories with extended color palette and debugging
        unique_categories = list(set(categories))
        print(f"DEBUG: Found {len(unique_categories)} unique categories: {unique_categories}")
        
        # Use multiple color palettes to ensure we have enough colors
        all_colors = (
            px.colors.qualitative.Set3 + 
            px.colors.qualitative.Pastel + 
            px.colors.qualitative.Set2 + 
            px.colors.qualitative.Bold +
            px.colors.qualitative.Dark2 +
            px.colors.qualitative.Light24
        )
        
        # Ensure we have enough colors for all categories
        colors = all_colors[:len(unique_categories)]
        if len(unique_categories) > len(colors):
            # If we still don't have enough colors, generate additional ones
            import random
            random.seed(42)  # For reproducible colors
            additional_colors = [f"rgb({random.randint(50,255)},{random.randint(50,255)},{random.randint(50,255)})" 
                               for _ in range(len(unique_categories) - len(colors))]
            colors.extend(additional_colors)
        
        color_map = dict(zip(unique_categories, colors))
        print(f"DEBUG: Created color map with {len(color_map)} entries")
        
        # Base model plot
        for i, category in enumerate(unique_categories):
            mask = [c == category for c in categories]
            if any(mask):
                # Safe color access with fallback
                category_color = color_map.get(category, f"rgb({(i*47)%255},{(i*73)%255},{(i*97)%255})")
                fig.add_trace(
                    go.Scatter(
                        x=base_tsne[mask, 0],
                        y=base_tsne[mask, 1],
                        mode='markers',
                        name=f'{category} (Base)',
                        marker=dict(color=category_color, size=6),
                        legendgroup=category
                    ),
                    row=1, col=1
                )
        
        # Fine-tuned model plot
        for i, category in enumerate(unique_categories):
            mask = [c == category for c in categories]
            if any(mask):
                # Safe color access with fallback
                category_color = color_map.get(category, f"rgb({(i*47)%255},{(i*73)%255},{(i*97)%255})")
                fig.add_trace(
                    go.Scatter(
                        x=finetuned_tsne[mask, 0],
                        y=finetuned_tsne[mask, 1],
                        mode='markers',
                        name=f'{category} (Fine-tuned)',
                        marker=dict(color=category_color, size=6),
                        legendgroup=category,
                        showlegend=False
                    ),
                    row=1, col=2
                )
        
        fig.update_layout(
            title="t-SNE Visualization: Base vs Fine-tuned Model",
            height=600,
            title_font_size=16
        )
        
        fig.write_image(self.output_dir / "tsne_comparison.png", width=1200, height=600)
    
    def _plot_pca_comparison(self, categories):
        """Create PCA comparison plots"""
        # Check if plot already exists
        output_file = self.output_dir / "pca_comparison.png"
        if output_file.exists():
            logger.info(f"PCA plot already exists at {output_file}, skipping...")
            return
            
        logger.info("Generating PCA visualization...")
        # Calculate PCA for both embeddings
        pca = PCA(n_components=2, random_state=42)
        
        base_pca = pca.fit_transform(self.base_embeddings)
        finetuned_pca = pca.fit_transform(self.finetuned_embeddings)
        
        # Create subplot
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['Base Model (PCA)', 'Fine-tuned Model (PCA)'],
            specs=[[{'type': 'scatter'}, {'type': 'scatter'}]]
        )
        
        # Color map for categories with extended color palette
        unique_categories = list(set(categories))
        
        # Use multiple color palettes to ensure we have enough colors
        all_colors = (
            px.colors.qualitative.Set3 + 
            px.colors.qualitative.Pastel + 
            px.colors.qualitative.Set2 + 
            px.colors.qualitative.Bold +
            px.colors.qualitative.Dark2
        )
        
        # Ensure we have enough colors for all categories
        colors = all_colors[:len(unique_categories)]
        if len(unique_categories) > len(colors):
            # If we still don't have enough colors, generate additional ones
            import random
            random.seed(42)  # For reproducible colors
            additional_colors = [f"rgb({random.randint(50,255)},{random.randint(50,255)},{random.randint(50,255)})" 
                               for _ in range(len(unique_categories) - len(colors))]
            colors.extend(additional_colors)
        
        color_map = dict(zip(unique_categories, colors))
        
        # Base model plot
        for i, category in enumerate(unique_categories):
            mask = [c == category for c in categories]
            if any(mask):
                # Safe color access with fallback
                category_color = color_map.get(category, f"rgb({(i*47)%255},{(i*73)%255},{(i*97)%255})")
                fig.add_trace(
                    go.Scatter(
                        x=base_pca[mask, 0],
                        y=base_pca[mask, 1],
                        mode='markers',
                        name=f'{category}',
                        marker=dict(color=category_color, size=6),
                        legendgroup=category
                    ),
                    row=1, col=1
                )
        
        # Fine-tuned model plot
        for i, category in enumerate(unique_categories):
            mask = [c == category for c in categories]
            if any(mask):
                # Safe color access with fallback
                category_color = color_map.get(category, f"rgb({(i*47)%255},{(i*73)%255},{(i*97)%255})")
                fig.add_trace(
                    go.Scatter(
                        x=finetuned_pca[mask, 0],
                        y=finetuned_pca[mask, 1],
                        mode='markers',
                        name=f'{category}',
                        marker=dict(color=category_color, size=6),
                        legendgroup=category,
                        showlegend=False
                    ),
                    row=1, col=2
                )
        
        fig.update_layout(
            title="PCA Visualization: Base vs Fine-tuned Model",
            height=600,
            title_font_size=16
        )
        
        fig.write_image(self.output_dir / "pca_comparison.png", width=1200, height=600)
    
    def _plot_umap_comparison(self, categories):
        """Create UMAP comparison plots"""
        # Check if plot already exists
        output_file = self.output_dir / "umap_comparison.png"
        if output_file.exists():
            logger.info(f"UMAP plot already exists at {output_file}, skipping...")
            return
            
        if not UMAP_AVAILABLE:
            logger.warning("UMAP not available. Skipping UMAP visualization.")
            return
            
        try:
            logger.info("Generating UMAP visualization...")
            # Calculate UMAP for both embeddings
            reducer = umap.UMAP(n_components=2, random_state=42)
            
            base_umap = reducer.fit_transform(self.base_embeddings)
            finetuned_umap = reducer.fit_transform(self.finetuned_embeddings)
            
            # Create subplot
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=['Base Model (UMAP)', 'Fine-tuned Model (UMAP)'],
                specs=[[{'type': 'scatter'}, {'type': 'scatter'}]]
            )
            
            # Color map for categories with extended color palette
            unique_categories = list(set(categories))
            
            # Use multiple color palettes to ensure we have enough colors
            all_colors = (
                px.colors.qualitative.Set3 + 
                px.colors.qualitative.Pastel + 
                px.colors.qualitative.Set2 + 
                px.colors.qualitative.Bold +
                px.colors.qualitative.Dark2
            )
            
            # Ensure we have enough colors for all categories
            colors = all_colors[:len(unique_categories)]
            if len(unique_categories) > len(colors):
                # If we still don't have enough colors, generate additional ones
                import random
                random.seed(42)  # For reproducible colors
                additional_colors = [f"rgb({random.randint(50,255)},{random.randint(50,255)},{random.randint(50,255)})" 
                                   for _ in range(len(unique_categories) - len(colors))]
                colors.extend(additional_colors)
            
            color_map = dict(zip(unique_categories, colors))
            
            # Base model plot
            for i, category in enumerate(unique_categories):
                mask = [c == category for c in categories]
                if any(mask):
                    # Safe color access with fallback
                    category_color = color_map.get(category, f"rgb({(i*47)%255},{(i*73)%255},{(i*97)%255})")
                    fig.add_trace(
                        go.Scatter(
                            x=base_umap[mask, 0],
                            y=base_umap[mask, 1],
                            mode='markers',
                            name=f'{category}',
                            marker=dict(color=category_color, size=6),
                            legendgroup=category
                        ),
                        row=1, col=1
                    )
            
            # Fine-tuned model plot
            for i, category in enumerate(unique_categories):
                mask = [c == category for c in categories]
                if any(mask):
                    # Safe color access with fallback
                    category_color = color_map.get(category, f"rgb({(i*47)%255},{(i*73)%255},{(i*97)%255})")
                    fig.add_trace(
                        go.Scatter(
                            x=finetuned_umap[mask, 0],
                            y=finetuned_umap[mask, 1],
                            mode='markers',
                            name=f'{category}',
                            marker=dict(color=category_color, size=6),
                            legendgroup=category,
                            showlegend=False
                        ),
                        row=1, col=2
                    )
            
            fig.update_layout(
                title="UMAP Visualization: Base vs Fine-tuned Model",
                height=600,
                title_font_size=16
            )
            
            fig.write_image(self.output_dir / "umap_comparison.png", width=1200, height=600)
            
        except Exception as e:
            logger.error(f"Error creating UMAP visualization: {e}")
    
    def _plot_similarity_analysis(self):
        """Analyze and plot embedding similarity improvements"""
        # Check if plot already exists
        output_file = self.output_dir / "similarity_analysis.png"
        if output_file.exists():
            logger.info(f"Similarity analysis plot already exists at {output_file}, skipping...")
            return
            
        logger.info("Generating similarity analysis...")
        # Calculate intra-category similarity for both models
        categories = self._categorize_jobs(self.sample_jobs['Position'])
        unique_categories = list(set(categories))
        
        base_similarities = []
        finetuned_similarities = []
        category_names = []
        
        for category in unique_categories:
            if category == 'Other':
                continue
                
            # Get indices for this category
            indices = [i for i, c in enumerate(categories) if c == category]
            
            if len(indices) < 5:  # Need at least 5 jobs for meaningful similarity
                continue
                
            # Calculate average intra-category similarity
            base_cat_embeddings = self.base_embeddings[indices]
            finetuned_cat_embeddings = self.finetuned_embeddings[indices]
            
            # Calculate similarity matrices
            base_sim_matrix = cosine_similarity(base_cat_embeddings)
            finetuned_sim_matrix = cosine_similarity(finetuned_cat_embeddings)
            
            # Get upper triangle (excluding diagonal)
            triu_indices = np.triu_indices(len(indices), k=1)
            
            base_avg_sim = base_sim_matrix[triu_indices].mean()
            finetuned_avg_sim = finetuned_sim_matrix[triu_indices].mean()
            
            base_similarities.append(base_avg_sim)
            finetuned_similarities.append(finetuned_avg_sim)
            category_names.append(category)
        
        # Create comparison plot
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='Base Model',
            x=category_names,
            y=base_similarities,
            marker_color='lightblue'
        ))
        
        fig.add_trace(go.Bar(
            name='Fine-tuned Model',
            x=category_names,
            y=finetuned_similarities,
            marker_color='darkblue'
        ))
        
        fig.update_layout(
            title='Intra-Category Similarity: Base vs Fine-tuned Model',
            xaxis_title='Job Category',
            yaxis_title='Average Cosine Similarity',
            barmode='group',
            height=600,
            title_font_size=16,
            xaxis_tickangle=-45
        )
        
        fig.write_image(self.output_dir / "similarity_analysis.png", width=1200, height=600)
        
        # Store results
        self.analysis_results['similarity_analysis'] = {
            'categories': category_names,
            'base_similarities': base_similarities,
            'finetuned_similarities': finetuned_similarities,
            'improvements': [ft - base for base, ft in zip(base_similarities, finetuned_similarities)]
        }
    
    def create_tokenizer_analysis(self):
        """Analyze tokenizer improvements if expansion was performed"""
        logger.info("Creating tokenizer analysis...")
        
        # Check if expanded tokenizer exists
        expanded_tokenizer_path = f"{self.finetuned_model_path}-expanded-tokenizer"
        expansion_info_path = Path(expanded_tokenizer_path) / "tokenizer_expansion.json"
        
        if expansion_info_path.exists():
            with open(expansion_info_path, 'r') as f:
                expansion_info = json.load(f)
            
            # Create tokenizer comparison visualization
            self._plot_tokenizer_comparison(expansion_info)
        else:
            logger.info("No tokenizer expansion information found")
    
    def _plot_tokenizer_comparison(self, expansion_info):
        """Plot tokenizer expansion analysis"""
        added_terms = expansion_info.get('added_terms', [])
        
        if not added_terms:
            return
        
        # Categorize added terms
        term_categories = {
            'Frameworks': [],
            'Databases': [],
            'Languages': [],
            'Tools': [],
            'Ukrainian': [],
            'Other': []
        }
        
        framework_terms = ['fastapi', 'vue.js', 'react.js', 'angular.js', 'node.js', 'next.js']
        database_terms = ['postgresql', 'mongodb', 'redis', 'elasticsearch']
        language_terms = ['typescript', 'javascript', 'python', 'java']
        tool_terms = ['docker', 'kubernetes', 'aws', 'azure', 'jenkins']
        ukrainian_terms = ['віддалено', 'київ', 'харків', 'львів', 'розробник', 'програміст']
        
        for term in added_terms:
            term_lower = term.lower()
            if any(fw in term_lower for fw in framework_terms):
                term_categories['Frameworks'].append(term)
            elif any(db in term_lower for db in database_terms):
                term_categories['Databases'].append(term)
            elif any(lang in term_lower for lang in language_terms):
                term_categories['Languages'].append(term)
            elif any(tool in term_lower for tool in tool_terms):
                term_categories['Tools'].append(term)
            elif any(ukr in term_lower for ukr in ukrainian_terms):
                term_categories['Ukrainian'].append(term)
            else:
                term_categories['Other'].append(term)
        
        # Create pie chart
        categories = [cat for cat, terms in term_categories.items() if terms]
        counts = [len(terms) for cat, terms in term_categories.items() if terms]
        
        if categories:
            fig = px.pie(
                values=counts,
                names=categories,
                title=f"Tokenizer Vocabulary Expansion ({len(added_terms)} terms added)"
            )
            
            fig.update_layout(
                height=600,
                title_font_size=16,
                font_size=12
            )
            
            fig.write_image(self.output_dir / "tokenizer_expansion.png", width=1200, height=600)
    
    def generate_comprehensive_report(self):
        """Generate comprehensive analysis summary"""
        logger.info("Generating comprehensive analysis summary...")
        
        # Save analysis results to JSON
        summary = {
            "dataset_info": {
                "total_jobs": len(self.df),
                "categories": dict(pd.Series(self._categorize_jobs(self.df['Position'])).value_counts()),
                "top_companies": dict(self.df['Company Name'].value_counts().head(10)),
                "avg_description_length": float(self.df['Long Description'].str.len().mean())
            },
            "analysis_timestamp": datetime.now().isoformat(),
            "base_model": self.base_model_path,
            "finetuned_model": self.finetuned_model_path if self.finetuned_model else None
        }
        
        # Save summary to JSON
        with open(self.output_dir / "analysis_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Analysis summary saved to {self.output_dir / 'analysis_summary.json'}")
    
    def evaluate_models_quantitatively(self):
        """Evaluate models using comprehensive quantitative metrics."""
        if not EVALUATION_AVAILABLE or not self.evaluator:
            logger.warning("Quantitative evaluation not available - skipping metrics calculation")
            return
        
        if not self.base_model or not self.finetuned_model:
            logger.warning("Both base and fine-tuned models required for quantitative evaluation")
            return
        
        logger.info("Starting comprehensive quantitative evaluation...")
        
        # Prepare evaluation data
        sample_size = min(3000, len(self.df))  # Use reasonable sample for evaluation
        eval_indices = np.random.choice(len(self.df), sample_size, replace=False, random_state=42)
        
        eval_texts = []
        eval_categories = []
        
        for idx in eval_indices:
            row = self.df.iloc[idx]
            # Combine position and description for evaluation
            text = f"{row['Position']} {row['Long Description']}"
            eval_texts.append(text)
            eval_categories.append(self._extract_job_category(text))
        
        logger.info(f"Evaluating models on {len(eval_texts)} samples")
        
        # Compare models
        try:
            comparison_results = self.evaluator.compare_models(
                self.base_model, 
                self.finetuned_model, 
                eval_texts, 
                eval_categories
            )
            
            self.evaluation_results = comparison_results
            
            # Log key metrics
            self._log_evaluation_metrics(comparison_results)
            
            # Create evaluation visualizations
            self._visualize_quantitative_metrics(comparison_results)
            
            logger.info("Quantitative evaluation completed successfully")
            
        except Exception as e:
            logger.error(f"Quantitative evaluation failed: {e}")
    
    def _log_evaluation_metrics(self, results: Dict[str, Any]):
        """Log key evaluation metrics."""
        base_results = results['base_model_results']
        ft_results = results['finetuned_model_results']
        improvements = results['improvements']
        
        print("\n" + "="*60)
        print("QUANTITATIVE EVALUATION RESULTS")
        print("="*60)
        
        # STS Metrics
        print("\n🧪 SEMANTIC TEXTUAL SIMILARITY (STS) METRICS:")
        print(f"Spearman Correlation:")
        print(f"  Base: {base_results['spearman_correlation']:.4f}")
        print(f"  Fine-tuned: {ft_results['spearman_correlation']:.4f}")
        print(f"  Improvement: {improvements.get('spearman_correlation_improvement_%', 0):.2f}%")
        
        print(f"\\nPearson Correlation:")
        print(f"  Base: {base_results['pearson_correlation']:.4f}")
        print(f"  Fine-tuned: {ft_results['pearson_correlation']:.4f}")
        print(f"  Improvement: {improvements.get('pearson_correlation_improvement_%', 0):.2f}%")
        
        # Retrieval Metrics
        print(f"\\n🎯 RETRIEVAL QUALITY (CBF) METRICS:")
        print(f"Cosine Similarity Gap:")
        print(f"  Base: {base_results['cosine_similarity_gap']:.4f}")
        print(f"  Fine-tuned: {ft_results['cosine_similarity_gap']:.4f}")
        print(f"  Improvement: {improvements.get('cosine_similarity_gap_improvement_%', 0):.2f}%")
        
        print(f"\\nMean Reciprocal Rank (MRR):")
        print(f"  Base: {base_results['mrr']:.4f}")
        print(f"  Fine-tuned: {ft_results['mrr']:.4f}")
        print(f"  Improvement: {improvements.get('mrr_improvement_%', 0):.2f}%")
        
        print(f"\\nHit Rate@5:")
        print(f"  Base: {base_results['hit_rate@5']:.4f}")
        print(f"  Fine-tuned: {ft_results['hit_rate@5']:.4f}")
        print(f"  Improvement: {improvements.get('hit_rate@5_improvement_%', 0):.2f}%")
        
        print(f"\\nAUC (ROC-AUC for retrieval):")
        print(f"  Base: {base_results['auc']:.4f}")
        print(f"  Fine-tuned: {ft_results['auc']:.4f}")
        print(f"  Improvement: {improvements.get('auc_improvement_%', 0):.2f}%")
        
        # Overall summary
        summary = results['comparison_summary']
        print(f"\\n📊 OVERALL PERFORMANCE:")
        print(f"Improved metrics: {summary['improved_metrics']}")
        print(f"Degraded metrics: {summary['degraded_metrics']}")
        print(f"Overall improvement: {summary['overall_improvement']:.2f}%")
        print("="*60)
        
        # Save detailed results
        results_file = self.output_dir / "quantitative_evaluation_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Detailed results saved to {results_file}")
    
    def _visualize_quantitative_metrics(self, results: Dict[str, Any]):
        """Create visualizations for quantitative metrics."""
        # Check if plots already exist
        comparison_file = self.output_dir / "quantitative_metrics_comparison.png"
        improvement_file = self.output_dir / "model_improvement_summary.png"
        
        if comparison_file.exists() and improvement_file.exists():
            logger.info(f"Quantitative metrics plots already exist, skipping...")
            return
            
        logger.info("Generating quantitative metrics visualizations...")
        base_results = results['base_model_results']
        ft_results = results['finetuned_model_results']
        improvements = results['improvements']
        
        # Key metrics to visualize
        metrics_info = {
            'spearman_correlation': {'title': 'Spearman Correlation', 'higher_better': True},
            'pearson_correlation': {'title': 'Pearson Correlation', 'higher_better': True},
            'cosine_similarity_gap': {'title': 'Cosine Similarity Gap', 'higher_better': True},
            'mrr': {'title': 'Mean Reciprocal Rank (MRR)', 'higher_better': True},
            'hit_rate@5': {'title': 'Hit Rate@5', 'higher_better': True},
            'auc': {'title': 'AUC (ROC-AUC)', 'higher_better': True}
        }
        
        # Create comparison chart
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=[info['title'] for info in metrics_info.values()],
            specs=[[{"type": "bar"} for _ in range(3)] for _ in range(2)]
        )
        
        row_col_positions = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]
        
        for i, (metric, info) in enumerate(metrics_info.items()):
            if i < len(row_col_positions):
                row, col = row_col_positions[i]
                
                base_val = base_results.get(metric, 0)
                ft_val = ft_results.get(metric, 0)
                
                # Add bars
                fig.add_trace(
                    go.Bar(
                        x=['Base Model', 'Fine-tuned Model'],
                        y=[base_val, ft_val],
                        name=info['title'],
                        showlegend=False,
                        marker_color=['lightblue', 'darkblue'],
                        text=[f'{base_val:.3f}', f'{ft_val:.3f}'],
                        textposition='auto'
                    ),
                    row=row, col=col
                )
                
                # Add improvement annotation
                improvement = improvements.get(f'{metric}_improvement_%', 0)
                color = 'green' if improvement > 0 else 'red'
                arrow = '↗' if improvement > 0 else '↘'
                
                fig.add_annotation(
                    x=1, y=max(base_val, ft_val) * 1.1,
                    text=f'{arrow} {improvement:+.1f}%',
                    showarrow=False,
                    font=dict(color=color, size=12),
                    row=row, col=col
                )
        
        fig.update_layout(
            title_text="Quantitative Model Comparison: Base vs Fine-tuned",
            title_font_size=16,
            height=800,
            showlegend=False
        )
        
        fig.write_image(self.output_dir / "quantitative_metrics_comparison.png", width=1200, height=800)
        
        # Create improvement summary chart
        improvement_metrics = {}
        for metric in metrics_info.keys():
            improvement_key = f'{metric}_improvement_%'
            if improvement_key in improvements:
                improvement_metrics[metrics_info[metric]['title']] = improvements[improvement_key]
        
        if improvement_metrics:
            fig_improvement = go.Figure()
            
            metric_names = list(improvement_metrics.keys())
            improvement_values = list(improvement_metrics.values())
            
            colors = ['green' if val > 0 else 'red' for val in improvement_values]
            
            fig_improvement.add_trace(
                go.Bar(
                    x=metric_names,
                    y=improvement_values,
                    marker_color=colors,
                    text=[f'{val:+.1f}%' for val in improvement_values],
                    textposition='auto'
                )
            )
            
            fig_improvement.update_layout(
                title='Model Improvement Summary (% Change)',
                xaxis_title='Metrics',
                yaxis_title='Improvement (%)',
                title_font_size=16,
                height=500,
                xaxis_tickangle=-45
            )
            
            fig_improvement.add_hline(y=0, line_dash="dash", line_color="black")
            
            fig_improvement.write_image(self.output_dir / "model_improvement_summary.png", width=1200, height=500)
    
    def _categorize_jobs(self, positions):
        """Categorize job positions using improved MECE categorization"""
        categories = []
        for position in positions:
            categories.append(self._extract_job_category(str(position)))
        return categories
    
    def _extract_job_category(self, text):
        """Extract job category using improved MECE categorization - same as training"""
        text_lower = str(text).lower()
        
        # Improved MECE categories with better coverage
        # Order matters - more specific patterns first
        categories = {
            # Specific programming languages/frameworks (check first for specificity)
            'Java Ecosystem': ['java engineer', 'java developer', 'scala developer', 'scala engineer', 'spring', 'hibernate'],
            'C++ Ecosystem': ['c++', 'c/c++', 'cpp', 'c++ engineer', 'c++ developer'],
            'Golang': ['golang', 'go developer', 'go engineer'],
            '.NET/C#': ['.net', 'c#', 'asp.net', 'dotnet'],
            
            # Web specialized roles
            'Web Specialized': ['web analyst', 'web ui', 'mern stack', 'mean stack', 'lamp stack', 'pixijs'],
            
            # Core development categories
            'Frontend': ['frontend', 'front-end', 'front end', 'react', 'vue', 'angular', 'javascript', 'typescript'],
            'Backend': ['backend', 'back-end', 'back end', 'python developer', 'node', 'api developer', 'server'],
            'Full Stack': ['full stack', 'fullstack', 'full-stack'],
            'Mobile': ['android', 'ios', 'mobile', 'flutter', 'react native', 'swift', 'kotlin'],
            
            # Infrastructure & Operations
            'DevOps': ['devops', 'infrastructure', 'kubernetes', 'docker', 'aws', 'cloud', 'system reliability'],
            'Database': ['database', 'db engineer', 'sql', 'bi developer', 'dba', 'database administrator'],
            'Architecture': ['architect', 'solutions architect', 'system architect', 'software architect', 'enterprise architect'],
            
            # Quality & Testing
            'QA': ['qa', 'quality assurance', 'test', 'automation qa', 'manual qa', 'aqa'],
            
            # Data & Analytics
            'Data Science': ['data scientist', 'data analyst', 'data engineer', 'machine learning', 'ml engineer', 'analytics', 'big data'],
            
            # Design & UX
            'Design': ['ui/ux', 'designer', 'design', 'graphic designer', 'ux designer', 'ui designer'],
            
            # Management & Leadership
            'Management': ['project manager', 'product manager', 'team lead', 'head of', 'director', 'cto', 'ceo', 'delivery manager', 'product owner'],
            
            # Business & Analysis
            'Business': ['business analyst', 'business development', 'account manager', 'sales', 'analyst relations', 'finance specialist', 'finance analyst'],
            
            # Marketing & Growth
            'Marketing': ['marketing', 'seo specialist', 'ppc manager', 'seo', 'digital marketing', 'content marketing', 'lead generator'],
            
            # HR & Recruiting
            'HR/Recruiting': ['hr', 'recruiter', 'recruiting', 'human resources', 'hr generalist', 'hr brand'],
            
            # Security
            'Security': ['security', 'cybersecurity', 'penetration test', 'information security'],
            
            # Gaming
            'Game Development': ['game developer', 'unity', 'unreal', 'game designer'],
            
            # Content & Writing
            'Content': ['content writer', 'technical writer', 'content', 'copywriter'],
            
            # Other Technical Support
            'Other Tech': ['system administrator', 'network', 'support', 'it researcher']
        }
        
        # Find first matching category (order ensures MECE property)
        for category, keywords in categories.items():
            if any(keyword in text_lower for keyword in keywords):
                return category
        
        return 'Other'
    
    def run_complete_analysis(self):
        """Run complete analysis pipeline"""
        logger.info("Starting complete analysis pipeline...")
        
        try:
            # Step 1: Load data and models
            self.load_data()
            self.load_models()
            
            # Step 2: Create EDA visualizations
            self.create_eda_visualizations()
            
            # Step 3: Generate embeddings and create comparison visualizations
            self.create_embedding_comparison()
            
            # Step 3.5: Run comprehensive quantitative evaluation
            if EVALUATION_AVAILABLE:
                self.evaluate_models_quantitatively()
            
            # Step 4: Save embeddings for future use
            self.save_embeddings_for_future_use()
            
            # Step 5: Tokenizer analysis
            self.create_tokenizer_analysis()
            
            # Step 6: Generate comprehensive report
            self.generate_comprehensive_report()
            
            logger.info("Complete analysis pipeline finished successfully!")
            logger.info(f"All visualizations saved to: {self.output_dir}")
            
        except Exception as e:
            logger.error(f"Analysis pipeline failed: {e}")
            raise


def main():
    """Main function to run analysis"""
    
    # Check if fine-tuned model exists
    finetuned_path = "models/career-embedding-simcse-v4"
    if not Path(finetuned_path).exists():
        logger.warning(f"Fine-tuned model not found at {finetuned_path}")
        logger.info("Will only create EDA visualizations and skip embedding comparison")
    
    analyzer = CareerEmbeddingAnalyzer(
        data_path="src/data/raw/djinni.parquet",
        base_model_path="sentence-transformers/all-MiniLM-L6-v2",
        finetuned_model_path=finetuned_path,
        output_dir="figure/analysis"
    )
    
    analyzer.run_complete_analysis()


if __name__ == "__main__":
    main()
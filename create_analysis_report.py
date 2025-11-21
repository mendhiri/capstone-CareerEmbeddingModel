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


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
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
        finetuned_model_path: str = "models/career-embedding",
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
        
        fig.write_html(self.output_dir / "job_distribution.html")
        fig.write_image(self.output_dir / "job_distribution.png", width=1000, height=600)
        
        return category_counts
    
    def _plot_company_distribution(self):
        """Plot top companies distribution"""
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
        
        fig.write_html(self.output_dir / "company_distribution.html")
        fig.write_image(self.output_dir / "company_distribution.png", width=1000, height=800)
    
    def _plot_description_analysis(self):
        """Analyze job description characteristics"""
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
        
        fig.write_html(self.output_dir / "description_analysis.html")
        fig.write_image(self.output_dir / "description_analysis.png", width=1200, height=800)
    
    def _plot_technology_stack(self):
        """Analyze technology stack mentions"""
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
        
        fig.write_html(self.output_dir / "technology_stack.html")
        fig.write_image(self.output_dir / "technology_stack.png", width=800, height=600)
        
        return tech_counts
    
    def _plot_geographic_distribution(self):
        """Analyze geographic distribution if location data is available"""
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
            
            fig.write_html(self.output_dir / "geographic_distribution.html")
            fig.write_image(self.output_dir / "geographic_distribution.png", width=800, height=500)
    
    def _plot_career_levels(self):
        """Analyze career levels distribution"""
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
            
            fig.write_html(self.output_dir / "career_levels.html")
            fig.write_image(self.output_dir / "career_levels.png", width=800, height=500)
    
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
        
        # Color map for categories
        unique_categories = list(set(categories))
        colors = px.colors.qualitative.Set3[:len(unique_categories)]
        color_map = dict(zip(unique_categories, colors))
        
        # Base model plot
        for i, category in enumerate(unique_categories):
            mask = [c == category for c in categories]
            if any(mask):
                fig.add_trace(
                    go.Scatter(
                        x=base_tsne[mask, 0],
                        y=base_tsne[mask, 1],
                        mode='markers',
                        name=f'{category} (Base)',
                        marker=dict(color=color_map[category], size=6),
                        legendgroup=category
                    ),
                    row=1, col=1
                )
        
        # Fine-tuned model plot
        for i, category in enumerate(unique_categories):
            mask = [c == category for c in categories]
            if any(mask):
                fig.add_trace(
                    go.Scatter(
                        x=finetuned_tsne[mask, 0],
                        y=finetuned_tsne[mask, 1],
                        mode='markers',
                        name=f'{category} (Fine-tuned)',
                        marker=dict(color=color_map[category], size=6),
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
        
        fig.write_html(self.output_dir / "tsne_comparison.html")
        fig.write_image(self.output_dir / "tsne_comparison.png", width=1200, height=600)
    
    def _plot_pca_comparison(self, categories):
        """Create PCA comparison plots"""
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
        
        # Color map for categories
        unique_categories = list(set(categories))
        colors = px.colors.qualitative.Set3[:len(unique_categories)]
        color_map = dict(zip(unique_categories, colors))
        
        # Base model plot
        for category in unique_categories:
            mask = [c == category for c in categories]
            if any(mask):
                fig.add_trace(
                    go.Scatter(
                        x=base_pca[mask, 0],
                        y=base_pca[mask, 1],
                        mode='markers',
                        name=f'{category}',
                        marker=dict(color=color_map[category], size=6),
                        legendgroup=category
                    ),
                    row=1, col=1
                )
        
        # Fine-tuned model plot
        for category in unique_categories:
            mask = [c == category for c in categories]
            if any(mask):
                fig.add_trace(
                    go.Scatter(
                        x=finetuned_pca[mask, 0],
                        y=finetuned_pca[mask, 1],
                        mode='markers',
                        name=f'{category}',
                        marker=dict(color=color_map[category], size=6),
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
        
        fig.write_html(self.output_dir / "pca_comparison.html")
        fig.write_image(self.output_dir / "pca_comparison.png", width=1200, height=600)
    
    def _plot_umap_comparison(self, categories):
        """Create UMAP comparison plots"""
        if not UMAP_AVAILABLE:
            logger.warning("UMAP not available. Skipping UMAP visualization.")
            return
            
        try:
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
            
            # Color map for categories
            unique_categories = list(set(categories))
            colors = px.colors.qualitative.Set3[:len(unique_categories)]
            color_map = dict(zip(unique_categories, colors))
            
            # Base model plot
            for category in unique_categories:
                mask = [c == category for c in categories]
                if any(mask):
                    fig.add_trace(
                        go.Scatter(
                            x=base_umap[mask, 0],
                            y=base_umap[mask, 1],
                            mode='markers',
                            name=f'{category}',
                            marker=dict(color=color_map[category], size=6),
                            legendgroup=category
                        ),
                        row=1, col=1
                    )
            
            # Fine-tuned model plot
            for category in unique_categories:
                mask = [c == category for c in categories]
                if any(mask):
                    fig.add_trace(
                        go.Scatter(
                            x=finetuned_umap[mask, 0],
                            y=finetuned_umap[mask, 1],
                            mode='markers',
                            name=f'{category}',
                            marker=dict(color=color_map[category], size=6),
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
            
            fig.write_html(self.output_dir / "umap_comparison.html")
            fig.write_image(self.output_dir / "umap_comparison.png", width=1200, height=600)
            
        except Exception as e:
            logger.error(f"Error creating UMAP visualization: {e}")
    
    def _plot_similarity_analysis(self):
        """Analyze and plot embedding similarity improvements"""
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
        
        fig.write_html(self.output_dir / "similarity_analysis.html")
        fig.write_image(self.output_dir / "similarity_analysis.png", width=1000, height=600)
        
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
            
            fig.write_html(self.output_dir / "tokenizer_expansion.html")
            fig.write_image(self.output_dir / "tokenizer_expansion.png", width=800, height=600)
    
    def generate_comprehensive_report(self):
        """Generate comprehensive HTML report"""
        logger.info("Generating comprehensive report...")
        
        html_content = self._create_html_report()
        
        with open(self.output_dir / "comprehensive_report.html", 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"Comprehensive report saved to {self.output_dir / 'comprehensive_report.html'}")
    
    def _create_html_report(self):
        """Create comprehensive HTML report"""
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Career Embedding Model Analysis Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1, h2 {{ color: #333; }}
                .section {{ margin-bottom: 40px; }}
                .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
                .card {{ border: 1px solid #ddd; padding: 20px; border-radius: 8px; }}
                .stats {{ background-color: #f8f9fa; padding: 15px; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <h1>Career Embedding Model Analysis Report</h1>
            <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            
            <div class="section">
                <h2>Executive Summary</h2>
                <div class="stats">
                    <p><strong>Dataset:</strong> {len(self.df)} job postings from Djinni</p>
                    <p><strong>Base Model:</strong> {self.base_model_path}</p>
                    <p><strong>Fine-tuned Model:</strong> {self.finetuned_model_path}</p>
                    <p><strong>Analysis Date:</strong> {datetime.now().strftime('%Y-%m-%d')}</p>
                </div>
            </div>
            
            <div class="section">
                <h2>Exploratory Data Analysis</h2>
                <div class="grid">
                    <div class="card">
                        <h3>Job Distribution</h3>
                        <iframe src="job_distribution.html" width="100%" height="400" frameborder="0"></iframe>
                    </div>
                    <div class="card">
                        <h3>Technology Stack</h3>
                        <iframe src="technology_stack.html" width="100%" height="400" frameborder="0"></iframe>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>Model Comparison</h2>
                <div class="card">
                    <h3>t-SNE Visualization</h3>
                    <iframe src="tsne_comparison.html" width="100%" height="600" frameborder="0"></iframe>
                </div>
                <div class="card">
                    <h3>Similarity Analysis</h3>
                    <iframe src="similarity_analysis.html" width="100%" height="600" frameborder="0"></iframe>
                </div>
            </div>
            
            <div class="section">
                <h2>Additional Analysis</h2>
                <div class="grid">
                    <div class="card">
                        <h3>Company Distribution</h3>
                        <iframe src="company_distribution.html" width="100%" height="400" frameborder="0"></iframe>
                    </div>
                    <div class="card">
                        <h3>Description Analysis</h3>
                        <iframe src="description_analysis.html" width="100%" height="400" frameborder="0"></iframe>
                    </div>
                </div>
            </div>
        </body>
        </html>
        """
    
    def _categorize_jobs(self, positions):
        """Categorize job positions"""
        categories = []
        for position in positions:
            pos_lower = str(position).lower()
            
            if any(word in pos_lower for word in ["data", "analyst", "science", "scientist"]):
                categories.append("Data Science")
            elif any(word in pos_lower for word in ["backend", "server", "api"]):
                categories.append("Backend")
            elif any(word in pos_lower for word in ["frontend", "react", "vue", "angular", "ui", "ux"]):
                categories.append("Frontend")
            elif any(word in pos_lower for word in ["full", "fullstack", "full-stack"]):
                categories.append("Full Stack")
            elif any(word in pos_lower for word in ["devops", "infrastructure", "cloud", "deploy"]):
                categories.append("DevOps")
            elif any(word in pos_lower for word in ["mobile", "android", "ios", "flutter", "react native"]):
                categories.append("Mobile")
            elif any(word in pos_lower for word in ["ml", "machine learning", "ai", "artificial intelligence"]):
                categories.append("ML/AI")
            elif any(word in pos_lower for word in ["qa", "test", "quality"]):
                categories.append("QA")
            else:
                categories.append("Other")
        
        return categories
    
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
    finetuned_path = "models/career-embedding"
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
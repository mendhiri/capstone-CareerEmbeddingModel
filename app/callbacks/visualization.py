"""
Visualization callbacks for Career Embedding Explorer
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output
from sklearn.manifold import TSNE

def register_visualization_callbacks(app, model, jobs_data, job_embeddings):
    """Register visualization-related callbacks"""
    
    @app.callback(
        Output('embedding-plot', 'figure'),
        [Input('search-button', 'n_clicks'),
         Input('search-query', 'value')]
    )
    def update_embedding_plot(n_clicks, query):
        """Update t-SNE visualization of job embeddings"""
        
        if job_embeddings is None or len(job_embeddings) < 3:
            return create_empty_plot()
        
        try:
            # Reduce dimensions using t-SNE
            n_jobs = len(job_embeddings)
            perplexity = min(30, max(5, n_jobs // 4))
            
            tsne = TSNE(
                n_components=2, 
                random_state=42, 
                perplexity=perplexity,
                max_iter=500,
                learning_rate=200
            )
            embeddings_2d = tsne.fit_transform(job_embeddings)
            
            # Create DataFrame for plotting
            plot_data = []
            for i, job in enumerate(jobs_data):
                plot_data.append({
                    'x': embeddings_2d[i, 0],
                    'y': embeddings_2d[i, 1],
                    'title': job.get('title', 'Unknown'),
                    'company': job.get('company', 'Unknown'),
                    'category': categorize_job(job.get('title', '')),
                    'description': job.get('description', '')[:100] + '...'
                })
            
            df = pd.DataFrame(plot_data)
            
            # Create scatter plot with categories
            fig = px.scatter(
                df, 
                x='x', 
                y='y',
                color='category',
                hover_name='title',
                hover_data={
                    'company': True, 
                    'description': True,
                    'x': False, 
                    'y': False,
                    'category': False
                },
                title="Career Embedding Space (t-SNE Visualization)",
                labels={'x': 't-SNE Dimension 1', 'y': 't-SNE Dimension 2'},
                color_discrete_map={
                    'Development': '#3498db',
                    'Data Science': '#e74c3c', 
                    'DevOps': '#2ecc71',
                    'Management': '#9b59b6',
                    'Design': '#f39c12',
                    'QA': '#1abc9c',
                    'Other': '#95a5a6'
                }
            )
            
            fig.update_traces(
                marker=dict(
                    size=10,
                    line=dict(width=2, color='white'),
                    opacity=0.8
                ),
                hovertemplate='<b>%{hovertext}</b><br>' +
                             'Company: %{customdata[0]}<br>' +
                             'Description: %{customdata[1]}<extra></extra>'
            )
            
            fig.update_layout(
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(size=12),
                title_font_size=16,
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                ),
                height=600,
                margin=dict(l=50, r=50, t=80, b=50)
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating plot: {e}")
            return create_error_plot(str(e))

def categorize_job(job_title):
    """Categorize job based on title keywords"""
    
    title_upper = job_title.upper()
    
    # Development keywords
    if any(keyword in title_upper for keyword in ['DEVELOPER', 'ENGINEER', 'PROGRAMMER', 'FRONTEND', 'BACKEND', 'FULL STACK', 'SOFTWARE']):
        return 'Development'
    
    # Data Science keywords
    elif any(keyword in title_upper for keyword in ['DATA SCIENTIST', 'ML ENGINEER', 'AI', 'ANALYTICS', 'BUSINESS INTELLIGENCE', 'DATA ANALYST']):
        return 'Data Science'
    
    # DevOps keywords
    elif any(keyword in title_upper for keyword in ['DEVOPS', 'CLOUD', 'INFRASTRUCTURE', 'SRE', 'PLATFORM', 'SYSTEM ADMIN']):
        return 'DevOps'
    
    # Management keywords
    elif any(keyword in title_upper for keyword in ['MANAGER', 'LEAD', 'DIRECTOR', 'CTO', 'TEAM LEAD', 'PRODUCT MANAGER', 'PROJECT MANAGER']):
        return 'Management'
    
    # Design keywords
    elif any(keyword in title_upper for keyword in ['DESIGNER', 'UX', 'UI', 'PRODUCT DESIGNER', 'VISUAL', 'GRAPHIC']):
        return 'Design'
    
    # QA keywords
    elif any(keyword in title_upper for keyword in ['QA', 'TEST', 'QUALITY', 'SDET', 'AUTOMATION']):
        return 'QA'
    
    else:
        return 'Other'

def create_empty_plot():
    """Create empty plot when no data available"""
    
    return {
        'data': [],
        'layout': {
            'title': 'Career Embedding Visualization',
            'xaxis': {'title': 't-SNE Dimension 1'},
            'yaxis': {'title': 't-SNE Dimension 2'},
            'plot_bgcolor': 'white',
            'paper_bgcolor': 'white',
            'annotations': [{
                'x': 0.5,
                'y': 0.5,
                'xref': 'paper',
                'yref': 'paper',
                'text': 'No data available for visualization',
                'showarrow': False,
                'font': {'size': 16, 'color': '#7f8c8d'}
            }]
        }
    }

def create_error_plot(error_msg):
    """Create error plot when visualization fails"""
    
    return {
        'data': [],
        'layout': {
            'title': 'Visualization Error',
            'xaxis': {'title': 'Dimension 1'},
            'yaxis': {'title': 'Dimension 2'},
            'plot_bgcolor': 'white',
            'paper_bgcolor': 'white',
            'annotations': [{
                'x': 0.5,
                'y': 0.5,
                'xref': 'paper',
                'yref': 'paper',
                'text': f'Error: {error_msg}',
                'showarrow': False,
                'font': {'size': 14, 'color': '#e74c3c'}
            }]
        }
    }
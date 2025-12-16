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
         Input('search-query', 'value'),
         Input('search-results-container', 'children')]
    )
    def update_embedding_plot(n_clicks, query, search_results):
        """Update t-SNE visualization of job embeddings with query highlighting"""
        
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
                    'position': job.get('position', 'Unknown Position'),
                    'company': job.get('company', 'Unknown Company'),
                    'category': job.get('category', 'Unknown'),
                    'description': job.get('description', '')[:100] + '...',
                    'is_query': False  # Will be updated if query matches
                })
            
            df = pd.DataFrame(plot_data)
            
            # Highlight query matches if query is provided
            query_indices = []
            if query and len(query.strip()) > 0:
                query_lower = query.lower()
                for i, job in enumerate(jobs_data):
                    position_text = job.get('position', '').lower()
                    description_text = job.get('description', '').lower()
                    if query_lower in position_text or query_lower in description_text:
                        df.loc[i, 'is_query'] = True
                        query_indices.append(i)
            
            # Create category color mapping
            unique_categories = df['category'].unique()
            colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12', '#1abc9c', '#95a5a6', '#34495e', '#e67e22', '#8e44ad']
            color_map = {cat: colors[i % len(colors)] for i, cat in enumerate(sorted(unique_categories))}
            
            # Create scatter plot with categories
            fig = px.scatter(
                df, 
                x='x', 
                y='y',
                color='category',
                hover_name='position',
                hover_data={
                    'company': True, 
                    'description': True,
                    'x': False, 
                    'y': False,
                    'category': True,
                    'is_query': False
                },
                title=f"Career Embedding Space (t-SNE) - {len(df)} jobs",
                labels={'x': 't-SNE Dimension 1', 'y': 't-SNE Dimension 2'},
                color_discrete_map=color_map
            )
            
            # Update trace styling
            fig.update_traces(
                marker=dict(
                    size=8,
                    line=dict(width=1, color='white'),
                    opacity=0.7
                ),
                hovertemplate='<b>%{hovertext}</b><br>' +
                             'Company: %{customdata[0]}<br>' +
                             'Category: %{customdata[2]}<br>' +
                             'Description: %{customdata[1]}<extra></extra>'
            )
            
            # Highlight query matches with larger markers
            if query_indices:
                query_df = df[df['is_query'] == True]
                fig.add_trace(go.Scatter(
                    x=query_df['x'],
                    y=query_df['y'],
                    mode='markers',
                    marker=dict(
                        size=15,
                        color='red',
                        symbol='diamond',
                        line=dict(width=3, color='yellow')
                    ),
                    name=f'Query: "{query}"',
                    hovertemplate='<b>QUERY MATCH: %{text}</b><br>' +
                                 'Position: %{text}<extra></extra>',
                    text=query_df['position']
                ))
            
            # Update layout
            title_text = "Career Embedding Space (t-SNE Visualization)"
            if query and len(query.strip()) > 0:
                title_text += f" - Highlighting: '{query}'"
            
            fig.update_layout(
                title=title_text,
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(size=11),
                title_font_size=16,
                showlegend=True,
                legend=dict(
                    orientation="v",
                    yanchor="top",
                    y=1,
                    xanchor="left",
                    x=1.02,
                    bgcolor="rgba(255,255,255,0.8)"
                ),
                height=600,
                margin=dict(l=50, r=150, t=80, b=50),
                xaxis=dict(
                    title="t-SNE Dimension 1",
                    showgrid=True,
                    gridcolor='lightgray'
                ),
                yaxis=dict(
                    title="t-SNE Dimension 2",
                    showgrid=True,
                    gridcolor='lightgray'
                )
            )
            
            return fig
            
        except Exception as e:
            print(f"Error creating plot: {e}")
            return create_error_plot(str(e))

def create_empty_plot():
    """Create empty plot when no data available"""
    
    return {
        'data': [],
        'layout': {
            'title': 'Career Embedding Visualization - Loading...',
            'xaxis': {'title': 't-SNE Dimension 1', 'showgrid': True, 'gridcolor': 'lightgray'},
            'yaxis': {'title': 't-SNE Dimension 2', 'showgrid': True, 'gridcolor': 'lightgray'},
            'plot_bgcolor': 'white',
            'paper_bgcolor': 'white',
            'height': 600,
            'annotations': [{
                'x': 0.5,
                'y': 0.5,
                'xref': 'paper',
                'yref': 'paper',
                'text': '⏳ Loading job embeddings...<br>Please wait while we process the data.',
                'showarrow': False,
                'font': {'size': 16, 'color': '#3498db'}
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
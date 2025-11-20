"""
Career Embedding Explorer - Dash Application
Interactive dashboard for semantic job search using fine-tuned career embedding model
"""

import dash
from dash import dcc, html, Input, Output, State, callback, dash_table
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer
import os
import sys
from datetime import datetime
import logging

# Add src to path for imports
sys.path.append('src')

# Import utility functions
from app.utils.data_utils import (
    load_real_career_data, 
    process_real_jobs_for_search, 
    get_job_statistics,
    format_similarity_score,
    get_sample_queries
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize the Dash app
app = dash.Dash(__name__, title="🎯 Career Embedding Explorer")

# Global variables
model = None
job_embeddings = None
jobs_data = []
job_stats = {}

def load_embedding_model():
    """Load the fine-tuned career embedding model"""
    global model
    
    model_path = "models/career-embedding"
    base_model = "sentence-transformers/all-MiniLM-L6-v2"
    
    if os.path.exists(model_path):
        try:
            model = SentenceTransformer(model_path)
            logger.info(f"✅ Loaded fine-tuned model from {model_path}")
            return "Fine-tuned Career Model"
        except Exception as e:
            logger.error(f"❌ Error loading fine-tuned model: {e}")
            logger.info("🔄 Falling back to base model...")
    
    try:
        model = SentenceTransformer(base_model)
        logger.info(f"📋 Using base model: {base_model}")
        return "Base SentenceTransformer Model"
    except Exception as e:
        logger.error(f"❌ Error loading model: {e}")
        return "No Model Available"

def prepare_job_data():
    """Load and prepare real career data"""
    global jobs_data, job_embeddings, job_stats
    
    # Load real career data
    df = load_real_career_data()
    
    if df.empty:
        logger.warning("❌ No career data loaded")
        return
    
    # Process jobs for search (sample for demo performance)
    jobs_data = process_real_jobs_for_search(df, sample_size=10_000)
    
    if not jobs_data:
        logger.warning("❌ No jobs processed")
        return
    
    # Get statistics
    job_stats = get_job_statistics(jobs_data)
    
    # Pre-compute embeddings
    if model is None:
        load_embedding_model()
    
    job_texts = [f"{job['title']} - {job['description']}" for job in jobs_data]
    job_embeddings = model.encode(job_texts, show_progress_bar=True)
    
    logger.info(f"📊 Prepared {len(jobs_data)} jobs with embeddings")

def find_similar_jobs(query, top_k=5):
    """Find most similar jobs to a query using semantic search"""
    if model is None or job_embeddings is None or not jobs_data:
        logger.warning("⚠️ Model or data not ready")
        return []
    
    # Encode query
    query_embedding = model.encode([query])
    
    # Compute similarities
    similarities = cosine_similarity(query_embedding, job_embeddings)[0]
    
    # Get top results
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        job = jobs_data[idx]
        similarity = float(similarities[idx])
        
        results.append({
            'rank': len(results) + 1,
            'similarity': similarity,
            'similarity_formatted': format_similarity_score(similarity),
            'title': job['title'],
            'company': job['company'],
            'description': job['description'],
            'id': job['id']
        })
    
    return results

# Initialize data
logger.info("🚀 Initializing Career Embedding Explorer...")
model_status = load_embedding_model()
prepare_job_data()

# App Layout
app.layout = html.Div([
    # Header Section
    html.Div([
        html.Div([
            html.H1(
                "🎯 Career Embedding Explorer",
                style={
                    'textAlign': 'center',
                    'color': '#2c3e50',
                    'marginBottom': '10px',
                    'fontSize': '2.8rem',
                    'fontWeight': 'bold'
                }
            ),
            html.P(
                "Semantic Job Search powered by Fine-tuned Career Embedding Model",
                style={
                    'textAlign': 'center',
                    'color': '#7f8c8d',
                    'fontSize': '1.3rem',
                    'marginBottom': '30px'
                }
            )
        ], style={'marginBottom': '30px'}),
        
        # Statistics Cards
        html.Div([
            html.Div([
                html.Div("📊", style={'fontSize': '2.5rem', 'marginBottom': '10px'}),
                html.H4("Model Status", style={'margin': '0 0 5px 0', 'color': '#2c3e50'}),
                html.P(model_status, style={'margin': '0', 'color': '#27ae60', 'fontWeight': 'bold', 'fontSize': '0.9rem'})
            ], className='stat-card'),
            
            html.Div([
                html.Div("💼", style={'fontSize': '2.5rem', 'marginBottom': '10px'}),
                html.H4("Jobs Available", style={'margin': '0 0 5px 0', 'color': '#2c3e50'}),
                html.P(f"{len(jobs_data):,} Jobs\\nFrom {job_stats.get('total_jobs', 0)} Total", 
                      style={'margin': '0', 'color': '#3498db', 'fontWeight': 'bold', 'fontSize': '0.9rem'})
            ], className='stat-card'),
            
            html.Div([
                html.Div("🔍", style={'fontSize': '2.5rem', 'marginBottom': '10px'}),
                html.H4("Search Engine", style={'margin': '0 0 5px 0', 'color': '#2c3e50'}),
                html.P("Semantic\\nSimilarity", style={'margin': '0', 'color': '#e74c3c', 'fontWeight': 'bold', 'fontSize': '0.9rem'})
            ], className='stat-card'),
            
            html.Div([
                html.Div("📈", style={'fontSize': '2.5rem', 'marginBottom': '10px'}),
                html.H4("Top Category", style={'margin': '0 0 5px 0', 'color': '#2c3e50'}),
                html.P(f"{list(job_stats.get('categories', {'Other': 0}).keys())[0] if job_stats.get('categories') else 'N/A'}\\nDominant", 
                      style={'margin': '0', 'color': '#9b59b6', 'fontWeight': 'bold', 'fontSize': '0.9rem'})
            ], className='stat-card')
        ], style={'display': 'flex', 'justifyContent': 'center', 'gap': '20px', 'flexWrap': 'wrap'})
    ], style={'backgroundColor': '#ffffff', 'padding': '30px', 'borderBottom': '2px solid #ecf0f1'}),
    
    # Main Content Container
    html.Div([
        # Search Section
        html.Div([
            html.H2(
                "🔍 Semantic Job Search",
                style={'color': '#2c3e50', 'marginBottom': '25px', 'fontSize': '2rem'}
            ),
            
            # Search Input Area
            html.Div([
                dcc.Textarea(
                    id='search-query',
                    placeholder='Enter your career query (e.g., "data scientist with machine learning experience", "react frontend developer", "devops engineer aws kubernetes")...',
                    style={
                        'width': '100%',
                        'height': '120px',
                        'padding': '15px',
                        'fontSize': '16px',
                        'border': '2px solid #bdc3c7',
                        'borderRadius': '12px',
                        'outline': 'none',
                        'resize': 'vertical',
                        'fontFamily': 'system-ui, sans-serif',
                        'lineHeight': '1.5'
                    }
                ),
                
                # Search Controls
                html.Div([
                    html.Div([
                        html.Label("Results:", style={'fontWeight': 'bold', 'marginRight': '10px', 'color': '#2c3e50'}),
                        dcc.Dropdown(
                            id='top-k-selector',
                            options=[
                                {'label': '🥇 Top 3 Results', 'value': 3},
                                {'label': '🏆 Top 5 Results', 'value': 5},
                                {'label': '📊 Top 8 Results', 'value': 8},
                                {'label': '📋 Top 10 Results', 'value': 10}
                            ],
                            value=5,
                            style={'width': '200px', 'marginRight': '20px'}
                        ),
                        
                        html.Button(
                            '🚀 Search Jobs',
                            id='search-button',
                            n_clicks=0,
                            style={
                                'backgroundColor': '#3498db',
                                'color': 'white',
                                'border': 'none',
                                'padding': '14px 28px',
                                'borderRadius': '10px',
                                'cursor': 'pointer',
                                'fontSize': '16px',
                                'fontWeight': 'bold',
                                'boxShadow': '0 4px 15px rgba(52,152,219,0.3)',
                                'transition': 'all 0.3s ease'
                            }
                        )
                    ], style={'display': 'flex', 'alignItems': 'center', 'flexWrap': 'wrap', 'gap': '10px'})
                ], style={'marginTop': '20px'}),
                
                # Quick Search Examples
                html.Div([
                    html.H4("💡 Quick Search Examples:", 
                           style={'color': '#7f8c8d', 'margin': '25px 0 15px 0', 'fontSize': '1.1rem'}),
                    html.Div([
                        html.Button("🐍 Python + ML", id='ex-python', className='example-btn', n_clicks=0),
                        html.Button("⚛️ React Frontend", id='ex-react', className='example-btn', n_clicks=0),
                        html.Button("☁️ DevOps AWS", id='ex-devops', className='example-btn', n_clicks=0),
                        html.Button("📊 Data Science", id='ex-data', className='example-btn', n_clicks=0),
                        html.Button("🗄️ Database Admin", id='ex-database', className='example-btn', n_clicks=0),
                        html.Button("🤖 AI Engineer", id='ex-ai', className='example-btn', n_clicks=0),
                        html.Button("📱 Mobile Dev", id='ex-mobile', className='example-btn', n_clicks=0),
                        html.Button("🔧 Full Stack", id='ex-fullstack', className='example-btn', n_clicks=0)
                    ], style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '10px'})
                ])
            ])
        ], className='main-card'),
        
        # Search Results Section
        html.Div([
            html.Div(id='search-results')
        ], style={'marginBottom': '30px'}),
        
        # Visualization Section
        html.Div([
            html.H2(
                "📈 Career Embedding Visualization",
                style={'color': '#2c3e50', 'marginBottom': '25px', 'fontSize': '2rem'}
            ),
            html.P(
                "Interactive t-SNE visualization showing job similarities in 2D embedding space",
                style={'color': '#7f8c8d', 'marginBottom': '20px', 'fontSize': '1rem'}
            ),
            dcc.Graph(
                id='embedding-plot',
                style={'height': '650px'},
                config={'displayModeBar': True, 'displaylogo': False}
            )
        ], className='main-card')
    ], style={'maxWidth': '1400px', 'margin': '0 auto', 'padding': '30px 20px'})
], style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

# Custom CSS
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            * {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }
            
            .main-card {
                background: white;
                padding: 30px;
                border-radius: 16px;
                box-shadow: 0 8px 25px rgba(0,0,0,0.1);
                margin-bottom: 30px;
                border: 1px solid #f0f0f0;
            }
            
            .stat-card {
                background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
                padding: 25px;
                border-radius: 15px;
                text-align: center;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                min-width: 180px;
                transition: transform 0.3s ease;
                border: 1px solid #dee2e6;
            }
            
            .stat-card:hover {
                transform: translateY(-5px);
                box-shadow: 0 8px 25px rgba(0,0,0,0.15);
            }
            
            .example-btn {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                padding: 10px 18px;
                border-radius: 25px;
                cursor: pointer;
                font-size: 14px;
                font-weight: 500;
                transition: all 0.3s ease;
                box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
            }
            
            .example-btn:hover {
                transform: translateY(-3px);
                box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
            }
            
            .job-card {
                background: white;
                border-left: 5px solid #3498db;
                border-radius: 12px;
                padding: 25px;
                margin-bottom: 20px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                transition: all 0.3s ease;
                border: 1px solid #f0f0f0;
            }
            
            .job-card:hover {
                transform: translateY(-5px);
                box-shadow: 0 8px 25px rgba(0,0,0,0.15);
            }
            
            .similarity-badge {
                background: linear-gradient(135deg, #27ae60, #2ecc71);
                color: white;
                padding: 6px 14px;
                border-radius: 20px;
                font-size: 13px;
                font-weight: bold;
                display: inline-block;
            }
            
            .rank-badge {
                background: linear-gradient(135deg, #e74c3c, #c0392b);
                color: white;
                border-radius: 50%;
                width: 30px;
                height: 30px;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                font-size: 13px;
                font-weight: bold;
                margin-right: 15px;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Callback for search functionality
@app.callback(
    Output('search-results', 'children'),
    [Input('search-button', 'n_clicks')],
    [State('search-query', 'value'), State('top-k-selector', 'value')],
    prevent_initial_call=True
)
def update_search_results(n_clicks, query, top_k):
    if not query or query.strip() == "":
        return html.Div([
            html.Div([
                html.H3("🚀 Ready to Search!", 
                       style={'textAlign': 'center', 'color': '#7f8c8d', 'margin': '40px 0 20px 0'}),
                html.P(
                    "Enter a career query above to find the most similar jobs using semantic search.",
                    style={'textAlign': 'center', 'color': '#95a5a6', 'fontSize': '16px', 'marginBottom': '15px'}
                ),
                html.P(
                    "Try queries like 'Python machine learning', 'React frontend developer', or 'DevOps cloud engineer'.",
                    style={'textAlign': 'center', 'color': '#95a5a6', 'fontSize': '14px', 'fontStyle': 'italic'}
                )
            ], className='main-card')
        ])
    
    # Find similar jobs
    try:
        similar_jobs = find_similar_jobs(query, top_k)
        
        if not similar_jobs:
            return html.Div([
                html.Div([
                    html.H3("😞 No Results Found", 
                           style={'textAlign': 'center', 'color': '#e74c3c'}),
                    html.P("Try a different search query or check if the model is loaded properly.",
                           style={'textAlign': 'center', 'color': '#7f8c8d'})
                ], className='main-card')
            ])
        
        # Create results cards
        result_cards = [
            html.H3(
                f"🎯 Search Results for: '{query}'",
                style={'color': '#2c3e50', 'marginBottom': '10px', 'fontSize': '1.5rem'}
            ),
            html.P(
                f"Found {len(similar_jobs)} most similar jobs using semantic embedding search",
                style={'color': '#7f8c8d', 'marginBottom': '25px', 'fontSize': '1rem'}
            )
        ]
        
        # Job result cards
        for job in similar_jobs:
            # Color coding based on similarity score
            if job['similarity'] >= 0.8:
                border_color = '#27ae60'  # Green - Excellent match
                similarity_color = '#27ae60'
                match_level = "Excellent"
            elif job['similarity'] >= 0.6:
                border_color = '#f39c12'  # Orange - Good match
                similarity_color = '#f39c12'
                match_level = "Good"
            elif job['similarity'] >= 0.4:
                border_color = '#3498db'  # Blue - Fair match
                similarity_color = '#3498db'
                match_level = "Fair"
            else:
                border_color = '#95a5a6'  # Gray - Low match
                similarity_color = '#95a5a6'
                match_level = "Low"
            
            job_card = html.Div([
                html.Div([
                    html.Span(str(job['rank']), className='rank-badge'),
                    html.Span(
                        f"✨ {job['similarity']:.1%} {match_level} Match",
                        className='similarity-badge',
                        style={'background': f'linear-gradient(135deg, {similarity_color}, {similarity_color}dd)'}
                    )
                ], style={'display': 'flex', 'alignItems': 'center', 'marginBottom': '20px'}),
                
                html.H4(
                    job['title'],
                    style={'color': '#2c3e50', 'margin': '0 0 10px 0', 'fontSize': '1.4rem', 'fontWeight': 'bold'}
                ),
                html.P(
                    f"🏢 {job['company']}",
                    style={'color': '#7f8c8d', 'margin': '0 0 15px 0', 'fontSize': '15px', 'fontWeight': '600'}
                ),
                html.P(
                    job['description'],
                    style={'color': '#34495e', 'lineHeight': '1.6', 'marginBottom': '0', 'fontSize': '14px'}
                )
            ], className='job-card', style={'borderLeftColor': border_color})
            
            result_cards.append(job_card)
        
        return html.Div([
            html.Div(result_cards, className='main-card')
        ])
        
    except Exception as e:
        logger.error(f"Search error: {e}")
        return html.Div([
            html.Div([
                html.H3("⚠️ Search Error", 
                       style={'textAlign': 'center', 'color': '#e74c3c'}),
                html.P(f"Error: {str(e)}",
                       style={'textAlign': 'center', 'color': '#7f8c8d'})
            ], className='main-card')
        ])

# Callback for example buttons
@app.callback(
    Output('search-query', 'value'),
    [Input('ex-python', 'n_clicks'),
     Input('ex-react', 'n_clicks'),
     Input('ex-devops', 'n_clicks'),
     Input('ex-data', 'n_clicks'),
     Input('ex-database', 'n_clicks'),
     Input('ex-ai', 'n_clicks'),
     Input('ex-mobile', 'n_clicks'),
     Input('ex-fullstack', 'n_clicks')],
    prevent_initial_call=True
)
def update_query_from_examples(*args):
    ctx = dash.callback_context
    if not ctx.triggered:
        return dash.no_update
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    examples = {
        'ex-python': 'Python developer with machine learning and AI experience',
        'ex-react': 'React frontend engineer with modern JavaScript frameworks',
        'ex-devops': 'DevOps engineer with Kubernetes, AWS, and CI/CD experience',
        'ex-data': 'Data scientist with analytics and visualization skills',
        'ex-database': 'Database administrator with SQL and performance tuning',
        'ex-ai': 'AI engineer with deep learning and computer vision',
        'ex-mobile': 'Mobile developer with React Native or Flutter experience',
        'ex-fullstack': 'Full stack developer with both frontend and backend experience'
    }
    
    return examples.get(button_id, '')

# Callback for embedding visualization
@app.callback(
    Output('embedding-plot', 'figure'),
    [Input('search-button', 'n_clicks')],
    [State('search-query', 'value')],
    prevent_initial_call=True
)
def update_embedding_plot(n_clicks, query):
    try:
        if job_embeddings is not None and len(job_embeddings) > 2:
            # Reduce dimensions to 2D using t-SNE
            perplexity = min(30, len(job_embeddings) - 1)
            tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
            embeddings_2d = tsne.fit_transform(job_embeddings)
            
            # Create DataFrame for plotting
            plot_df = pd.DataFrame({
                'x': embeddings_2d[:, 0],
                'y': embeddings_2d[:, 1],
                'job_title': [job['title'] for job in jobs_data],
                'company': [job['company'] for job in jobs_data],
                'description': [job['description'][:100] + "..." for job in jobs_data]
            })
            
            # Create scatter plot
            fig = px.scatter(
                plot_df, 
                x='x', 
                y='y',
                hover_name='job_title',
                hover_data={
                    'company': True, 
                    'description': True,
                    'x': False, 
                    'y': False
                },
                title="Career Embedding Space (t-SNE Visualization)",
                labels={
                    'x': 't-SNE Dimension 1', 
                    'y': 't-SNE Dimension 2'
                }
            )
            
            fig.update_traces(
                marker=dict(
                    size=10, 
                    line=dict(width=2, color='white'),
                    color='#3498db',
                    opacity=0.7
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
                showlegend=False,
                height=650,
                xaxis=dict(showgrid=True, gridcolor='#f0f0f0'),
                yaxis=dict(showgrid=True, gridcolor='#f0f0f0')
            )
            
            # Add query point if available
            if query and query.strip():
                try:
                    query_embedding = model.encode([query])
                    all_embeddings = np.vstack([job_embeddings, query_embedding])
                    tsne_all = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_embeddings) - 1))
                    all_embeddings_2d = tsne_all.fit_transform(all_embeddings)
                    query_2d = all_embeddings_2d[-1:]
                    
                    fig.add_trace(go.Scatter(
                        x=query_2d[:, 0],
                        y=query_2d[:, 1],
                        mode='markers+text',
                        marker=dict(size=20, color='red', symbol='star', line=dict(width=3, color='white')),
                        text=['🔍 Query'],
                        textposition='top center',
                        name='Search Query',
                        hovertemplate=f'<b>Search Query</b><br>{query}<extra></extra>'
                    ))
                except Exception as e:
                    logger.warning(f"Error adding query point: {e}")
            
            return fig
        
    except Exception as e:
        logger.error(f"Visualization error: {e}")
    
    # Fallback empty plot
    return {
        'data': [],
        'layout': {
            'title': 'Career Embedding Visualization',
            'xaxis': {'title': 'Dimension 1'},
            'yaxis': {'title': 'Dimension 2'},
            'plot_bgcolor': 'white',
            'paper_bgcolor': 'white',
            'height': 650
        }
    }

# Run the app
if __name__ == '__main__':
    print("🚀 Starting Career Embedding Explorer...")
    print(f"📊 Model Status: {model_status}")
    print(f"💼 Jobs Loaded: {len(jobs_data):,}")
    print(f"📈 Categories: {len(job_stats.get('categories', {}))}")
    print("🌐 Open your browser at: http://127.0.0.1:8050")
    print("✨ Ready for semantic job search!")
    
    app.run(debug=True, host='127.0.0.1', port=8050)
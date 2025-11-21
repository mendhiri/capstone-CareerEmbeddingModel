"""
Main layout for Career Embedding Explorer
"""

from dash import html
from app.components.header import create_header
from app.components.search import create_search_section
from app.components.visualization import create_visualization_section

def create_main_layout(model_status="Unknown", total_jobs=0, categories_count=0):
    """Create the main application layout"""
    
    return html.Div([
        # Header
        create_header(model_status, total_jobs, categories_count),
        
        # Main Content Container
        html.Div([
            # Search Section
            create_search_section(),
            
            # Search Results Section (will be populated by callbacks)
            html.Div(id='search-results-container'),
            
            # Visualization Section
            create_visualization_section()
        ], style={
            'maxWidth': '1200px',
            'margin': '0 auto',
            'padding': '20px'
        })
    ], style={
        'backgroundColor': '#f8f9fa',
        'minHeight': '100vh',
        'fontFamily': 'system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif'
    })
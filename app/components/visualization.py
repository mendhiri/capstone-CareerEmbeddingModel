"""
Visualization component for Career Embedding Explorer
"""

from dash import html, dcc

def create_visualization_section():
    """Create visualization section with embedding plot"""
    
    return html.Div([
        html.H2(
            "📈 Career Embedding Visualization",
            style={
                'color': '#2c3e50',
                'marginBottom': '20px',
                'fontSize': '1.8rem'
            }
        ),
        
        # Description
        html.P(
            "Interactive t-SNE visualization of job embeddings in 2D space. "
            "Similar career positions cluster together, showing semantic relationships.",
            style={
                'color': '#7f8c8d',
                'marginBottom': '20px',
                'lineHeight': '1.5'
            }
        ),
        
        # Plot
        dcc.Graph(
            id='embedding-plot',
            style={'height': '600px'},
            config={
                'displayModeBar': True,
                'displaylogo': False,
                'modeBarButtonsToRemove': ['pan2d', 'lasso2d', 'select2d']
            }
        )
    ], style={
        'backgroundColor': '#ffffff',
        'padding': '25px',
        'borderRadius': '15px',
        'boxShadow': '0 4px 15px rgba(0,0,0,0.1)',
        'marginBottom': '30px'
    })
"""
Search component for Career Embedding Explorer
"""

from dash import html, dcc

def create_search_section():
    """Create search input section with examples"""
    
    return html.Div([
        html.H2(
            "🔍 Semantic Job Search",
            style={
                'color': '#2c3e50',
                'marginBottom': '20px',
                'fontSize': '1.8rem'
            }
        ),
        
        # Search Input
        dcc.Textarea(
            id='search-query',
            placeholder='Enter your career query (e.g., "Python developer with machine learning experience", "Frontend engineer React", "Data scientist with NLP")...',
            style={
                'width': '100%',
                'height': '100px',
                'padding': '15px',
                'fontSize': '16px',
                'border': '2px solid #bdc3c7',
                'borderRadius': '10px',
                'outline': 'none',
                'resize': 'vertical',
                'fontFamily': 'system-ui, -apple-system, sans-serif'
            }
        ),
        
        html.Br(),
        
        # Search Controls
        html.Div([
            html.Label("Number of Results:", style={'marginRight': '10px', 'fontWeight': 'bold'}),
            dcc.Dropdown(
                id='top-k-selector',
                options=[
                    {'label': '🥇 Top 3 Results', 'value': 3},
                    {'label': '🏆 Top 5 Results', 'value': 5},
                    {'label': '📊 Top 7 Results', 'value': 7},
                    {'label': '📈 Top 10 Results', 'value': 10}
                ],
                value=5,
                style={'width': '200px', 'display': 'inline-block', 'marginRight': '20px'}
            ),
            
            html.Button(
                '🚀 Search Jobs',
                id='search-button',
                n_clicks=0,
                style={
                    'backgroundColor': '#3498db',
                    'color': 'white',
                    'border': 'none',
                    'padding': '12px 25px',
                    'borderRadius': '8px',
                    'cursor': 'pointer',
                    'fontSize': '16px',
                    'fontWeight': 'bold',
                    'boxShadow': '0 2px 5px rgba(52,152,219,0.3)'
                }
            )
        ], style={'marginTop': '15px', 'display': 'flex', 'alignItems': 'center', 'flexWrap': 'wrap'}),
        
        # Quick Search Examples
        html.Div([
            html.H4("💡 Quick Search Examples:", style={'color': '#7f8c8d', 'marginBottom': '10px'}),
            html.Div([
                html.Button("🐍 Python + ML", id='example-1', className='example-btn', n_clicks=0),
                html.Button("⚛️ React Frontend", id='example-2', className='example-btn', n_clicks=0),
                html.Button("☁️ Cloud DevOps", id='example-3', className='example-btn', n_clicks=0),
                html.Button("📊 Data Science", id='example-4', className='example-btn', n_clicks=0),
                html.Button("🔧 Full Stack", id='example-5', className='example-btn', n_clicks=0),
                html.Button("📱 Mobile Dev", id='example-6', className='example-btn', n_clicks=0),
                html.Button("🤖 AI Engineer", id='example-7', className='example-btn', n_clicks=0),
                html.Button("🗄️ Database Admin", id='example-8', className='example-btn', n_clicks=0)
            ], style={
                'display': 'flex', 
                'flexWrap': 'wrap', 
                'gap': '8px',
                'marginTop': '10px'
            })
        ], style={'marginTop': '25px'})
    ], style={
        'backgroundColor': '#ffffff',
        'padding': '25px',
        'borderRadius': '15px',
        'boxShadow': '0 4px 15px rgba(0,0,0,0.1)',
        'marginBottom': '30px'
    })
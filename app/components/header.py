"""
Header component for Career Embedding Explorer
"""

from dash import html, dcc

def create_header(model_status="Unknown", total_jobs=0, categories_count=0):
    """Create header component with statistics cards"""
    
    return html.Div([
        # Main Title
        html.H1(
            "🎯 Career Embedding Explorer",
            style={
                'textAlign': 'center',
                'color': '#2c3e50',
                'marginBottom': '10px',
                'fontSize': '2.5rem',
                'fontWeight': 'bold'
            }
        ),
        html.P(
            "Semantic Job Search powered by Career-tuned Embedding Model",
            style={
                'textAlign': 'center',
                'color': '#7f8c8d',
                'fontSize': '1.2rem',
                'marginBottom': '30px'
            }
        ),
        
        # Statistics Cards
        html.Div([
            html.Div([
                html.H3("📊", style={'margin': '0', 'fontSize': '2rem'}),
                html.H4("Model Status", style={'margin': '5px 0', 'color': '#2c3e50'}),
                html.P(
                    model_status.replace(" ", "\\n"), 
                    style={'margin': '0', 'color': '#27ae60', 'fontWeight': 'bold', 'whiteSpace': 'pre-line'}
                )
            ], className="stat-card", style={
                'backgroundColor': '#ecf0f1',
                'padding': '20px',
                'borderRadius': '10px',
                'textAlign': 'center',
                'boxShadow': '0 2px 10px rgba(0,0,0,0.1)',
                'margin': '0 10px',
                'minWidth': '180px'
            }),
            
            html.Div([
                html.H3("💼", style={'margin': '0', 'fontSize': '2rem'}),
                html.H4("Job Database", style={'margin': '5px 0', 'color': '#2c3e50'}),
                html.P(
                    f"{total_jobs:,} Jobs\\nLoaded", 
                    style={'margin': '0', 'color': '#3498db', 'fontWeight': 'bold', 'whiteSpace': 'pre-line'}
                )
            ], className="stat-card", style={
                'backgroundColor': '#ecf0f1',
                'padding': '20px',
                'borderRadius': '10px',
                'textAlign': 'center',
                'boxShadow': '0 2px 10px rgba(0,0,0,0.1)',
                'margin': '0 10px',
                'minWidth': '180px'
            }),
            
            html.Div([
                html.H3("📈", style={'margin': '0', 'fontSize': '2rem'}),
                html.H4("Categories", style={'margin': '5px 0', 'color': '#2c3e50'}),
                html.P(
                    f"{categories_count}\\nDetected", 
                    style={'margin': '0', 'color': '#e74c3c', 'fontWeight': 'bold', 'whiteSpace': 'pre-line'}
                )
            ], className="stat-card", style={
                'backgroundColor': '#ecf0f1',
                'padding': '20px',
                'borderRadius': '10px',
                'textAlign': 'center',
                'boxShadow': '0 2px 10px rgba(0,0,0,0.1)',
                'margin': '0 10px',
                'minWidth': '180px'
            })
        ], style={
            'display': 'flex',
            'justifyContent': 'center',
            'marginBottom': '40px',
            'flexWrap': 'wrap',
            'gap': '10px'
        })
    ], style={
        'backgroundColor': '#ffffff',
        'padding': '30px 20px',
        'borderBottom': '1px solid #ecf0f1'
    })
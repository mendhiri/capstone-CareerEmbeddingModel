"""
Job card components for displaying search results
"""

from dash import html

def create_job_card(job, rank):
    """Create a job card for search results"""
    
    # Determine similarity color based on score
    similarity = job.get('similarity', 0)
    if similarity >= 0.8:
        border_color = '#27ae60'  # Green - Excellent match
        similarity_color = '#27ae60'
        match_label = 'Excellent'
    elif similarity >= 0.6:
        border_color = '#f39c12'  # Orange - Good match
        similarity_color = '#f39c12'
        match_label = 'Good'
    elif similarity >= 0.4:
        border_color = '#3498db'  # Blue - Fair match
        similarity_color = '#3498db'
        match_label = 'Fair'
    else:
        border_color = '#95a5a6'  # Gray - Low match
        similarity_color = '#95a5a6'
        match_label = 'Low'
    
    # Extract keywords if available
    keywords = job.get('keywords', '')
    if isinstance(keywords, list):
        keywords = ', '.join(keywords)
    
    # Create keyword tags
    keyword_tags = []
    if keywords:
        for keyword in str(keywords).split(', ')[:8]:  # Limit to 8 keywords
            if keyword.strip():
                keyword_tags.append(
                    html.Span(
                        keyword.strip(), 
                        style={
                            'backgroundColor': '#ecf0f1',
                            'color': '#2c3e50',
                            'padding': '3px 8px',
                            'borderRadius': '12px',
                            'fontSize': '11px',
                            'margin': '2px 4px 2px 0',
                            'display': 'inline-block'
                        }
                    )
                )
    
    return html.Div([
        # Rank and Similarity Badge
        html.Div([
            html.Span(
                str(rank), 
                style={
                    'backgroundColor': '#e74c3c',
                    'color': 'white',
                    'borderRadius': '50%',
                    'width': '25px',
                    'height': '25px',
                    'display': 'inline-flex',
                    'alignItems': 'center',
                    'justifyContent': 'center',
                    'fontSize': '12px',
                    'fontWeight': 'bold',
                    'marginRight': '10px'
                }
            ),
            html.Span(
                f"✨ {similarity:.1%} {match_label}",
                style={
                    'backgroundColor': similarity_color,
                    'color': 'white',
                    'padding': '5px 12px',
                    'borderRadius': '15px',
                    'fontSize': '12px',
                    'fontWeight': 'bold',
                    'display': 'inline-block'
                }
            )
        ], style={'display': 'flex', 'alignItems': 'center', 'marginBottom': '15px'}),
        
        # Job Title
        html.H4(
            job.get('position', job.get('title', 'Unknown Position')),
            style={
                'color': '#2c3e50',
                'margin': '0 0 8px 0',
                'fontSize': '1.3rem',
                'lineHeight': '1.3'
            }
        ),
        
        # Company
        html.P(
            f"🏢 {job.get('company', 'Unknown Company')}",
            style={
                'color': '#7f8c8d',
                'margin': '0 0 12px 0',
                'fontSize': '14px',
                'fontWeight': 'bold'
            }
        ),
        
        # Category and Experience
        html.Div([
            html.Span(
                f"📂 {job.get('category', 'Unknown')}",
                style={
                    'backgroundColor': '#3498db',
                    'color': 'white',
                    'padding': '4px 8px',
                    'borderRadius': '12px',
                    'fontSize': '11px',
                    'marginRight': '8px',
                    'display': 'inline-block'
                }
            ),
            html.Span(
                f"💼 {job.get('experience', 'Not specified')}",
                style={
                    'backgroundColor': '#95a5a6',
                    'color': 'white',
                    'padding': '4px 8px',
                    'borderRadius': '12px',
                    'fontSize': '11px',
                    'display': 'inline-block'
                }
            )
        ], style={'marginBottom': '12px'}),
        
        # Description
        html.P(
            job.get('description', 'No description available'),
            style={
                'color': '#34495e',
                'lineHeight': '1.5',
                'marginBottom': '15px',
                'fontSize': '14px'
            }
        ),
        
        # Keywords/Skills
        html.Div([
            html.Strong("💼 Skills: ", style={'color': '#7f8c8d', 'marginRight': '8px'}),
            html.Div(keyword_tags, style={'display': 'inline'})
        ], style={'marginTop': '10px'}) if keyword_tags else html.Div()
        
    ], style={
        'backgroundColor': 'white',
        'borderLeft': f'4px solid {border_color}',
        'borderRadius': '10px',
        'padding': '20px',
        'marginBottom': '15px',
        'boxShadow': '0 2px 10px rgba(0,0,0,0.1)',
        'transition': 'all 0.3s ease'
    }, className='job-card')

def create_empty_results():
    """Create empty state for search results"""
    return html.Div([
        html.H3("🚀 Ready to Search!", style={'color': '#7f8c8d', 'textAlign': 'center'}),
        html.P(
            "Enter a career query above to find the most similar jobs using semantic search.",
            style={'color': '#95a5a6', 'textAlign': 'center', 'fontSize': '16px'}
        ),
        html.P(
            "Try queries like 'Python machine learning', 'React frontend developer', or 'DevOps cloud engineer'.",
            style={'color': '#95a5a6', 'textAlign': 'center', 'fontSize': '14px', 'fontStyle': 'italic'}
        )
    ], style={
        'backgroundColor': '#ffffff',
        'padding': '40px',
        'borderRadius': '15px',
        'textAlign': 'center',
        'boxShadow': '0 4px 15px rgba(0,0,0,0.1)'
    })

def create_results_header(query, results_count):
    """Create header for search results"""
    return html.Div([
        html.H3(
            f"🎯 Search Results for: '{query}'",
            style={'color': '#2c3e50', 'marginBottom': '10px'}
        ),
        html.P(
            f"Found {results_count} most similar jobs using semantic embedding search",
            style={'color': '#7f8c8d', 'marginBottom': '20px'}
        )
    ])
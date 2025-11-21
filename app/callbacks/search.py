"""
Search-related callbacks for Career Embedding Explorer
"""

import dash
from dash import Input, Output, State, callback
from app.components.job_card import create_job_card, create_empty_results, create_results_header

# Example queries for quick search
EXAMPLE_QUERIES = {
    'example-1': 'Python developer with machine learning and AI experience',
    'example-2': 'React frontend engineer with modern JavaScript frameworks',
    'example-3': 'Cloud DevOps engineer with Kubernetes and AWS experience',
    'example-4': 'Data scientist with analytics and visualization skills',
    'example-5': 'Full stack developer with both frontend and backend experience',
    'example-6': 'Mobile app developer with React Native or Flutter',
    'example-7': 'AI engineer with deep learning and computer vision',
    'example-8': 'Database administrator with SQL and performance optimization'
}

def register_search_callbacks(app, search_function):
    """Register search-related callbacks"""
    
    @app.callback(
        Output('search-results-container', 'children'),
        [Input('search-button', 'n_clicks'),
         Input('search-query', 'n_submit')],
        [State('search-query', 'value'),
         State('top-k-selector', 'value')]
    )
    def update_search_results(n_clicks, n_submit, query, top_k):
        """Update search results based on query"""
        
        # Check if search was triggered
        if not query or query.strip() == "":
            return create_empty_results()
        
        try:
            # Perform search
            similar_jobs = search_function(query.strip(), top_k)
            
            if not similar_jobs:
                return create_no_results(query)
            
            # Create results
            result_components = [create_results_header(query, len(similar_jobs))]
            
            # Add job cards
            for job in similar_jobs:
                rank = job.get('rank', len(result_components))
                result_components.append(create_job_card(job, rank))
            
            return result_components
            
        except Exception as e:
            return create_error_results(query, str(e))
    
    @app.callback(
        Output('search-query', 'value'),
        [Input('example-1', 'n_clicks'),
         Input('example-2', 'n_clicks'),
         Input('example-3', 'n_clicks'),
         Input('example-4', 'n_clicks'),
         Input('example-5', 'n_clicks'),
         Input('example-6', 'n_clicks'),
         Input('example-7', 'n_clicks'),
         Input('example-8', 'n_clicks')],
        prevent_initial_call=True
    )
    def update_query_from_examples(btn1, btn2, btn3, btn4, btn5, btn6, btn7, btn8):
        """Update search query when example button is clicked"""
        
        ctx = dash.callback_context
        if not ctx.triggered:
            return dash.no_update
        
        button_id = ctx.triggered[0]['prop_id'].split('.')[0]
        return EXAMPLE_QUERIES.get(button_id, '')

def create_no_results(query):
    """Create no results found message"""
    
    return [
        create_results_header(query, 0),
        {
            'type': 'Div',
            'props': {
                'children': [
                    {
                        'type': 'H3',
                        'props': {
                            'children': '🔍 No Results Found',
                            'style': {'color': '#e74c3c', 'textAlign': 'center'}
                        }
                    },
                    {
                        'type': 'P',
                        'props': {
                            'children': f'No jobs match your query "{query}". Try different keywords or broader terms.',
                            'style': {'color': '#7f8c8d', 'textAlign': 'center'}
                        }
                    }
                ],
                'style': {
                    'backgroundColor': '#ffffff',
                    'padding': '40px',
                    'borderRadius': '15px',
                    'textAlign': 'center',
                    'boxShadow': '0 4px 15px rgba(0,0,0,0.1)'
                }
            }
        }
    ]

def create_error_results(query, error_msg):
    """Create error message for search results"""
    
    return [
        create_results_header(query, 0),
        {
            'type': 'Div',
            'props': {
                'children': [
                    {
                        'type': 'H3',
                        'props': {
                            'children': '❌ Search Error',
                            'style': {'color': '#e74c3c', 'textAlign': 'center'}
                        }
                    },
                    {
                        'type': 'P',
                        'props': {
                            'children': f'Error performing search: {error_msg}',
                            'style': {'color': '#7f8c8d', 'textAlign': 'center'}
                        }
                    }
                ],
                'style': {
                    'backgroundColor': '#ffffff',
                    'padding': '40px',
                    'borderRadius': '15px',
                    'textAlign': 'center',
                    'boxShadow': '0 4px 15px rgba(0,0,0,0.1)'
                }
            }
        }
    ]
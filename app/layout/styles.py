"""
CSS styles for Career Embedding Explorer
"""

def get_custom_css():
    """Return custom CSS styling for the application"""
    
    return '''
        .example-btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 8px 15px;
            border-radius: 20px;
            cursor: pointer;
            font-size: 14px;
            font-weight: 500;
            transition: all 0.3s ease;
            box-shadow: 0 2px 8px rgba(0,0,0,0.15);
            margin: 2px;
        }
        
        .example-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 15px rgba(0,0,0,0.25);
        }
        
        .job-card {
            transition: all 0.3s ease;
        }
        
        .job-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 5px 20px rgba(0,0,0,0.15) !important;
        }
        
        .stat-card {
            transition: all 0.3s ease;
        }
        
        .stat-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 20px rgba(0,0,0,0.15) !important;
        }
        
        /* Custom scrollbar for textarea */
        textarea::-webkit-scrollbar {
            width: 8px;
        }
        
        textarea::-webkit-scrollbar-track {
            background: #f1f1f1;
            border-radius: 4px;
        }
        
        textarea::-webkit-scrollbar-thumb {
            background: #bdc3c7;
            border-radius: 4px;
        }
        
        textarea::-webkit-scrollbar-thumb:hover {
            background: #95a5a6;
        }
        
        /* Responsive design */
        @media (max-width: 768px) {
            .main-title {
                font-size: 2rem !important;
            }
            
            .stat-card {
                margin: 5px !important;
                min-width: 140px !important;
            }
            
            .example-btn {
                font-size: 12px;
                padding: 6px 12px;
            }
        }
        
        /* Loading animation */
        @keyframes pulse {
            0% { opacity: 1; }
            50% { opacity: 0.5; }
            100% { opacity: 1; }
        }
        
        .loading {
            animation: pulse 2s infinite;
        }
        
        /* Success/error indicators */
        .success-indicator {
            color: #27ae60;
            font-weight: bold;
        }
        
        .error-indicator {
            color: #e74c3c;
            font-weight: bold;
        }
        
        .warning-indicator {
            color: #f39c12;
            font-weight: bold;
        }
    '''

def get_app_index_string():
    """Return custom HTML template with CSS"""
    
    return '''
    <!DOCTYPE html>
    <html>
        <head>
            {%metas%}
            <title>🎯 Career Embedding Explorer</title>
            {%favicon%}
            {%css%}
            <style>
                ''' + get_custom_css() + '''
            </style>
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <meta name="description" content="Semantic job search powered by career-tuned embedding models">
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
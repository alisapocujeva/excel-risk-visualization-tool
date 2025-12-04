"""
Export utilities for charts and summaries.
Supports PDF and HTML export.
"""
import plotly.graph_objects as go
from typing import Optional
import streamlit as st
import base64
from io import BytesIO


def export_chart_html(fig: go.Figure) -> str:
    """
    Export Plotly chart to HTML string.
    
    Args:
        fig: Plotly figure
        
    Returns:
        HTML string
    """
    if fig is None:
        return ""
    return fig.to_html(include_plotlyjs='cdn')


def export_summary_html(summary: str, title: str = "Risk Register Summary") -> str:
    """
    Export summary to HTML format.
    
    Args:
        summary: Summary text
        title: Title for the HTML document
        
    Returns:
        HTML string
    """
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>{title}</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 40px auto;
                padding: 20px;
                line-height: 1.6;
            }}
            h1 {{
                color: #2c3e50;
                border-bottom: 2px solid #3498db;
                padding-bottom: 10px;
            }}
            .summary {{
                background-color: #f8f9fa;
                padding: 20px;
                border-radius: 5px;
                margin-top: 20px;
            }}
        </style>
    </head>
    <body>
        <h1>{title}</h1>
        <div class="summary">
            {summary.replace(chr(10), '<br>')}
        </div>
    </body>
    </html>
    """
    return html


def get_download_link_html(html_content: str, filename: str, link_text: str) -> str:
    """
    Generate a download link for HTML content.
    
    Args:
        html_content: HTML content to download
        filename: Filename for download
        link_text: Text for the download link
        
    Returns:
        HTML string with download link
    """
    b64 = base64.b64encode(html_content.encode()).decode()
    href = f'<a href="data:text/html;base64,{b64}" download="{filename}">{link_text}</a>'
    return href


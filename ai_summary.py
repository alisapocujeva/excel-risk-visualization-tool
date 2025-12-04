"""
AI summary generation module.
Uses GPT-4.1 (or gpt-4o) to generate executive summaries of risk data.
"""
import os
from openai import OpenAI
from typing import Optional
import pandas as pd
import streamlit as st

# OpenAI model to use (gpt-4o is used as GPT-4.1 may not be available)
OPENAI_MODEL = "gpt-4o"  # Change to "gpt-4.1" if available


def get_openai_client() -> Optional[OpenAI]:
    """Initialize OpenAI client from environment variable."""
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        st.error("OPENAI_API_KEY environment variable not set!")
        return None
    return OpenAI(api_key=api_key)


def generate_ai_summary(df: pd.DataFrame, client: OpenAI) -> str:
    """
    Generate an AI summary (120-180 words) of the risk register.
    
    Args:
        df: Standardized DataFrame
        client: OpenAI client
        
    Returns:
        Summary text
    """
    # Guard against empty DataFrames
    if df is None or df.empty:
        return "No data available to generate summary."
    
    # Prepare summary statistics
    total_risks = len(df)
    
    # Top risks
    if 'risk_score' in df.columns:
        top_risks = df.nlargest(5, 'risk_score')
        top_risks_text = ""
        if 'title' in top_risks.columns:
            top_risks_text = "\n".join([
                f"- {row.get('title', 'Unnamed')} (Score: {row.get('risk_score', 'N/A')})"
                for _, row in top_risks.iterrows()
            ])
    else:
        top_risks_text = "Risk scores not available"
    
    # Category distribution
    if 'category' in df.columns:
        category_dist = df['category'].value_counts().head(5)
        category_text = ", ".join([f"{cat} ({count})" for cat, count in category_dist.items()])
    else:
        category_text = "Categories not available"
    
    # Status breakdown
    if 'status' in df.columns:
        status_dist = df['status'].value_counts()
        status_text = ", ".join([f"{stat} ({count})" for stat, count in status_dist.items()])
    else:
        status_text = "Status information not available"
    
    # Mitigation gaps
    if 'mitigation' in df.columns:
        risks_without_mitigation = df[df['mitigation'].isna() | (df['mitigation'].astype(str).str.strip() == '')]
        mitigation_gap_count = len(risks_without_mitigation)
    else:
        mitigation_gap_count = 0
    
    prompt = f"""You are a senior risk management consultant at NIRAS. Generate a concise, factual executive summary (120-180 words) of this risk register analysis.

Key Statistics:
- Total risks: {total_risks}
- Top 5 risks by score:
{top_risks_text}
- Top categories: {category_text}
- Status breakdown: {status_text}
- Risks without mitigation measures: {mitigation_gap_count}

The summary must cover:
1. Top risks and their significance
2. Key risk categories and patterns
3. Overall themes and patterns observed
4. Mitigation gaps and concerns
5. Recommended focus areas for management

Write in a professional, concise style suitable for senior NIRAS risk managers. Be factual and actionable. The summary must be EXACTLY 120-180 words. Count your words carefully."""

    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are a senior risk management consultant. Write concise, factual executive summaries. Always write exactly 120-180 words."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=350  # Allow enough tokens for 180 words
        )
        
        summary = response.choices[0].message.content.strip()
        
        # Verify word count (rough check)
        word_count = len(summary.split())
        if word_count < 120:
            # If too short, ask for expansion
            summary = f"{summary}\n\n[Note: Summary is {word_count} words. Please expand to 120-180 words for full analysis.]"
        elif word_count > 200:
            # If too long, truncate intelligently
            words = summary.split()
            summary = ' '.join(words[:180]) + "..."
        
        return summary
        
    except Exception as e:
        st.error(f"AI summary generation failed: {str(e)}")
        return f"Summary generation error: {str(e)}"


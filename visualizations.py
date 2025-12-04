"""
Visualization module for risk data.
Creates heatmaps, bar charts, and other visualizations with robust error handling.
Also contains utilities for custom HTML rendering of risk tables.
"""
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Optional
import streamlit as st
from html import escape


def create_likelihood_impact_heatmap(df: pd.DataFrame) -> Optional[go.Figure]:
    """
    Create a likelihood × impact heatmap with green → red gradient.
    Only runs if both columns exist AND contain at least one non-null row.
    """
    try:
        if df is None or df.empty:
            return None
            
        if 'likelihood' not in df.columns or 'impact' not in df.columns:
            return None
        
        # Check for at least one non-null row
        df_clean = df.dropna(subset=['likelihood', 'impact']).copy()
        if df_clean.empty:
            return None
        
        df_clean['likelihood'] = pd.to_numeric(df_clean['likelihood'], errors='coerce')
        df_clean['impact'] = pd.to_numeric(df_clean['impact'], errors='coerce')
        df_clean = df_clean.dropna(subset=['likelihood', 'impact'])
        
        if df_clean.empty:
            return None
        
        # Create bins for better visualization
        likelihood_bins = sorted([x for x in df_clean['likelihood'].unique() if pd.notna(x)])
        impact_bins = sorted([x for x in df_clean['impact'].unique() if pd.notna(x)])
        
        if not likelihood_bins or not impact_bins:
            return None
        
        # Count risks in each cell and build hover text using impact_detail where available
        heatmap_data = []
        hover_text = []
        for lik in likelihood_bins:
            row_counts = []
            row_hover = []
            for imp in impact_bins:
                cell_df = df_clean[(df_clean['likelihood'] == lik) & (df_clean['impact'] == imp)]
                count = len(cell_df)
                row_counts.append(count)
                if count == 0:
                    row_hover.append("No risks")
                else:
                    # Aggregate up to a few impact_detail strings for hover
                    details = []
                    if "impact_detail" in cell_df.columns:
                        details = [
                            str(v)
                            for v in cell_df["impact_detail"].dropna().unique()
                            if str(v).strip()
                        ][:3]
                    if details:
                        detail_text = "<br>".join(details)
                        row_hover.append(f"Risks: {count}<br>{detail_text}")
                    else:
                        row_hover.append(f"Risks: {count}")
            heatmap_data.append(row_counts)
            hover_text.append(row_hover)

        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data,
            x=impact_bins,
            y=likelihood_bins,
            colorscale='RdYlGn_r',  # Red-Yellow-Green reversed (red = high risk)
            colorbar=dict(title="Number of Risks"),
            text=hover_text,
            textfont={"size": 12},
            hovertemplate='Likelihood: %{y}<br>Impact: %{x}<br>%{text}<extra></extra>'
        ))
        
        fig.update_layout(
            title="Risk Heatmap: Likelihood × Impact",
            xaxis_title="Impact",
            yaxis_title="Likelihood",
            width=700,
            height=500,
            font=dict(size=12)
        )
        
        return fig
    except Exception as e:
        st.error(f"Error creating heatmap: {str(e)}")
        return None


def create_top_risks_chart(df: pd.DataFrame, top_n: int = 10) -> Optional[go.Figure]:
    """
    Show the Top N risks as a report-style table (go.Table) instead of a bar chart.
    Uses translated English titles from the cleaned DataFrame.
    Columns: Rank, Risk Title, Probability (L), Impact (I), Score.
    """
    try:
        if df is None or df.empty:
            return None

        required_cols = ["risk_score", "likelihood", "impact"]
        if not all(c in df.columns for c in required_cols):
            return None

        df_clean = df.dropna(subset=["risk_score"]).copy()
        if df_clean.empty:
            return None

        df_clean["risk_score"] = pd.to_numeric(df_clean["risk_score"], errors="coerce")
        df_clean["likelihood"] = pd.to_numeric(df_clean["likelihood"], errors="coerce")
        df_clean["impact"] = pd.to_numeric(df_clean["impact"], errors="coerce")
        df_clean = df_clean.dropna(subset=["risk_score"])

        if df_clean.empty:
            return None

        # Sort by highest risk score first
        df_sorted = df_clean.sort_values("risk_score", ascending=False)
        top_risks = df_sorted.head(top_n)
        if top_risks.empty:
            return None

        # Use translated title (already translated in data_cleaning)
        if "title" in top_risks.columns:
            titles = top_risks["title"].fillna("Unnamed Risk").astype(str).tolist()
        elif "id" in top_risks.columns:
            titles = (
                "Risk " + top_risks["id"].fillna("Unknown").astype(str)
            ).tolist()
        else:
            titles = [f"Risk {i+1}" for i in range(len(top_risks))]

        ranks = list(range(1, len(top_risks) + 1))
        probs = top_risks["likelihood"].round(1).tolist()
        imps = top_risks["impact"].round(1).tolist()
        scores = top_risks["risk_score"].round(1).tolist()

        header = dict(
            values=["Rank", "Risk Title", "Probability (L)", "Impact (I)", "Score"],
            fill_color="#f2f2f2",
            align="left",
            font=dict(color="#333", size=12, family="sans-serif"),
        )

        cells = dict(
            values=[ranks, titles, probs, imps, scores],
            align=["center", "left", "center", "center", "center"],
            fill_color="white",
            font=dict(size=11, family="sans-serif"),
        )

        fig = go.Figure(data=[go.Table(header=header, cells=cells)])
        fig.update_layout(
            title=f"Top {len(top_risks)} Risks by Risk Score",
            margin=dict(l=0, r=0, t=40, b=0),
            height=max(300, 40 + len(top_risks) * 25),
            width=1000,  # Wider table to accommodate full English titles
        )
        
        # Plotly tables automatically wrap text in cells, ensuring full English titles are visible

        return fig
    except Exception as e:
        st.error(f"Error creating top risks table: {str(e)}")
        return None


def create_category_distribution_chart(df: pd.DataFrame) -> Optional[go.Figure]:
    """Create a bar chart showing distribution of risks by category."""
    try:
        if df is None or df.empty:
            return None
            
        if 'category' not in df.columns:
            return None
        
        # Filter out None/NaN categories
        category_data = df['category'].dropna()
        category_data = category_data[category_data.astype(str).str.strip() != '']
        
        if category_data.empty:
            return None
        
        category_counts = category_data.value_counts().sort_values(ascending=True)
        
        if category_counts.empty:
            return None
        
        # Color-blind friendly palette
        colors = px.colors.qualitative.Set3
        
        fig = go.Figure(data=go.Bar(
            x=category_counts.values,
            y=category_counts.index,
            orientation='h',
            marker=dict(color=colors[:len(category_counts)]),
            text=category_counts.values,
            textposition='outside',
            hovertemplate='<b>%{y}</b><br>Count: %{x}<extra></extra>'
        ))
        
        fig.update_layout(
            title="Risk Distribution by Category",
            xaxis_title="Number of Risks",
            yaxis_title="Category",
            width=800,
            height=max(400, len(category_counts) * 30),
            font=dict(size=11),
            yaxis=dict(autorange="reversed")
        )
        
        return fig
    except Exception as e:
        st.error(f"Error creating category distribution chart: {str(e)}")
        return None


def create_owner_workload_chart(df: pd.DataFrame) -> Optional[go.Figure]:
    """Create a bar chart showing number of risks per owner."""
    try:
        if df is None or df.empty:
            return None
            
        if 'owner' not in df.columns:
            return None
        
        # Strict condition: hide chart if all owners are NaN or all are 'Unknown'
        if df['owner'].isna().all() or (df['owner'] == 'Unknown').all():
            return None
        
        # Filter out empty / placeholder owners
        owner_data = df['owner'].dropna().astype(str).str.strip()
        owner_data = owner_data[~owner_data.str.lower().isin(['', 'unassigned', 'unknown'])]

        # Hide chart entirely if no real owners remain
        if owner_data.empty:
            return None
        
        owner_counts = owner_data.value_counts().sort_values(ascending=True)
        
        if owner_counts.empty:
            return None
        
        # Color-blind friendly palette
        colors = px.colors.qualitative.Pastel
        
        fig = go.Figure(data=go.Bar(
            x=owner_counts.values,
            y=owner_counts.index,
            orientation='h',
            marker=dict(color=colors[:len(owner_counts)]),
            text=owner_counts.values,
            textposition='outside',
            hovertemplate='<b>%{y}</b><br>Number of Risks: %{x}<extra></extra>'
        ))
        
        fig.update_layout(
            title="Risk Owner Workload",
            xaxis_title="Number of Risks",
            yaxis_title="Owner",
            width=800,
            height=max(400, len(owner_counts) * 30),
            font=dict(size=11),
            yaxis=dict(autorange="reversed")
        )
        
        return fig
    except Exception as e:
        st.error(f"Error creating owner workload chart: {str(e)}")
        return None


def create_status_breakdown_chart(df: pd.DataFrame) -> Optional[go.Figure]:
    """Create a pie chart showing status breakdown."""
    try:
        if df is None or df.empty:
            return None
            
        if 'status' not in df.columns:
            return None
        
        # Handle missing status - should already be "Unknown" from normalization
        status_data = df['status'].fillna('Unknown')
        status_data = status_data.replace(['', ' ', 'nan', 'NaN', 'None'], 'Unknown')
        
        status_counts = status_data.value_counts()
        
        if status_counts.empty:
            return None
        
        # Color-blind friendly palette
        colors = px.colors.qualitative.Set2
        
        fig = go.Figure(data=go.Pie(
            labels=status_counts.index,
            values=status_counts.values,
            hole=0.4,
            marker=dict(colors=colors[:len(status_counts)]),
            textinfo='label+percent+value',
            hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
        ))
        
        fig.update_layout(
            title="Risk Status Breakdown",
            width=600,
            height=500,
            font=dict(size=11)
        )
        
        return fig
    except Exception as e:
        st.error(f"Error creating status breakdown chart: {str(e)}")
        return None


def render_html_risk_table(df: pd.DataFrame) -> str:
    """
    Render a custom HTML risk table suitable for print-style views.
    Assumes columns (after renaming in app.py): 
    ['ID', 'Category', 'Owner', 'Title', 'Description', 'L', 'I', 'Score', 'Mitigation']
    The function is robust to missing 'Owner' or other columns.
    """
    if df is None or df.empty:
        return "<p>No risks to display.</p>"

    # Work on a copy to avoid side-effects
    table_df = df.copy()

    # Determine if Owner column is present
    has_owner = "Owner" in table_df.columns

    # Desired column order (some may be missing)
    base_order_with_owner = [
        "ID", "Category", "Owner", "Title", "Description",
        "L", "I", "Score", "Mitigation",
    ]
    base_order_without_owner = [
        "ID", "Category", "Title", "Description",
        "L", "I", "Score", "Mitigation",
    ]

    if has_owner:
        column_order = [c for c in base_order_with_owner if c in table_df.columns]
        col_widths = {
            "ID": "4%",
            "Category": "10%",
            "Owner": "8%",
            "Title": "15%",
            "Description": "30%",
            "L": "4%",
            "I": "4%",
            "Score": "4%",
            "Mitigation": "21%",
        }
    else:
        column_order = [c for c in base_order_without_owner if c in table_df.columns]
        col_widths = {
            "ID": "4%",
            "Category": "10%",
            "Title": "15%",
            # Description picks up Owner's 8% → 38% total
            "Description": "38%",
            "L": "4%",
            "I": "4%",
            "Score": "4%",
            "Mitigation": "21%",
        }

    # Reorder DataFrame columns according to the chosen order
    table_df = table_df[column_order]

    # Base CSS for the table
    style = """
    <style>
        table.risk-table {
            width: 100%;
            table-layout: fixed;
            border-collapse: collapse;
            font-family: sans-serif;
            font-size: 12px;
        }
        table.risk-table th, table.risk-table td {
            border: 1px solid #ddd;
            padding: 8px;
            text-align: left;
            vertical-align: top;
            word-wrap: break-word;
            overflow-wrap: break-word;
        }
        table.risk-table th {
            background-color: #f2f2f2;
            font-weight: bold;
            color: #333;
        }
        /* Center numeric likelihood/impact/score */
        table.risk-table td.col-L,
        table.risk-table td.col-I,
        table.risk-table td.col-Score {
            text-align: center;
        }
    </style>
    """

    html_parts = [style, '<table class="risk-table">']

    # Column widths via colgroup
    html_parts.append("<colgroup>")
    for col in column_order:
        width = col_widths.get(col, "auto")
        html_parts.append(f'<col style="width:{width};" />')
    html_parts.append("</colgroup>")

    # Header row
    html_parts.append("<thead><tr>")
    for col in column_order:
        html_parts.append(f"<th>{escape(str(col))}</th>")
    html_parts.append("</tr></thead>")

    # Body rows
    html_parts.append("<tbody>")
    for _, row in table_df.iterrows():
        html_parts.append("<tr>")
        for col in column_order:
            val = row.get(col, "")
            if pd.isna(val):
                val = ""
            cell_text = escape(str(val))
            col_class = ""
            if col in ["L", "I", "Score"]:
                col_class = f" class='col-{col}'"
            html_parts.append(f"<td{col_class}>{cell_text}</td>")
        html_parts.append("</tr>")
    html_parts.append("</tbody></table>")

    return "".join(html_parts)

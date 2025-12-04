"""
Excel Risk Visualization Tool - Main Streamlit Application
"""
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import os
from dotenv import load_dotenv

# Import custom modules
from ingestion import read_multiple_files
from ai_mapping import get_openai_client, map_columns_ai, classify_categories_ai, translate_categorical_data
from data_cleaning import clean_and_standardize, calculate_risk_scores, translate_text_fields, format_final_dataframe
from visualizations import (
    create_likelihood_impact_heatmap,
    create_top_risks_chart,
    create_category_distribution_chart,
    create_owner_workload_chart,
    create_status_breakdown_chart,
    render_html_risk_table,
)
from ai_summary import generate_ai_summary
from export_utils import export_chart_html, export_summary_html, get_download_link_html

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Excel Risk Visualization Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #3498db;
        padding-bottom: 0.5rem;
    }
    .stDataFrame {
        font-size: 0.9rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #3498db;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'column_mapping' not in st.session_state:
    st.session_state.column_mapping = None
if 'ai_summary' not in st.session_state:
    st.session_state.ai_summary = None
if 'charts' not in st.session_state:
    st.session_state.charts = {}
if 'has_existing_categories' not in st.session_state:
    st.session_state.has_existing_categories = False


def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">📊 Excel Risk Visualization Tool</h1>', unsafe_allow_html=True)
    st.markdown("**Ingest, normalize, and visualize risk registers from civil engineering projects**")
    
    # Sidebar
    with st.sidebar:
        st.header("📁 File Upload")
        uploaded_files = st.file_uploader(
            "Upload Excel risk register files",
            type=['xlsx', 'xls'],
            accept_multiple_files=True,
            help="Upload one or multiple Excel files containing 'Risk register' sheets"
        )
        
        st.header("⚙️ Settings")
        use_ai_mapping = st.checkbox(
            "Use AI Column Mapping",
            value=True,
            help="Use GPT-4.1 to automatically map columns",
        )

        # Smart handling of category classification toggle
        if st.session_state.has_existing_categories:
            use_ai_classification = st.checkbox(
                "Use AI Category Classification",
                value=False,
                disabled=True,
                help=(
                    "Existing categories detected in uploaded files; AI classification "
                    "is disabled to avoid overwriting them."
                ),
            )
        else:
            use_ai_classification = st.checkbox(
                "Use AI Category Classification",
                value=True,
                help="Use GPT-4.1 to classify risks into categories",
            )
        
        st.markdown("---")
        # Check if API key is loaded
        api_key = os.getenv('OPENAI_API_KEY')
        if api_key:
            st.success("✅ OpenAI API key loaded from .env file")
        else:
            st.error("❌ OpenAI API key not found. Please check your .env file.")
    
    # Main content area
    if uploaded_files:
        # Process files
        if st.button("🔄 Process Files", type="primary"):
            with st.spinner("Processing files..."):
                process_files(uploaded_files, use_ai_mapping, use_ai_classification)
        
        # Display results if data is processed
        if st.session_state.processed_data is not None and not st.session_state.processed_data.empty:
            display_results()
    else:
        st.info("👆 Please upload one or more Excel files to get started.")
        st.markdown("""
        ### How to use:
        1. Upload Excel files containing a sheet named **"Risk register"**
        2. Click **"Process Files"** to normalize and analyze the data
        3. Review the cleaned data, visualizations, and AI-generated summary
        4. Export charts and summaries as needed
        """)


def process_files(uploaded_files, use_ai_mapping, use_ai_classification):
    """Process uploaded files and generate visualizations."""
    
    # Read files
    with st.spinner("Reading Excel files..."):
        df_list = read_multiple_files(uploaded_files)
    
    if not df_list:
        st.error("No valid data found in uploaded files.")
        return
    
    # Get OpenAI client
    client = get_openai_client()
    if client is None:
        st.error("OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
        return
    
    # Combine dataframes for mapping
    combined_raw = pd.concat(df_list, ignore_index=True)
    
    # AI Column Mapping
    column_mapping = None
    if use_ai_mapping:
        with st.spinner("Mapping columns using AI..."):
            column_mapping = map_columns_ai(combined_raw, client)
            st.session_state.column_mapping = column_mapping
    else:
        # Use fallback mapping
        from ai_mapping import _fallback_column_mapping
        column_mapping = _fallback_column_mapping(list(combined_raw.columns))
        st.session_state.column_mapping = column_mapping
    
    # Standardize and clean data
    with st.spinner("Cleaning and standardizing data..."):
        standardized_df, cleaning_stats = clean_and_standardize(df_list, column_mapping)
        
        # Store cleaning statistics for display
        st.session_state.cleaning_stats = cleaning_stats
    
    # Translate categorical data to English
    if standardized_df is not None and not standardized_df.empty:
        with st.spinner("Translating categorical data to English..."):
            try:
                standardized_df = translate_categorical_data(standardized_df, client)
            except Exception as e:
                st.warning(f"Translation step failed: {str(e)}. Continuing with original values.")

    # Smart Category Detection: determine if existing categories should be preserved
    # FIX: Check that unique categories < 50% of rows to avoid accepting "Title" as category
    has_existing_categories = False
    if standardized_df is not None and not standardized_df.empty and "category" in standardized_df.columns:
        try:
            non_null_ratio = standardized_df["category"].notna().mean()
            # Check that column exists, is not empty, AND has reasonable number of unique categories
            if non_null_ratio > 0.6:
                # Count unique categories - if too many (e.g., 1 per row), reject them
                unique_categories = standardized_df["category"].nunique()
                total_rows = len(standardized_df)
                # Accept only if unique categories < 30% of rows (prevents "Title" column from being accepted)
                # A valid category column must have repeated values. If every row is unique, it's a Title, NOT a Category.
                if unique_categories < total_rows * 0.3:
                    has_existing_categories = True
                else:
                    # Too many unique categories - likely a misidentified column (e.g., "Title")
                    has_existing_categories = False
                    st.warning(
                        f"⚠️ Category column detected but rejected: {unique_categories} unique values for {total_rows} rows "
                        f"(likely misidentified column like 'Title'). Will use AI classification instead."
                    )
            else:
                has_existing_categories = False
        except Exception:
            has_existing_categories = False

    # Persist the flag in session state so the sidebar can disable the toggle on rerun
    st.session_state.has_existing_categories = has_existing_categories

    # AI Category Classification (conditional)
    # FIX: Force re-classification if categories were rejected
    if standardized_df is not None and not standardized_df.empty:
        if has_existing_categories:
            # Preserve existing categories from the file; do not overwrite with AI
            non_null_categories = standardized_df["category"].dropna()
            example_category = (
                non_null_categories.iloc[0] if len(non_null_categories) > 0 else ""
            )
            st.success(
                f"✅ Preserved {non_null_categories.nunique()} existing categories from file "
                f"(e.g., '{example_category}'). AI Classification skipped."
            )
        else:
            # Categories were rejected or missing - FORCE AI classification
            # Override user setting to ensure classification happens
            use_ai_classification = True
            needs_classification = (
                "category" not in standardized_df.columns
                or standardized_df["category"].isna().all()
                or (standardized_df["category"].astype(str).str.strip() == "").all()
            )
            # Force classification if categories were rejected or missing
            if needs_classification or not has_existing_categories:
                with st.spinner("Classifying risks into categories using AI..."):
                    try:
                        category_classifications = classify_categories_ai(
                            standardized_df, client
                        )
                        if (
                            category_classifications is not None
                            and len(category_classifications) == len(standardized_df)
                        ):
                            standardized_df["category"] = (
                                category_classifications.values
                            )
                        elif category_classifications is not None:
                            # Handle length mismatch by aligning indices
                            standardized_df["category"] = (
                                category_classifications.reindex(
                                    standardized_df.index, fill_value="Unknown"
                                )
                            )
                    except Exception as e:
                        st.warning(f"Category classification failed: {str(e)}")
    
    # Calculate risk scores
    standardized_df = calculate_risk_scores(standardized_df)
    
    # Translate text fields (title and description) to English
    if standardized_df is not None and not standardized_df.empty:
        with st.spinner("Translating text fields to English..."):
            try:
                standardized_df = translate_text_fields(standardized_df, client)
            except Exception as e:
                st.warning(f"Text translation failed: {str(e)}. Continuing with original values.")
    
    # Format final DataFrame with exact column order
    standardized_df = format_final_dataframe(standardized_df)
    
    # Update cleaning stats with final row count
    if 'cleaning_stats' in st.session_state:
        st.session_state.cleaning_stats['total_output_rows'] = len(standardized_df)
    
    # Ensure DataFrame is not empty
    if standardized_df.empty:
        st.error("No data remaining after cleaning and standardization.")
        return
    
    # Display transparent cleaning warnings
    display_cleaning_warnings(cleaning_stats)
    
    # Store processed data
    st.session_state.processed_data = standardized_df
    
    # Generate visualizations
    with st.spinner("Generating visualizations..."):
        try:
            st.session_state.charts = {
                'heatmap': create_likelihood_impact_heatmap(standardized_df),
                'top_risks': create_top_risks_chart(standardized_df, top_n=10),
                'category_dist': create_category_distribution_chart(standardized_df),
                'owner_workload': create_owner_workload_chart(standardized_df),
                'status_breakdown': create_status_breakdown_chart(standardized_df)
            }
        except Exception as e:
            st.error(f"Error generating visualizations: {str(e)}")
            st.session_state.charts = {}
    
    # Generate AI summary
    with st.spinner("Generating AI summary..."):
        try:
            if not standardized_df.empty:
                st.session_state.ai_summary = generate_ai_summary(standardized_df, client)
            else:
                st.session_state.ai_summary = None
        except Exception as e:
            st.warning(f"AI summary generation failed: {str(e)}")
            st.session_state.ai_summary = None
    
    st.success(f"✅ Processing complete! Processed {len(standardized_df)} risks from {len(df_list)} file(s).")


def display_cleaning_warnings(cleaning_stats: dict):
    """Display transparent warnings about data cleaning operations."""
    warnings = []
    
    if cleaning_stats.get('duplicates_removed', 0) > 0:
        warnings.append(f"Removed {cleaning_stats['duplicates_removed']} duplicate risk(s).")
    
    if cleaning_stats.get('empty_rows_removed', 0) > 0:
        warnings.append(f"Removed {cleaning_stats['empty_rows_removed']} empty row(s).")
    
    if cleaning_stats.get('files_skipped', 0) > 0:
        warnings.append(f"Skipped {cleaning_stats['files_skipped']} file(s) with no valid data.")
    
    if warnings:
        for warning in warnings:
            st.warning(warning)
    
    # Display summary if significant cleaning occurred
    if cleaning_stats.get('total_input_rows', 0) > 0:
        input_rows = cleaning_stats['total_input_rows']
        output_rows = cleaning_stats.get('total_output_rows', 0)
        if input_rows != output_rows:
            reduction = input_rows - output_rows
            reduction_pct = (reduction / input_rows * 100) if input_rows > 0 else 0
            st.info(f"Data cleaning summary: {input_rows} input rows → {output_rows} output rows ({reduction} removed, {reduction_pct:.1f}%)")


def display_results():
    """Display processed data, visualizations, and summary."""
    
    df = st.session_state.processed_data
    
    if df is None or df.empty:
        st.error("No data to display.")
        return
    
    # Key metrics - compute from cleaned DataFrame only
    st.markdown('<div class="section-header">📈 Key Metrics</div>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_risks = len(df)
        st.metric("Total Risks", total_risks)
    
    with col2:
        if 'risk_score' in df.columns:
            risk_scores = df['risk_score'].dropna()
            if len(risk_scores) > 0:
                avg_score = risk_scores.mean()
                st.metric("Average Risk Score", f"{avg_score:.1f}")
            else:
                st.metric("Average Risk Score", "N/A")
        else:
            st.metric("Average Risk Score", "N/A")
    
    with col3:
        if 'category' in df.columns:
            categories = df['category'].dropna()
            categories = categories[categories.astype(str).str.strip() != '']
            unique_categories = categories.nunique() if len(categories) > 0 else 0
            st.metric("Categories", unique_categories)
        else:
            st.metric("Categories", 0)
    
    with col4:
        if 'owner' in df.columns:
            owners = df['owner'].dropna().astype(str).str.strip()
            # Exclude placeholder/non-real owners
            owners = owners[~owners.str.lower().isin(['', 'unassigned', 'unknown'])]
            unique_owners = owners.nunique() if len(owners) > 0 else 0
            st.metric("Risk Owners", unique_owners)
        else:
            st.metric("Risk Owners", 0)
    
    # Cleaned Data Section
    st.markdown('<div class="section-header">📋 Cleaned Data</div>', unsafe_allow_html=True)
    
    # Display column mapping info
    if st.session_state.column_mapping:
        mapping_list = [
            {"Original Column": orig, "Standardized Column": std}
            for orig, std in st.session_state.column_mapping.items()
            if std is not None
        ]
        if mapping_list:
            with st.expander("View Column Mapping", expanded=False):
                mapping_df = pd.DataFrame(mapping_list)
                try:
                    st.dataframe(mapping_df, use_container_width=True)
                except Exception:
                    # Fallback to table if dataframe fails
                    st.table(mapping_df)
    
    # Filters
    col_filter1, col_filter2, col_filter3, col_filter4 = st.columns(4)
    
    filtered_df = df.copy()
    
    with col_filter1:
        if 'category' in df.columns:
            categories = ['All'] + sorted([c for c in df['category'].dropna().unique() if str(c).strip() != ''])
            selected_category = st.selectbox("Filter by Category", categories)
            if selected_category != 'All':
                filtered_df = filtered_df[filtered_df['category'] == selected_category]
    
    with col_filter2:
        if 'owner' in df.columns:
            owners = ['All'] + sorted([o for o in df['owner'].dropna().unique() if str(o).strip() != ''])
            selected_owner = st.selectbox("Filter by Owner", owners)
            if selected_owner != 'All':
                filtered_df = filtered_df[filtered_df['owner'] == selected_owner]
    
    with col_filter3:
        if 'status' in df.columns:
            statuses = ['All'] + sorted([s for s in df['status'].dropna().unique() if str(s).strip() != ''])
            selected_status = st.selectbox("Filter by Status", statuses)
            if selected_status != 'All':
                filtered_df = filtered_df[filtered_df['status'] == selected_status]
    
    with col_filter4:
        if 'risk_score' in df.columns:
            risk_scores = df['risk_score'].dropna()
            if len(risk_scores) > 0:
                min_score = int(risk_scores.min())
                max_score = int(risk_scores.max())
                # Handle case where min == max (all values are the same)
                if min_score == max_score:
                    # If all scores are the same, just show info and don't filter
                    st.info(f"All risk scores: {min_score}")
                else:
                    score_range = st.slider("Risk Score Range", min_score, max_score, (min_score, max_score))
                    filtered_df = filtered_df[
                        (filtered_df['risk_score'] >= score_range[0]) & 
                        (filtered_df['risk_score'] <= score_range[1])
                    ]
    
    # Prepare data for custom HTML table
    # Restrict to the required columns in the defined order
    display_df = filtered_df.copy()
    required_cols = [
        "id",
        "category",
        "owner",
        "title",
        "description",
        "likelihood",
        "impact",
        "risk_score",
        "mitigation",
    ]
    available_cols = [c for c in required_cols if c in display_df.columns]
    display_df = display_df[available_cols]

    # Rename columns for compact headers
    rename_map = {
        "id": "ID",
        "category": "Category",
        "owner": "Owner",
        "title": "Title",
        "description": "Description",
        "likelihood": "L",
        "impact": "I",
        "risk_score": "Score",
        "mitigation": "Mitigation",
    }
    display_df = display_df.rename(columns=rename_map)

    # Hide Owner if it is empty or only contains None/empty-like values
    if "Owner" in display_df.columns:
        owner_series = display_df["Owner"].dropna()
        owner_series = owner_series[
            owner_series.astype(str)
            .str.strip()
            .str.lower()
            .isin(["", "none", "nan", "unassigned"])
            == False
        ]
        if len(owner_series) == 0:
            display_df = display_df.drop(columns=["Owner"])

    # Display filtered data as custom HTML table
    if not display_df.empty:
        html_table = render_html_risk_table(display_df)
        # Use components.html to ensure HTML (and CSS) render correctly
        components.html(html_table, height=500, scrolling=True)
        st.caption(f"Showing {len(filtered_df)} of {len(df)} risks")
    else:
        st.info("No risks match the selected filters.")
    
    # Download cleaned data
    try:
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Cleaned Data (CSV)",
            data=csv,
            file_name="cleaned_risk_register.csv",
            mime="text/csv"
        )
    except Exception as e:
        st.error(f"Error generating CSV: {str(e)}")
    
    # Visualizations Section
    st.markdown('<div class="section-header">📊 Visualizations</div>', unsafe_allow_html=True)
    
    charts = st.session_state.charts if st.session_state.charts else {}
    
    # Heatmap
    if charts.get('heatmap') is not None:
        try:
            st.plotly_chart(charts['heatmap'], use_container_width=True)
            heatmap_html = export_chart_html(charts['heatmap'])
            st.markdown(get_download_link_html(heatmap_html, "risk_heatmap.html", "📥 Download Heatmap (HTML)"), 
                       unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Error displaying heatmap: {str(e)}")
    else:
        st.info("Heatmap not available (requires likelihood and impact data).")
    
    # Top Risks and Category Distribution side by side
    col1, col2 = st.columns(2)
    
    with col1:
        if charts.get('top_risks') is not None:
            try:
                st.plotly_chart(charts['top_risks'], use_container_width=True)
                top_risks_html = export_chart_html(charts['top_risks'])
                st.markdown(get_download_link_html(top_risks_html, "top_risks.html", "📥 Download Chart (HTML)"), 
                           unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Error displaying top risks chart: {str(e)}")
        else:
            st.info("Top risks chart not available.")
    
    with col2:
        if charts.get('category_dist') is not None:
            try:
                st.plotly_chart(charts['category_dist'], use_container_width=True)
                cat_dist_html = export_chart_html(charts['category_dist'])
                st.markdown(get_download_link_html(cat_dist_html, "category_distribution.html", "📥 Download Chart (HTML)"), 
                           unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Error displaying category chart: {str(e)}")
        else:
            st.info("Category distribution chart not available.")
    
    # Owner Workload and Status Breakdown side by side
    col3, col4 = st.columns(2)
    
    with col3:
        if charts.get('owner_workload') is not None:
            try:
                st.plotly_chart(charts['owner_workload'], use_container_width=True)
                owner_html = export_chart_html(charts['owner_workload'])
                st.markdown(get_download_link_html(owner_html, "owner_workload.html", "📥 Download Chart (HTML)"), 
                           unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Error displaying owner workload chart: {str(e)}")
        else:
            st.info("Owner workload chart not available.")
    
    with col4:
        if charts.get('status_breakdown') is not None:
            try:
                st.plotly_chart(charts['status_breakdown'], use_container_width=True)
                status_html = export_chart_html(charts['status_breakdown'])
                st.markdown(get_download_link_html(status_html, "status_breakdown.html", "📥 Download Chart (HTML)"), 
                           unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Error displaying status chart: {str(e)}")
        else:
            st.info("Status breakdown chart not available.")
    
    # AI Summary Section
    st.markdown('<div class="section-header">🤖 AI Summary</div>', unsafe_allow_html=True)
    
    if st.session_state.ai_summary and st.session_state.ai_summary.strip():
        try:
            # Escape HTML in summary text
            summary_text = st.session_state.ai_summary.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            summary_text = summary_text.replace(chr(10), '<br>')
            
            st.markdown(f"""
            <div style="background-color: #f8f9fa; padding: 1.5rem; border-radius: 5px; border-left: 4px solid #3498db;">
                {summary_text}
            </div>
            """, unsafe_allow_html=True)
            
            # Export summary
            try:
                summary_html = export_summary_html(st.session_state.ai_summary)
                st.markdown(get_download_link_html(summary_html, "risk_summary.html", "📥 Download Summary (HTML)"), 
                           unsafe_allow_html=True)
            except Exception as e:
                st.warning(f"Could not generate summary export: {str(e)}")
        except Exception as e:
            st.error(f"Error displaying AI summary: {str(e)}")
            st.info("AI summary generation encountered an error.")
    else:
        st.info("AI summary not available. Summary generation may have failed or no data was processed.")


if __name__ == "__main__":
    main()


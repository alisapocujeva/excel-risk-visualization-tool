"""
Data cleaning and standardization module.
Enforces exact column order and formatting requirements.
"""
import pandas as pd
from typing import List, Optional
import streamlit as st
from openai import OpenAI
import re


# Final output columns in exact order (excluding deadline, status, _source_file)
FINAL_COLUMNS = [
    'id', 'category', 'owner', 'title', 'description', 
    'likelihood', 'impact', 'risk_score', 'mitigation'
]

# Internal columns needed during processing (will be removed from final output)
INTERNAL_COLUMNS = ['status', 'deadline', '_source_file']


def _fix_empty_likelihood_impact(df: pd.DataFrame, std_df: pd.DataFrame, column_mapping: dict) -> pd.DataFrame:
    """
    Smart fallback: If likelihood or impact columns are empty, search for numeric alternatives.
    Updates column_mapping in place and re-standardizes the dataframe.
    
    Args:
        df: Original DataFrame with original column names
        std_df: Standardized DataFrame
        column_mapping: Current column mapping dictionary (updated in place)
        
    Returns:
        Updated standardized DataFrame
    """
    needs_restandardize = False
    
    # Check likelihood column
    if 'likelihood' in std_df.columns:
        lik_series = std_df['likelihood']
        # Check if all values are NaN or zero
        if lik_series.isna().all() or (pd.to_numeric(lik_series, errors='coerce').fillna(0) == 0).all():
            # Look for alternative columns in original dataframe
            for orig_col in df.columns:
                orig_col_str = str(orig_col).strip()
                # Check if this column has numeric indicators and wasn't already mapped
                if (('[1-5]' in orig_col_str or '(1-5)' in orig_col_str or '(score)' in orig_col_str or 
                     '[score]' in orig_col_str or '(L)' in orig_col_str) and
                    ('sandsynlighed' in orig_col_str.lower() or 'probability' in orig_col_str.lower() or 
                     'likelihood' in orig_col_str.lower())):
                    # Check if this column has numeric data
                    numeric_data = pd.to_numeric(df[orig_col], errors='coerce')
                    if numeric_data.notna().any() and numeric_data.max() <= 5:
                        # Found a good alternative - update mapping
                        # Remove old mapping if exists
                        old_mapped_col = None
                        for k, v in column_mapping.items():
                            if v == 'likelihood':
                                old_mapped_col = k
                                break
                        if old_mapped_col:
                            column_mapping[old_mapped_col] = None
                        column_mapping[orig_col] = 'likelihood'
                        needs_restandardize = True
                        st.info(f"🔄 Swapped empty 'likelihood' column with numeric alternative: '{orig_col}'")
                        break
    
    # Check impact columns (impact_generic, impact_time, impact_cost, etc.)
    impact_targets = ['impact_generic', 'impact_time', 'impact_cost', 'impact_quality', 'impact_reputation', 'impact']
    for target in impact_targets:
        if target in std_df.columns:
            imp_series = std_df[target]
            # Check if all values are NaN or zero
            if imp_series.isna().all() or (pd.to_numeric(imp_series, errors='coerce').fillna(0) == 0).all():
                # Look for alternative columns in original dataframe
                for orig_col in df.columns:
                    orig_col_str = str(orig_col).strip()
                    # Check if this column has numeric indicators
                    if (('[1-5]' in orig_col_str or '(1-5)' in orig_col_str or '(score)' in orig_col_str or 
                         '[score]' in orig_col_str or '(I)' in orig_col_str) and
                        ('konsekvens' in orig_col_str.lower() or 'impact' in orig_col_str.lower() or 
                         'consequence' in orig_col_str.lower())):
                        # Check if this column has numeric data
                        numeric_data = pd.to_numeric(df[orig_col], errors='coerce')
                        if numeric_data.notna().any() and numeric_data.max() <= 5:
                            # Found a good alternative - update mapping
                            # Remove old mapping if exists
                            old_mapped_col = None
                            for k, v in column_mapping.items():
                                if v == target:
                                    old_mapped_col = k
                                    break
                            if old_mapped_col:
                                column_mapping[old_mapped_col] = None
                            column_mapping[orig_col] = target
                            needs_restandardize = True
                            st.info(f"🔄 Swapped empty '{target}' column with numeric alternative: '{orig_col}'")
                            break
    
    # Re-standardize if mapping was updated
    if needs_restandardize:
        std_df = standardize_dataframe(df, column_mapping)
    
    return std_df


def standardize_dataframe(df: pd.DataFrame, column_mapping: dict) -> pd.DataFrame:
    """
    Standardize DataFrame columns based on mapping.
    
    Args:
        df: Original DataFrame
        column_mapping: Dictionary mapping original columns to standardized names
        
    Returns:
        Standardized DataFrame
    """
    standardized = pd.DataFrame(index=df.index)

    # Track whether any source column was mapped to owner
    has_owner_source = any(std_col == "owner" for std_col in column_mapping.values())

    # Map columns
    for orig_col, std_col in column_mapping.items():
        if std_col and orig_col in df.columns:
            # Owner only if we have an explicit owner mapping
            if std_col == "owner" and not has_owner_source:
                continue
            standardized[std_col] = df[orig_col]

    # Ensure all final columns exist (empty if missing)
    for col in FINAL_COLUMNS:
        if col == "owner" and not has_owner_source:
            # Do not create a synthetic owner column when no owner mapping exists
            continue
        if col not in standardized.columns:
            standardized[col] = None
    
    # Keep internal columns temporarily for processing
    for col in INTERNAL_COLUMNS:
        if col in df.columns and col not in standardized.columns:
            standardized[col] = df[col] if col in df.columns else None
    
    # Keep source file temporarily
    if '_source_file' in df.columns:
        standardized['_source_file'] = df['_source_file']
    
    return standardized


def normalize_value(val, scale_max: Optional[float] = None) -> float:
    """
    Normalize qualitative and numeric values to a 1–5 scale.
    
    - 'Høj'/'High'/'Major'/'Meget sandsynligt' -> 5.0
    - 'Middel'/'Medium'/'Significant' -> 3.0
    - 'Lav'/'Low'/'Minor' -> 1.0
    - If numeric and scale_max==4 -> multiply by 1.25 to normalize to 1–5
    - Handles text with digits (e.g., "3 - Middel" -> 3.0, "4 - Meget sandsynligt" -> 4.0)
    - Handles Danish decimal commas (e.g., "2,5" -> 2.5)
    - Else return numeric value or 0.0
    """
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return 0.0
    
    # FIX: Handle Danish formatting explicitly - replace comma with dot early
    s = str(val).strip().replace(',', '.')
    s_lower = s.lower()
    
    # Check for qualitative text first
    if s_lower in ["høj", "hoj", "high", "major", "meget sandsynligt"]:
        return 5.0
    if s_lower in ["middel", "medium", "significant"]:
        return 3.0
    if s_lower in ["lav", "low", "minor"]:
        return 1.0
    
    # FIX: Extract digits from text strings (e.g., "3 - Middel" -> 3.0, "4 - Meget sandsynligt" -> 4.0)
    # Look for numbers at the start of the string or after a dash
    digit_match = re.search(r'^(\d+\.?\d*)|(\d+\.?\d*)\s*-\s*', s)
    if digit_match:
        # Extract the numeric part (first group if at start, second if after dash)
        num_str = digit_match.group(1) or digit_match.group(2)
        if num_str:
            try:
                num = float(num_str)
                if scale_max and scale_max == 4:
                    return num * 1.25
                return num
            except (TypeError, ValueError):
                pass
    
    # Try direct numeric conversion (already has comma replaced with dot)
    try:
        num = float(s)
        if scale_max and scale_max == 4:
            return num * 1.25
        return num
    except (TypeError, ValueError):
        return 0.0


def calculate_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adaptive calculation of risk scores using multiple impact dimensions.
    
    Logic:
    - Identify likelihood column and normalize values to 1–5
    - Identify impact_* columns and normalize each
    - For each row, Final_Impact = MAX of all normalized impact dimensions
    - impact_detail = string summarising individual impact dimensions
    - risk_score = normalized_likelihood * Final_Impact
    - 'impact' column holds Final_Impact (numeric)
    """
    df = df.copy()

    # Identify likelihood column
    if "likelihood" in df.columns:
        lik_series = df["likelihood"]
        # Rough scale detection: max value in numeric representation
        numeric_lik = pd.to_numeric(lik_series, errors="coerce")
        scale_max = None
        if numeric_lik.notna().any():
            max_val = float(numeric_lik.max())
            if max_val <= 4:
                scale_max = 4.0
        df["likelihood"] = lik_series.apply(lambda v: normalize_value(v, scale_max))
    else:
        df["likelihood"] = 0.0

    # Identify impact-related columns
    impact_cols = [
        c
        for c in df.columns
        if c in ["impact_generic", "impact_time", "impact_cost", "impact_quality", "impact_reputation"]
    ]

    # If no dedicated impact columns, fall back to 'impact' if present
    if not impact_cols and "impact" in df.columns:
        impact_cols = ["impact"]

    # Normalize impact columns with sanity check: discard if max > 5 (pre-calculated scores)
    impact_norm_cols = []
    for col in impact_cols:
        series = df[col]
        numeric_imp = pd.to_numeric(series, errors="coerce")
        
        # Sanity check: if max value > 5, assume it's a pre-calculated score and DISCARD it
        if numeric_imp.notna().any():
            max_val = float(numeric_imp.max())
            if max_val > 5.0:
                # This column appears to be a pre-calculated score, skip it
                continue
        
        # Normalize the valid impact column
        scale_max = None
        if numeric_imp.notna().any():
            max_val = float(numeric_imp.max())
            if max_val <= 4:
                scale_max = 4.0
        norm_col = f"__norm_{col}"
        df[norm_col] = series.apply(lambda v: normalize_value(v, scale_max))
        impact_norm_cols.append(norm_col)

    # Compute Final_Impact = MAX(normalize(time), normalize(cost), normalize(quality), ...)
    # and build impact_detail string
    if impact_norm_cols:
        # True_Impact = MAX of all normalized impact dimensions
        df["impact"] = df[impact_norm_cols].max(axis=1)
        
        # Build impact_detail string, e.g., "Time: 4, Cost: 2"
        detail_parts = []
        label_map = {
            "impact_generic": "Generic",
            "impact_time": "Time",
            "impact_cost": "Cost",
            "impact_quality": "Quality",
            "impact_reputation": "Reputation",
            "impact": "Impact",
        }
        # Map back from normalized column names to original impact column names
        for col in impact_cols:
            norm_col = f"__norm_{col}"
            if norm_col in df.columns and norm_col in impact_norm_cols:
                label = label_map.get(col, col)
                detail_parts.append(df[norm_col].apply(lambda v, l=label: f"{l}: {int(v)}" if v not in [0.0, 0, None] else "").replace("", pd.NA))
        if detail_parts:
            # Combine non-null parts per row
            detail_df = pd.concat(detail_parts, axis=1)
            df["impact_detail"] = detail_df.apply(
                lambda row: ", ".join([str(v) for v in row.dropna()]), axis=1
            )
        else:
            df["impact_detail"] = ""
    else:
        df["impact"] = 0.0
        df["impact_detail"] = ""

    # Risk_Score = normalize(likelihood) * True_Impact (Result must be 1-25)
    df["risk_score"] = df["likelihood"] * df["impact"]

    # Clean up helper columns
    for col in list(df.columns):
        if col.startswith("__norm_"):
            df = df.drop(columns=[col])

    # Ensure numeric fields are floats or ints
    for col in ["likelihood", "impact", "risk_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Final safeguard: clamp likelihood and impact to [0,5], and recompute risk_score
    df["likelihood"] = df["likelihood"].clip(lower=0.0, upper=5.0)
    df["impact"] = df["impact"].clip(lower=0.0, upper=5.0)
    df["risk_score"] = (df["likelihood"] * df["impact"]).clip(upper=25.0)
    
    # FIX: Rescue block for zero scores
    # If risk_score is 0.0, try aggressive re-parsing of likelihood and impact
    # This handles cases where values weren't properly converted (e.g., Danish "2,5" or text with digits)
    # Note: This rescue attempts to re-parse values that might have been missed in initial normalization
    zero_score_mask = (df["risk_score"] == 0.0) & (df["likelihood"] == 0.0)
    if zero_score_mask.any():
        # Try to re-parse likelihood values more aggressively
        # Check if there are any internal columns that might contain original data
        # Look for impact_* columns that might have been the source
        for col in df.columns:
            if col.startswith("impact_") and col not in ["impact_generic", "impact_time", "impact_cost", "impact_quality", "impact_reputation"]:
                continue
            if col in ["likelihood", "impact", "risk_score", "impact_detail"] or col.startswith("__norm_"):
                continue
            # Check if this column contains numeric-like data that could be likelihood
            test_series = df.loc[zero_score_mask, col]
            if test_series.notna().any():
                # Try aggressive numeric conversion
                numeric_test = pd.to_numeric(test_series, errors='coerce')
                # Also try with normalize_value which handles Danish commas and text
                parsed_values = test_series.apply(lambda v: normalize_value(v, scale_max=None))
                if parsed_values.notna().any() and parsed_values.max() > 0 and parsed_values.max() <= 5:
                    # Found potential likelihood values - use them
                    df.loc[zero_score_mask, "likelihood"] = parsed_values
                    # Recalculate risk_score
                    df.loc[zero_score_mask, "risk_score"] = (
                        df.loc[zero_score_mask, "likelihood"] * 
                        df.loc[zero_score_mask, "impact"]
                    )
                    st.info(f"🔄 Rescue: Re-parsed {zero_score_mask.sum()} zero likelihood values from column '{col}'")
                    break
    
    # Final clamp after rescue
    df["likelihood"] = df["likelihood"].clip(lower=0.0, upper=5.0)
    df["impact"] = df["impact"].clip(lower=0.0, upper=5.0)
    df["risk_score"] = (df["likelihood"] * df["impact"]).clip(upper=25.0)

    return df


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize a single DataFrame: handle missing values, empty strings, etc.
    
    Args:
        df: DataFrame to normalize
        
    Returns:
        Normalized DataFrame
    """
    df = df.copy()
    
    # Replace empty strings with None
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].replace(['', ' ', 'nan', 'NaN', 'None'], None)
    
    # Handle owner: only fill when at least one non-null value exists.
    if 'owner' in df.columns:
        if df['owner'].notna().any():
            df['owner'] = df['owner'].fillna('Unassigned')
            df['owner'] = df['owner'].replace(['', ' ', 'nan', 'NaN', 'None'], 'Unassigned')
    
    # Handle ID: clean up ID values (remove prefixes, ensure clean display)
    # If ID column is missing or all empty, generate sequential IDs (1, 2, 3, ...)
    if 'id' not in df.columns:
        # Create ID column with sequential numbers
        df['id'] = [str(i) for i in range(1, len(df) + 1)]
    else:
        df['id'] = df['id'].astype(str).str.strip()
        # Remove common prefixes like "RISK-", "R-", etc.
        df['id'] = df['id'].str.replace(r'^(RISK-|R-|Risk-|risk-)', '', regex=True)
        df['id'] = df['id'].str.strip()
        
        # Check if all IDs are empty/None/NaN - if so, generate sequential IDs
        id_is_empty = df['id'].isna() | (df['id'].astype(str).str.strip() == '') | (df['id'].astype(str).str.strip().isin(['nan', 'NaN', 'None', '']))
        if id_is_empty.all():
            # All IDs are empty, generate sequential IDs
            df['id'] = [str(i) for i in range(1, len(df) + 1)]
        elif id_is_empty.any():
            # Some IDs are empty, fill them with sequential numbers starting from max existing ID + 1
            # First, convert non-empty IDs to numeric to find max
            numeric_ids = pd.to_numeric(df['id'], errors='coerce')
            max_id = 0
            if numeric_ids.notna().any():
                max_id = int(numeric_ids.max())
            
            # Fill empty IDs with sequential numbers
            empty_mask = id_is_empty
            start_num = max_id + 1
            num_empty = empty_mask.sum()
            df.loc[empty_mask, 'id'] = [str(i) for i in range(start_num, start_num + num_empty)]
    
    # Remove fully empty rows
    df = df.dropna(how='all')
    
    return df


def translate_text_fields(df: pd.DataFrame, client: OpenAI) -> pd.DataFrame:
    """
    Translate key text columns from Danish/other languages to English.
    Currently translates: title and description, with optional mitigation.
    To avoid timeouts, only the first 50 rows are used to build the translation dictionary
    for each column, and translations are then applied across the full column.
    """
    if df is None or df.empty:
        return df
    
    df_translated = df.copy()
    
    # Columns to translate for report text
    text_columns = ['title', 'description', 'mitigation']
    
    for col in text_columns:
        if col not in df_translated.columns:
            continue
        
        # Use only first 50 rows to build dictionary (optimization)
        non_null_values = df_translated[col].head(50).dropna()
        if len(non_null_values) == 0:
            continue
        
        unique_values = [str(v).strip() for v in non_null_values.unique() if str(v).strip()]
        if not unique_values:
            continue
        
        batch_size = 30
        translation_dict = {}
        
        for i in range(0, len(unique_values), batch_size):
            batch = unique_values[i:i+batch_size]
            
            try:
                prompt = f"""Translate the following {col} values from Danish (or other languages) to English. 
Return ONLY a JSON object mapping original values to English translations.

Values to translate: {batch}

Rules:
1. Translate to clear, professional English
2. Preserve technical terms and proper nouns
3. Keep the meaning and context intact
4. If a value is already in English, return it unchanged
5. For titles: keep concise, professional risk titles
6. For descriptions: translate fully but maintain technical accuracy

Return format: {{"original_value1": "English translation1", "original_value2": "English translation2", ...}}

Example: {{"Risiko ved konstruktion": "Construction risk", "Beskrivelse af risiko": "Risk description"}}"""

                from ai_mapping import OPENAI_MODEL
                response = client.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a translation expert specializing in technical and risk management terminology. Return only valid JSON with English translations."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,
                    response_format={"type": "json_object"}
                )
                
                import json
                batch_dict = json.loads(response.choices[0].message.content)
                translation_dict.update(batch_dict)
            
            except Exception as e:
                st.warning(f"Translation failed for batch {i//batch_size + 1} of column '{col}': {str(e)}")
                continue
        
        # Apply translations to the full column
        if translation_dict:
            df_translated[col] = df_translated[col].replace(translation_dict)
    
    return df_translated


def format_final_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Format final DataFrame with exact column order and remove unwanted columns.
    
    Args:
        df: DataFrame to format
        
    Returns:
        Formatted DataFrame with exact column order
    """
    df = df.copy()
    
    # Remove internal columns and unwanted metadata
    columns_to_remove = ['deadline', '_source_file', 'status']
    
    for col in columns_to_remove:
        if col in df.columns:
            df = df.drop(columns=[col])
    
    # Ensure all final columns exist
    for col in FINAL_COLUMNS + ['impact_detail']:
        if col not in df.columns:
            df[col] = None
    
    # Reorder columns to exact sequence (with impact_detail at the end)
    final_cols = [
        'id',
        'category',
        'owner',
        'title',
        'description',
        'likelihood',
        'impact',
        'risk_score',
        'mitigation',
        'impact_detail',
    ]
    df = df[final_cols]
    
    # Reset index to use id as identifier (don't show pandas index)
    if 'id' in df.columns:
        # Ensure id is clean
        df['id'] = df['id'].astype(str).str.strip()
        # Set id as index temporarily for display, but we'll reset it
        df = df.reset_index(drop=True)
    
    return df


def clean_and_standardize(df_list: List[pd.DataFrame], column_mapping: dict, 
                         category_classifications: Optional[pd.Series] = None) -> tuple:
    """
    Clean and standardize multiple DataFrames, then combine them.
    Returns DataFrame with exact column order and formatting.
    
    Args:
        df_list: List of DataFrames (one per file)
        column_mapping: Column mapping dictionary
        category_classifications: Optional Series with category classifications
        
    Returns:
        Tuple of (cleaned DataFrame with exact formatting, cleaning statistics dict)
    """
    standardized_dfs = []
    cleaning_stats = {
        'duplicates_removed': 0,
        'empty_rows_removed': 0,
        'total_input_rows': 0,
        'total_output_rows': 0,
        'files_processed': 0,
        'files_skipped': 0
    }
    
    for idx, df in enumerate(df_list):
        if df is None or df.empty:
            cleaning_stats['files_skipped'] += 1
            continue
        
        initial_rows = len(df)
        cleaning_stats['total_input_rows'] += initial_rows
            
        try:
            # Standardize columns
            std_df = standardize_dataframe(df, column_mapping)
            
            if std_df.empty:
                cleaning_stats['files_skipped'] += 1
                continue
            
            # FIX: Smart fallback - check if likelihood/impact are empty and swap with numeric alternatives
            std_df = _fix_empty_likelihood_impact(df, std_df, column_mapping)
            
            # Normalize data
            std_df = normalize_dataframe(std_df)
            
            # Track empty rows removed
            rows_before_empty_removal = len(std_df)
            std_df = std_df.dropna(how='all')
            empty_removed = rows_before_empty_removal - len(std_df)
            cleaning_stats['empty_rows_removed'] += empty_removed
            
            # Calculate risk scores
            std_df = calculate_risk_scores(std_df)
            
            if not std_df.empty:
                standardized_dfs.append(std_df)
                cleaning_stats['files_processed'] += 1
        except Exception as e:
            st.warning(f"Error processing dataframe {idx + 1}: {str(e)}")
            cleaning_stats['files_skipped'] += 1
            continue
    
    # Combine all DataFrames
    if standardized_dfs:
        try:
            combined = pd.concat(standardized_dfs, ignore_index=True)
            rows_before_dedup = len(combined)
            
            # Remove duplicates based on key fields
            if 'id' in combined.columns and 'title' in combined.columns:
                combined = combined.drop_duplicates(subset=['id', 'title'], keep='first')
            else:
                combined = combined.drop_duplicates(keep='first')
            
            duplicates_removed = rows_before_dedup - len(combined)
            cleaning_stats['duplicates_removed'] = duplicates_removed
            
            # Apply category classifications if provided
            if category_classifications is not None:
                if len(category_classifications) == len(combined):
                    combined['category'] = category_classifications.values
                else:
                    combined['category'] = category_classifications.reindex(combined.index, fill_value='Unknown')
            
            # Final normalization
            rows_before_final = len(combined)
            combined = normalize_dataframe(combined)
            final_empty_removed = rows_before_final - len(combined)
            cleaning_stats['empty_rows_removed'] += final_empty_removed
            
            # Format final DataFrame with exact column order
            combined = format_final_dataframe(combined)
            
            cleaning_stats['total_output_rows'] = len(combined)
            
            # Data loss warning: if >80% of rows are lost, display warning
            if cleaning_stats['total_input_rows'] > 0:
                loss_ratio = cleaning_stats['total_output_rows'] / cleaning_stats['total_input_rows']
                if loss_ratio < 0.2:  # Less than 20% retained (i.e., >80% lost)
                    st.warning(
                        f"⚠️ **High data loss detected!** "
                        f"Input: {cleaning_stats['total_input_rows']} rows, "
                        f"Output: {cleaning_stats['total_output_rows']} rows "
                        f"({loss_ratio*100:.1f}% retained). "
                        f"Please check if the correct header row was detected."
                    )
            
            return combined, cleaning_stats
        except Exception as e:
            st.error(f"Error combining dataframes: {str(e)}")
            return pd.DataFrame(columns=FINAL_COLUMNS), cleaning_stats
    else:
        return pd.DataFrame(columns=FINAL_COLUMNS), cleaning_stats

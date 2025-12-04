"""
Excel file ingestion module.
Handles reading Excel files and detecting header rows.
Reads files directly in memory without temporary files.
"""
import pandas as pd
from typing import Optional
import streamlit as st
from io import BytesIO


def detect_header_row(df: pd.DataFrame) -> int:
    """
    Detect the header row using a score-based approach that looks for risk register keywords.
    
    Args:
        df: Raw DataFrame from Excel
        
    Returns:
        Index of the header row (0-based)
    """
    # Keywords that indicate a header row in risk registers
    header_keywords = [
        'id', 'no.', 'risk', 'title', 'description', 'category', 
        'probability', 'likelihood', 'impact', 'consequence', 
        'owner', 'mitigation', 'status'
    ]
    
    # Only check first 20 rows to avoid processing too much data
    max_rows_to_check = min(20, len(df))
    
    best_score = 0
    best_idx = 0
    
    for idx in range(max_rows_to_check):
        row = df.iloc[idx]
        score = 0
        
        # Check each cell in the row
        for cell_value in row:
            if pd.notna(cell_value):
                # Normalize: convert to lowercase and strip newlines
                cell_text = str(cell_value).lower().replace('\n', ' ').strip()
                
                # Check if any keyword matches (as substring)
                for keyword in header_keywords:
                    if keyword in cell_text:
                        score += 1
                        break  # Only count once per cell
        
        # Track the row with the highest score
        if score > best_score:
            best_score = score
            best_idx = idx
    
    # Fallback: if all scores are 0, use first row with >3 non-empty cells
    if best_score == 0:
        for idx in range(len(df)):
            non_empty_count = df.iloc[idx].notna().sum()
            if non_empty_count >= 3:
                return idx
        return 0  # Ultimate fallback to first row
    
    return best_idx


def read_risk_register_from_bytes(file_bytes: bytes, filename: str) -> Optional[pd.DataFrame]:
    """
    Read the 'Risk register' sheet from Excel file bytes in memory.
    
    Args:
        file_bytes: Excel file content as bytes
        filename: Original filename for error messages
        
    Returns:
        DataFrame with detected header, or None if error
    """
    try:
        # Read Excel file from bytes
        excel_file = pd.ExcelFile(BytesIO(file_bytes), engine='openpyxl')
        sheet_names = excel_file.sheet_names
        
        # Robust sheet selection: look for sheets containing "risk" AND "register" (case-insensitive)
        target_sheet = None
        for sheet in sheet_names:
            sheet_lower = sheet.lower().strip()
            # Primary target: contains both "risk" and "register"
            if "risk" in sheet_lower and "register" in sheet_lower:
                target_sheet = sheet
                break
        
        # Backup target: Danish "Risikoregister"
        if target_sheet is None:
            for sheet in sheet_names:
                if "risikoregister" in sheet.lower().strip():
                    target_sheet = sheet
                    break
        
        # Strict fallback: only use first sheet if absolutely no match found
        if target_sheet is None:
            if sheet_names:
                target_sheet = sheet_names[0]
                st.warning(f"⚠️ No sheet matching 'Risk Register' or 'Risikoregister' found in {filename}. Using fallback sheet '{target_sheet}'. Available sheets: {', '.join(sheet_names)}")
            else:
                st.error(f"No sheets found in {filename}")
                excel_file.close()
                return None
        
        # Read the sheet without header first to detect header row
        df_raw = pd.read_excel(BytesIO(file_bytes), sheet_name=target_sheet, header=None, engine='openpyxl')
        
        if df_raw.empty:
            st.warning(f"Sheet '{target_sheet}' is empty in {filename}")
            excel_file.close()
            return None
        
        # Detect header row
        header_idx = detect_header_row(df_raw)
        
        # Read once with proper header
        df = pd.read_excel(BytesIO(file_bytes), sheet_name=target_sheet, header=header_idx, engine='openpyxl')
        
        # Close ExcelFile
        excel_file.close()
        
        # FIX: Header Flattening - Fix the "Alt+Enter" bug (CRITICAL)
        # 1. Flatten headers (replace newlines with spaces)
        df.columns = df.columns.astype(str).str.replace(r'\n', ' ', regex=True)
        # 2. Trim whitespace
        df.columns = df.columns.str.strip()
        # 3. Deduplicate: If duplicate columns exist, rename the second one with suffix
        seen = {}
        new_columns = []
        for col in df.columns:
            if col in seen:
                seen[col] += 1
                new_columns.append(f"{col}_{seen[col]}")
            else:
                seen[col] = 0
                new_columns.append(col)
        df.columns = new_columns
        
        # Remove completely empty rows and columns
        df = df.dropna(how='all').dropna(axis=1, how='all')
        
        if df.empty:
            st.warning(f"No data found after cleaning in {filename}")
            return None
        
        return df
        
    except Exception as e:
        st.error(f"Error reading file {filename}: {str(e)}")
        return None


def read_multiple_files(uploaded_files: list) -> list:
    """
    Read multiple Excel files directly from memory and return list of DataFrames.
    
    Args:
        uploaded_files: List of uploaded file objects from Streamlit
        
    Returns:
        List of DataFrames, one per file
    """
    dataframes = []
    
    for uploaded_file in uploaded_files:
        try:
            # Read file directly from memory
            file_bytes = uploaded_file.getvalue()
            df = read_risk_register_from_bytes(file_bytes, uploaded_file.name)
            
            if df is not None and not df.empty:
                # Add source file name
                df['_source_file'] = uploaded_file.name
                dataframes.append(df)
        except Exception as e:
            st.error(f"Error processing file {uploaded_file.name}: {str(e)}")
            continue
    
    return dataframes

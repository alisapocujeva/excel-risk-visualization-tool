"""
AI-powered column mapping and category classification module.
Uses GPT-4.1 (or gpt-4o) to standardize columns and classify risks.
"""
import os
from openai import OpenAI
from typing import Dict, List, Optional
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


def map_columns_ai(df: pd.DataFrame, client: OpenAI) -> Dict[str, str]:
    """
    Map arbitrary column names to standardized schema using GPT-4.1.
    
    Args:
        df: DataFrame with original columns
        client: OpenAI client
        
    Returns:
        Dictionary mapping original column names to standardized names
    """
    original_columns = [str(col) for col in df.columns]  # Ensure all are strings
    
    if not original_columns:
        st.warning("No columns found in DataFrame")
        return {}
    
    # Extended schema to support multiple impact dimensions
    standard_schema = [
        "id",
        "title",
        "description",
        "category",
        "likelihood",
        "impact_generic",
        "impact_time",
        "impact_cost",
        "impact_quality",
        "impact_reputation",
        "risk_score",
        "mitigation",
        "owner",
        "status",
        "deadline",
    ]
    
    # Create prompt for column mapping
    prompt = f"""You are a strict Data Mapper for Civil Engineering. Map the following Excel column names to the standardized risk register JSON schema.

Original columns: {original_columns}

Standardized schema: {standard_schema}

You must handle Danish and English column names and map them STRICTLY as follows:

- \"Sandsynlighed\", \"Probability\" → \"likelihood\"
- \"Konsekvens\", \"Impact\" → \"impact_generic\"
- \"Tid\", \"Tidsplan\", \"Schedule\" → \"impact_time\"
- \"Økonomi\", \"Budget\", \"Pris\" → \"impact_cost\"
- \"Kvalitet\", \"Quality\" → \"impact_quality\"
- \"Omdømme\", \"Reputation\" → \"impact_reputation\"
- \"Risiko\", \"Emne\", \"Navn\" → \"title\"
- \"Beskrivelse\" → \"description\"
- \"Ejer\", \"Ansvarlig\", \"Risk Owner\", \"Owner\", \"Manager\" → \"owner\"
- \"Handling\", \"Tiltag\" → \"mitigation\"
- \"Kategori\", \"Gruppering\", \"Grouping\", \"Groups\", \"Category\" → \"category\"

UNBREAKABLE RULES (MUST FOLLOW):

1. **TITLE RULE (UNBREAKABLE):** If you see 'Navn', 'Emne', 'Risk Title', or 'Title', YOU MUST MAP IT TO 'title'. 
   - DO NOT map 'Navn' to 'category'. 
   - DO NOT map 'Title' to 'category'.
   - 'Navn' and 'Title' are ALWAYS risk titles, never categories.

2. **TIE-BREAKER RULE FOR DUPLICATE COLUMNS (CRITICAL):** You will see duplicate columns like 'Konsekvens' (Text) and 'Konsekvens [1-5]' (Numeric).
   - **RULE:** You MUST map the column with bracketed numbers `[1-5]`, `(1-5)`, `(score)` to 'likelihood' and 'impact'.
   - **IGNORE** the clean text column 'Konsekvens' if a numeric version exists.
   - **Example:** If you see both 'Konsekvens' and 'Konsekvens [1-5]', map ONLY 'Konsekvens [1-5]' to 'impact_generic' and set 'Konsekvens' to null.
   - **Example:** If you see both 'Sandsynlighed' and 'Sandsynlighed [1-5]', map ONLY 'Sandsynlighed [1-5]' to 'likelihood' and set 'Sandsynlighed' to null.

3. **NUMERIC PRIORITY RULE (UNBREAKABLE):** If you see two similar columns, e.g., 'Sandsynlighed' and 'Sandsynlighed [1-5]', YOU MUST MAP the one with '[1-5]', '(score)', or numbers to 'likelihood'/'impact'. 
   - The other one (without brackets) is likely a text description or empty column.
   - **Example:** 'Sandsynlighed [1-5]' → 'likelihood', 'Sandsynlighed' (text/empty) → ignore or null.

4. **IMPACT RULE (WILDCARD):** Treat ANY column starting with 'Impact' or 'Konsekvens' (including variations like 'Impact (...)', 'Impact (score)', 'Konsekvens [1-5]', 'Konsekvens (score)') as a valid impact column. 
   - Map it to 'impact_generic' unless it specifically says Time/Cost/Quality/Reputation.
   - **Examples:** 'Impact', 'Impact (score)', 'Konsekvens', 'Konsekvens [1-5]', 'Konsekvens (1-5)' → all map to 'impact_generic'.
   - **Exception:** 'Impact Time', 'Konsekvens Tid', 'Impact Cost', 'Konsekvens Økonomi' → map to specific impact dimensions (impact_time, impact_cost, etc.).

5. **OWNER Rule (STRICT):** ONLY map to 'owner' if the header is explicitly one of: 'Ejer', 'Ansvarlig', 'Risk Owner', 'Owner', 'Manager'. 
   - DO NOT map 'Delprojekt' (Sub-project), 'Fase' (Phase), 'Projektfase' (Project Phase), 'Projekt' (Project), 'Afdeling' (Department), or any grouping/project name columns to 'owner'.
   - If you see 'Delprojekt', 'Fase', 'Project', or similar, map 'owner' to null. Do NOT guess.

6. Use STRICT matching only. If a column does not have a CLEAR, OBVIOUS match to a standardized field, you MUST return null. Do NOT guess or force mappings.

7. A single source column may map to at most one target field.

8. For 'status' – ONLY map if the column name explicitly contains \"status\", \"state\", \"tilstand\". Do NOT infer status from other columns.

9. For impact_* fields, prefer mapping to the most specific matching impact dimension (time, cost, quality, reputation). Use \"impact_generic\" only when the impact does not clearly belong to a specific dimension.

10. If you are unsure, return null – it is better to miss a mapping than to guess incorrectly.

Return ONLY a JSON object mapping original column names to standardized names. Use null for columns that don't have a clear match. 
Format: {{\"original_col1\": \"standardized_col1\", \"original_col2\": null, ...}}

Example: {{\"Risk ID\": \"id\", \"Risiko\": \"title\", \"Beskrivelse\": \"description\", \"Sandsynlighed\": \"likelihood\", \"Konsekvens\": \"impact_generic\", \"Tid\": \"impact_time\", \"Økonomi\": \"impact_cost\", \"Uklar kolonne\": null}}"""

    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict data mapper for civil engineering risk registers. "
                        "Map columns to the provided JSON schema using the given Danish/English hints. "
                        "If a column does not clearly match a schema field, return null. "
                        "Never infer 'status' unless the source column explicitly contains status terms. "
                        "Return only valid JSON."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        
        import json
        mapping = json.loads(response.choices[0].message.content)

        # Validate mapping - ensure all original columns are mapped
        for col in original_columns:
            if col not in mapping:
                mapping[col] = None

        # Post-process mapping to enforce deterministic owner and impact behavior
        owner_keywords = ["ejer", "ansvar", "owner", "manager", "risikoejer"]

        cleaned_mapping = {}
        for orig, std_col in mapping.items():
            std = std_col
            orig_str = str(orig) if orig is not None else ""
            orig_lower = orig_str.lower()

            # Treat leading-space columns with a stripped twin as pre-calculated scores
            if isinstance(orig, str) and orig_str.startswith(" "):
                stripped = orig_str.strip()
                if stripped in [str(c) for c in df.columns]:
                    # Force ignore this column (score-like)
                    cleaned_mapping[orig] = None
                    continue

            # Strict owner handling: only accept if column name clearly references owner
            if std == "owner":
                if not any(keyword in orig_lower for keyword in owner_keywords):
                    cleaned_mapping[orig] = None
                    continue

            cleaned_mapping[orig] = std

        return cleaned_mapping
        
    except Exception as e:
        st.warning(f"AI column mapping failed: {str(e)}. Using fallback mapping.")
        return _fallback_column_mapping(original_columns)


def _fallback_column_mapping(columns: List[str]) -> Dict[str, str]:
    """Fallback column mapping using keyword matching."""
    mapping = {}
    keywords = {
        'id': ['id', 'risk id', 'number', 'nr'],
        'title': ['title', 'name', 'risk name', 'risk title'],
        'description': ['description', 'desc', 'details', 'beskrivelse'],
        'category': ['category', 'type', 'kategori'],
        'likelihood': ['likelihood', 'probability', 'prob', 'sandsynlighed'],
        'impact': ['impact', 'consequence', 'severity', 'konsekvens'],
        'risk_score': ['risk_score', 'risk score', 'score', 'niveau'],
        'mitigation': ['mitigation', 'actions', 'measures', 'handling'],
        # Owner mapping is stricter to avoid phantom owners
        'owner': ['ejer', 'ansvar', 'owner', 'manager', 'risikoejer'],
        'status': ['status', 'state', 'status'],
        'deadline': ['deadline', 'due date', 'target', 'deadline']
    }
    
    owner_keywords = ['ejer', 'ansvar', 'owner', 'manager', 'risikoejer']

    for col in columns:
        col_str = str(col)
        col_lower = col_str.lower()

        mapped = False
        for std_col, keywords_list in keywords.items():
            if std_col == 'owner':
                # Strict owner handling: only map when clear owner keywords present
                if any(k in col_lower for k in owner_keywords):
                    mapping[col] = 'owner'
                    mapped = True
                    break
                else:
                    continue

            if any(keyword in col_lower for keyword in keywords_list):
                mapping[col] = std_col
                mapped = True
                break

        if not mapped:
            mapping[col] = None
    
    return mapping


def translate_categorical_data(df: pd.DataFrame, client: OpenAI) -> pd.DataFrame:
    """
    Translate categorical data (status, category, owner, etc.) from Danish/other languages to English.
    Uses OpenAI API to generate translation dictionaries and applies them to the DataFrame.
    
    Args:
        df: Standardized DataFrame
        client: OpenAI client
        
    Returns:
        DataFrame with translated categorical values
    """
    if df is None or df.empty:
        return df
    
    df_translated = df.copy()
    
    # Columns that typically contain categorical data that should be translated
    categorical_columns = ['status', 'category', 'owner']
    
    # Common English terms that don't need translation
    english_status_terms = ['active', 'closed', 'open', 'pending', 'completed', 'in progress', 
                           'resolved', 'mitigated', 'accepted', 'transferred', 'unknown']
    english_category_terms = ['design', 'construction', 'execution', 'contractual', 'stakeholders',
                              'authorities', 'permits', 'interfaces', 'ground conditions', 'safety',
                              'environment', 'schedule', 'cost', 'execution/construction']
    english_common_terms = ['unknown', 'unassigned', 'n/a', 'none', 'na', 'tbd', 'tba']
    
    for col in categorical_columns:
        if col not in df_translated.columns:
            continue
        
        # Get unique non-null values
        unique_values = df_translated[col].dropna().unique()
        unique_values = [str(v).strip() for v in unique_values 
                        if str(v).strip() not in ['', 'nan', 'None', 'NaN']]
        
        if not unique_values:
            continue
        
        # Filter out values that are already in English
        values_to_translate = []
        for val in unique_values:
            val_lower = val.lower()
            # Skip if already common English terms
            if (val_lower in english_common_terms or 
                (col == 'status' and val_lower in english_status_terms) or
                (col == 'category' and any(term in val_lower for term in english_category_terms))):
                continue
            # Skip if value looks like it's already in English (contains only ASCII, common words)
            # This is a simple heuristic - if it contains only English-like characters and common words
            if col == 'owner' and val.replace(' ', '').replace('-', '').replace('.', '').isalnum():
                # Owner names might be in any language, but if they look like names, we can skip
                # Actually, let's translate owner names too if they're in Danish
                pass
            values_to_translate.append(val)
        
        if not values_to_translate:
            continue
        
        try:
            # Create translation prompt with context about the column type
            column_context = {
                'status': 'status values (e.g., Active, Closed, Pending)',
                'category': 'risk categories (e.g., Design, Safety, Environment)',
                'owner': 'risk owner names or roles'
            }.get(col, 'categorical values')
            
            prompt = f"""Translate the following {column_context} from Danish (or other languages) to English. 
Return ONLY a JSON object mapping original values to English translations.

Values to translate: {values_to_translate}

Rules:
1. Translate to clear, professional English
2. Use standard risk management terminology
3. Keep translations concise (1-3 words)
4. For status values, use standard terms: Active, Closed, Open, Pending, Completed, In Progress, Resolved, Mitigated, Accepted, Transferred, Unknown
5. For categories, use standard terms: Design, Execution/Construction, Contractual, Stakeholders, Authorities/Permits, Interfaces, Ground conditions, Safety, Environment, Schedule, Cost
6. For owners, translate role names but preserve person names as-is if they appear to be names
7. If a value is already in English, return it unchanged

Return format: {{"original_value1": "English translation1", "original_value2": "English translation2", ...}}

Example: {{"Aktiv": "Active", "Lukket": "Closed", "Ejer": "Owner", "Kategori": "Category", "Sikkerhed": "Safety"}}"""

            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "You are a translation expert specializing in risk management terminology. Return only valid JSON with English translations."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            
            import json
            translation_dict = json.loads(response.choices[0].message.content)
            
            # Apply translations to the DataFrame
            if translation_dict:
                # Direct replacement
                df_translated[col] = df_translated[col].replace(translation_dict)
                
                # Also handle case-insensitive matching for common variations
                for orig, translated in translation_dict.items():
                    # Case-insensitive replacement for exact matches
                    mask = df_translated[col].astype(str).str.strip().str.lower() == orig.lower()
                    df_translated.loc[mask, col] = translated
        
        except Exception as e:
            st.warning(f"Translation failed for column '{col}': {str(e)}. Keeping original values.")
            continue
    
    return df_translated


def classify_categories_ai(df: pd.DataFrame, client: OpenAI) -> pd.Series:
    """
    Classify risks into categories using GPT-4.1 based on description and consequence.
    
    Args:
        df: DataFrame with standardized columns
        client: OpenAI client
        
    Returns:
        Series with category classifications
    """
    categories = [
        "Design", "Execution/Construction", "Contractual", "Stakeholders",
        "Authorities/Permits", "Interfaces", "Ground conditions", "Safety",
        "Environment", "Schedule", "Cost"
    ]
    
    # Get description and any consequence/impact text
    description_col = None
    for col in ['description', 'title', 'mitigation']:
        if col in df.columns:
            description_col = col
            break
    
    if description_col is None:
        return pd.Series([None] * len(df))
    
    # Prepare data for classification
    descriptions = df[description_col].fillna('').astype(str).tolist()
    
    # Batch process for efficiency
    batch_size = 20
    classifications = []
    
    for i in range(0, len(descriptions), batch_size):
        batch = descriptions[i:i+batch_size]
        
        prompt = f"""Classify each risk description into exactly ONE category from this controlled taxonomy:
{categories}

Risk descriptions:
{chr(10).join([f"{idx+1}. {desc}" for idx, desc in enumerate(batch)])}

Return ONLY a JSON object with indices as keys and category names as values.
Format: {{"1": "CategoryName", "2": "CategoryName", ...}}

Each risk must be assigned to exactly one category. Choose the most appropriate category based on the description."""

        try:
            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "You are a risk classification expert. Return only valid JSON with exactly one category per risk."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            
            import json
            batch_results = json.loads(response.choices[0].message.content)
            
            # Map results back to original indices
            for j, desc in enumerate(batch):
                key = str(j + 1)
                classifications.append(batch_results.get(key, categories[0]))
                
        except Exception as e:
            st.warning(f"AI classification failed for batch {i//batch_size + 1}: {str(e)}")
            # Fallback: assign first category
            classifications.extend([categories[0]] * len(batch))
    
    return pd.Series(classifications, index=df.index)


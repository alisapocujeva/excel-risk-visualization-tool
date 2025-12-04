# Excel Risk Visualization Tool

A Streamlit application that ingests Excel risk registers from civil engineering projects, normalizes them, and produces heatmaps, charts, and AI-generated summaries.

## Features

- **Multi-file Upload**: Upload one or multiple Excel files
- **Smart Column Mapping**: AI-powered column mapping using GPT-4o
- **Data Normalization**: Automatic standardization of risk data
- **Visualizations**: 
  - Likelihood × Impact heatmap
  - Top 10 risks table
  - Category distribution
  - Owner workload
  - Status breakdown
- **AI Summary**: GPT-4o generated executive summary
- **Translation**: Automatic translation of Danish/English content to English

## Setup

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file with your OpenAI API key:
   ```
   OPENAI_API_KEY=your_api_key_here
   ```
4. Run the app:
   ```bash
   streamlit run app.py
   ```

## Deployment

This app is configured for Streamlit Community Cloud deployment.

## Requirements

- Python 3.8+
- OpenAI API key
- See `requirements.txt` for full dependency list


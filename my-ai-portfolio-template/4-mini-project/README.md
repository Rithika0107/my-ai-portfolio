# Library Catalogue Search Assistant

An interactive Streamlit application to query and search a college-library book catalogue using natural language query extraction powered by LLMs (Groq API fallback to local processing).

## Features
- Natural language search query parsing.
- Clean, structured dashboard with tables and availability highlights.
- Automated test coverage for data pipeline and local parser fallback robustness.

## Quick Start
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set up environment variables:
   Copy `.env.example` to `.env` and fill in your `GROQ_API_KEY`.
3. Run the application:
   ```bash
   streamlit run app.py
   ```

import os
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(page_title="Library Catalogue Assistant", page_icon="📚", layout="wide")
REQUIRED_COLUMNS = ["book_id", "title", "author", "subject", "level", "copies_available", "shelf"]
LEVELS = ["Beginner", "Intermediate", "Advanced"]
DEFAULT_CSV = Path(__file__).parent / "data" / "library_catalogue.csv"

st.title("📚 Library Catalogue Search Assistant")
st.caption("Find college-library books using natural-language requests.")

def clean_catalogue(df):
    """Validate and clean the library catalogue without changing valid records."""

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    df = df[REQUIRED_COLUMNS].copy()

    if df.empty:
        raise ValueError("The uploaded catalogue is empty.")

    text_columns = [
        "book_id", "title", "author",
        "subject", "level", "shelf"
    ]

    for col in text_columns:
        empty = df[col].isna() | df[col].astype(str).str.strip().eq("")
        if empty.any():
            raise ValueError(f"{col} must not contain empty values.")

        df[col] = df[col].astype(str).str.strip()

    copies = pd.to_numeric(df["copies_available"], errors="coerce")

    if copies.isna().any():
        raise ValueError("copies_available must contain valid numbers.")

    if (copies < 0).any():
        raise ValueError("copies_available must be non-negative.")

    if not copies.map(lambda value: float(value).is_integer()).all():
        raise ValueError("copies_available must contain whole numbers.")

    df["copies_available"] = copies.astype(int)

    df["level"] = df["level"].str.title()

    if not df["level"].isin(LEVELS).all():
        raise ValueError(
            "level must be Beginner, Intermediate, or Advanced."
        )

    if df["book_id"].duplicated().any():
        raise ValueError("book_id values must be unique.")

    return df



def local_parse_fallback(request, catalogue):
    """Safe fallback when the Groq API is unavailable; does not invent catalogue facts."""
    q = request.lower()
    subjects = catalogue["subject"].dropna().astype(str).unique().tolist()
    subject = next((s for s in subjects if s.lower() in q), "")
    level = next((x for x in LEVELS if x.lower() in q), "")
    
    # Detect unavailable requests first
    unavailable_words = [
        "unavailable",
        "not available",
        "out of stock",
        "reserve only",
        "currently unavailable"
    ]

    available_words = [
        "available",
        "in stock",
        "on shelf"
    ]

    if any(word in q for word in unavailable_words):
        available = False
    elif any(word in q for word in available_words):
        available = True
    else:
        available = None

    return {"subject": subject, "level": level, "available_only": available}

def get_filters(request, catalogue, api_key):
    # Use local fallback if API key is missing
    if not api_key:
        return (
            local_parse_fallback(request, catalogue),
            "Local keyword fallback (Groq key not configured)."
        )

    subjects = catalogue["subject"].dropna().astype(str).unique().tolist()

    prompt = f"""Convert the student's request into JSON search filters.

Return ONLY valid JSON with exactly these keys:
{{{{
    "subject": "",
    "level": "",
    "available_only": null
}}}}

Rules:
- Use only subjects from the allowed list.
- Allowed levels: Beginner, Intermediate, Advanced.
- available_only = true for available books.
- available_only = false for unavailable or reserve-only books.
- available_only = null if availability is not mentioned.
- Do not invent catalogue information.

Allowed subjects: {json.dumps(subjects)}

Student request: {request}
"""

    try:
        client = Groq(api_key=api_key)

        completion = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": "Extract search filters. Return JSON only."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )

        data = json.loads(completion.choices[0].message.content)

        if not isinstance(data, dict):
            raise ValueError("AI returned an invalid response.")

        subject = data.get("subject", "")
        level = data.get("level", "")
        available = data.get("available_only", None)

        if (
            not isinstance(subject, str)
            or not isinstance(level, str)
            or available not in (True, False, None)
        ):
            raise ValueError("Invalid filter response types.")

        if subject and subject not in subjects:
            subject = ""

        if level and level not in LEVELS:
            level = ""

        return {
            "subject": subject,
            "level": level,
            "available_only": available
        }, "Groq API"

    except Exception as exc:
        # Gracefully handle all API connection/authorization errors
        return (
            local_parse_fallback(request, catalogue),
            "Automatic local fallback"
        )

def explain_results(request, rows, api_key):
    if not api_key or rows.empty:
        return {idx: "Matches the selected catalogue filters." for idx in rows.index}
    # Send only the minimum fields needed, never the entire catalogue.
    compact = rows[["book_id", "title", "author", "subject", "level"]].head(12).to_dict("records")
    client = Groq(api_key=api_key)
    prompt = f"""For each supplied catalogue record, write one short reason it may fit this request.
Use only the supplied facts. Do not claim availability. Return JSON object mapping book_id to reason.
Request: {request}
Records: {json.dumps(compact)}
"""
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role":"system","content":"Explain catalogue matches without adding facts. Return JSON only."},
                  {"role":"user","content":prompt}],
        temperature=0.2,
        response_format={"type":"json_object"},
    )
    result = json.loads(response.choices[0].message.content)
    return {idx: str(result.get(str(rows.loc[idx, "book_id"]), "Matches the selected catalogue filters.")) for idx in rows.head(12).index}

with st.sidebar:
    st.header("Catalogue")
    uploaded = st.file_uploader("Upload library_catalogue.csv", type=["csv"])
    st.caption("Required columns: " + ", ".join(REQUIRED_COLUMNS))

try:
    if uploaded is not None:
        catalogue = clean_catalogue(pd.read_csv(uploaded))
    elif DEFAULT_CSV.exists():
        catalogue = clean_catalogue(pd.read_csv(DEFAULT_CSV))
    else:
        st.error("No catalogue found. Upload a CSV to begin.")
        st.stop()
except Exception as exc:
    st.error(f"Catalogue error: {exc}")
    st.stop()

st.subheader("Catalogue preview")
st.dataframe(catalogue.head(10), use_container_width=True, hide_index=True)
c1, c2, c3 = st.columns(3)
c1.metric("Total books", len(catalogue))
c2.metric("Available copies", int(catalogue["copies_available"].sum()))
c3.metric("Titles with copies", int((catalogue["copies_available"] > 0).sum()))

st.divider()
request = st.text_input("What are you looking for?", placeholder="e.g. beginner book on DBMS available now")
try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    api_key = os.getenv("GROQ_API_KEY", "")
if request:
    try:
        filters, source = get_filters(request, catalogue, api_key)
        st.caption(f"Filter extraction: {source}")
        results = catalogue.copy()
        if filters["subject"]:
            results = results[results["subject"].str.lower() == filters["subject"].lower()]
        if filters["level"]:
            results = results[results["level"] == filters["level"]]
        if filters["available_only"] is True:
            results = results[results["copies_available"] > 0]
        elif filters["available_only"] is False:
            results = results[results["copies_available"] == 0]

        st.write("**Interpreted filters**")
        st.json(filters)
        if results.empty:
            st.warning("No exact matches found in this catalogue.")
            subjects = catalogue["subject"].dropna().unique().tolist()
            related = [s for s in subjects if filters["subject"] and s != filters["subject"]][:4]
            if related:
                st.info("You could also explore these catalogue subjects: " + ", ".join(related))
            else:
                st.info("Try a broader subject or remove the level/availability wording.")
        else:
            reasons = {}
            if api_key:
                try:
                    reasons = explain_results(request, results, api_key)
                except Exception:
                    reasons = {}
            display = results.copy()
            display["availability"] = display["copies_available"].apply(
                lambda n: "Available" if n > 0 else "Reserve only"
            )
            display["Why it fits"] = [reasons.get(i, "Matches the selected catalogue filters.") for i in display.index]
            st.subheader(f"Found {len(display)} matching title(s)")
            st.dataframe(display[["title","author","subject","level","shelf","copies_available","availability","Why it fits"]],
                         use_container_width=True, hide_index=True)
            st.caption("Availability is calculated directly from copies_available in the CSV at display time.")
    except Exception as exc:
        st.error(f"Search could not be completed: {exc}")
        st.info("Check your Groq API key and connection, or remove the key to use the local keyword fallback.")

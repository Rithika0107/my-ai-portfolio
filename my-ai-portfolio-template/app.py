import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st


CSV_PATH = Path(__file__).resolve().parent / "product_reviews (1).csv"
ASPECTS = {
    "Price": (
        ("price", "expensive", "overpriced", "value", "rupee", "money", "worth", "deal", "paisa vasool", "cost"),
        ("fair", "reasonable", "good value", "value for money", "worth every rupee", "paisa vasool", "low"),
        ("high", "expensive", "overpriced", "not worth", "bad deal", "waste money"),
    ),
    "Quality": (
        ("quality", "build", "material", "stopped working", "works well"),
        ("excellent", "great", "good", "solid", "reliable", "sturdy", "fantastic", "superb", "works well", "achha", "mast"),
        ("poor", "terrible", "cheap", "stopped working", "need improvement"),
    ),
    "Delivery": (
        ("delivery", "arrived", "shipping", "shipped", "late", "delayed", "tracking"),
        ("fast", "quick", "on time", "earlier", "quick shipping"),
        ("late", "delayed", "later than promised", "could have been quicker", "extra days", "confusing"),
    ),
    "Packaging": (
        ("packaging", "packed", "pack"),
        ("neat", "secure", "carefully", "achhi", "good"),
        ("damaged", "disappointing", "could be improved", "poor"),
    ),
    "Service": (
        ("service", "customer service", "support", "messages", "setup"),
        ("helpful", "answered eventually"),
        ("poor", "ignored", "unresponsive", "did not help", "need improvement", "difficult"),
    ),
}
SENTIMENT_ORDER = ("Positive", "Neutral", "Negative")
COMPLAINT_LABELS = {
    "Price": "Price and value concerns",
    "Quality": "Quality or durability concerns",
    "Delivery": "Late or slow delivery",
    "Packaging": "Packaging problems",
    "Service": "Customer-service concerns",
}


def classify_sentiment(rating):
    if rating >= 4:
        return "Positive"
    if rating == 3:
        return "Neutral"
    return "Negative"


def find_aspects(review_text):
    text = review_text.casefold()
    return [
        aspect
        for aspect, (keywords, _, _) in ASPECTS.items()
        if any(keyword in text for keyword in keywords)
    ]


def classify_aspect_sentiment(aspect, review_text, overall_sentiment):
    text = review_text.casefold()
    _, positive_terms, negative_terms = ASPECTS[aspect]
    positive_hits = sum(text.count(term) for term in positive_terms)
    negative_hits = sum(text.count(term) for term in negative_terms)
    if positive_hits > negative_hits:
        return "Positive"
    if negative_hits > positive_hits:
        return "Negative"
    return overall_sentiment


def complaint_summary(reviews, product):
    product_reviews = reviews[reviews["product"] == product]
    counts = Counter()
    examples = {}
    for row in product_reviews.itertuples(index=False):
        for aspect, sentiment in row.aspect_sentiments.items():
            if sentiment == "Negative":
                counts[aspect] += 1
                examples.setdefault(aspect, row.review_text)

    top_complaints = counts.most_common(3)
    if not top_complaints:
        return []

    summaries = []
    for aspect, count in top_complaints:
        example = re.sub(r"\s+", " ", examples[aspect]).strip()
        if len(example) > 160:
            example = example[:157].rstrip() + "..."
        summaries.append(
            f"**{COMPLAINT_LABELS[aspect]}** — {count} negative mention(s). "
            f'Example: "{example}"'
        )
    return summaries


st.set_page_config(page_title="Product Review Insights", layout="wide")
st.title("Product Review Insights")
st.caption(
    "Review sentiment uses ratings: 4-5 = Positive, 3 = Neutral, and 1-2 = Negative. "
    "Aspect sentiment uses review wording, falling back to the overall rating when wording is unclear."
)

if not CSV_PATH.is_file():
    st.error(f"Review data file was not found: {CSV_PATH.name}")
    st.stop()

reviews = pd.read_csv(CSV_PATH)
required_columns = {"review_id", "product", "rating", "review_text", "review_date"}
missing_columns = required_columns.difference(reviews.columns)
if missing_columns:
    st.error(f"The review CSV is missing required columns: {', '.join(sorted(missing_columns))}")
    st.stop()

reviews["rating"] = pd.to_numeric(reviews["rating"], errors="coerce")
if reviews["rating"].isna().any() or not reviews["rating"].between(1, 5).all():
    st.error("Every review must have a numeric rating from 1 to 5.")
    st.stop()

reviews["Sentiment"] = reviews["rating"].map(classify_sentiment)
reviews["Reason"] = reviews["rating"].map(
    lambda rating: (
        f"Rated {rating:g}/5, which falls in the "
        f"{classify_sentiment(rating).lower()} range."
    )
)
reviews["Aspects"] = reviews["review_text"].map(
    lambda text: json.dumps(find_aspects(str(text)), ensure_ascii=False)
)
reviews["aspect_sentiments"] = reviews.apply(
    lambda row: {
        aspect: classify_aspect_sentiment(aspect, str(row["review_text"]), row["Sentiment"])
        for aspect in json.loads(row["Aspects"])
    },
    axis=1,
)

positive_count = int((reviews["Sentiment"] == "Positive").sum())
negative_count = int((reviews["Sentiment"] == "Negative").sum())
metric_columns = st.columns(3)
metric_columns[0].metric("Reviews", len(reviews))
metric_columns[1].metric("Positive reviews", positive_count)
metric_columns[2].metric("Negative reviews", negative_count)

st.subheader("Aspect-wise sentiment")
aspect_counts = Counter(
    (aspect, sentiment)
    for mapping in reviews["aspect_sentiments"]
    for aspect, sentiment in mapping.items()
)
chart_data = pd.DataFrame(
    [
        {"Aspect": aspect, "Sentiment": sentiment, "Reviews": aspect_counts[(aspect, sentiment)]}
        for aspect in ASPECTS
        for sentiment in SENTIMENT_ORDER
    ]
)
chart_pivot = (
    chart_data.pivot(index="Aspect", columns="Sentiment", values="Reviews")
    .reindex(index=list(ASPECTS), columns=list(SENTIMENT_ORDER), fill_value=0)
)
st.bar_chart(chart_pivot, stack=False)

st.subheader("Top complaints by product")
selected_product = st.selectbox("Select a product", sorted(reviews["product"].unique()))
complaints = complaint_summary(reviews, selected_product)
if complaints:
    for complaint in complaints:
        st.markdown(f"- {complaint}")
else:
    st.info("No negative aspect mentions were found for this product.")

st.subheader("Review results")
result_columns = [
    "review_id",
    "product",
    "rating",
    "review_text",
    "review_date",
    "Sentiment",
    "Reason",
    "Aspects",
]
results = reviews[result_columns]
st.dataframe(results, hide_index=True)
st.download_button(
    "Download results as CSV",
    data=results.to_csv(index=False).encode("utf-8-sig"),
    file_name="review_analysis_results.csv",
    mime="text/csv",
)

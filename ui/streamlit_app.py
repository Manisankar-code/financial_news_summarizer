"""
streamlit_app.py — Interactive Streamlit dashboard for the Financial News Summarizer.

Features:
  • Settings via sidebar button (popover)
  • Sleek, dual-contrast UI
  • Removal of complex graphs & extra anchor links
"""

import sys
import os
import re

# Ensure project root is on sys.path so absolute imports work
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd
import streamlit as st
import numpy as np

from services.summarizer_service import SummarizerService
from utils.text_utils import fetch_article_from_url, count_words


# ───────────────────────────────────────────────
# Page configuration
# ───────────────────────────────────────────────

st.set_page_config(
    page_title="Financial News Summarizer",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ───────────────────────────────────────────────
# Custom CSS for a sleek, dual contrast look
# ───────────────────────────────────────────────

st.markdown("""
<style>
    /* ── Hide Header Anchors to fix 'extra link' bug ── */
    [data-testid="stMarkdownContainer"] h1 a, 
    [data-testid="stMarkdownContainer"] h2 a, 
    [data-testid="stMarkdownContainer"] h3 a, 
    [data-testid="stMarkdownContainer"] h4 a,
    .stMarkdown a.anchor, .stMarkdown a.header-anchor {
        display: none !important;
    }
    
    /* Remove padding to structure perfectly without extra spaces */
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
        max-width: 1400px;
    }

    /* ── Global Theme (Yellow/Orange minimal) ── */
    .stApp {
        background: linear-gradient(135deg, #f1c40f 0%, #f39c12 100%);
        color: #2c3e50;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    
    /* Sidebar matching the theme */
    [data-testid="stSidebar"] {
        background-color: #fcfcfc !important;
        color: #2c3e50 !important;
        border-right: 1px solid rgba(44, 62, 80, 0.1);
    }
    [data-testid="stSidebar"] * {
        color: #2c3e50 !important;
    }

    /* ── Hero banner ──────────────────────────── */
    .hero-banner {
        background-color: #ffffff;
        color: #2c3e50;
        padding: 2rem;
        margin-bottom: 1.5rem;
        border-radius: 8px;
        border-left: 8px solid #f39c12;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .hero-banner h1 {
        font-size: 2.2rem; margin: 0; font-weight: 800; color: #2c3e50;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        font-size: 1rem; margin: 0.5rem 0 0; color: #4b6584;
        font-weight: 500;
    }

    /* ── Metric cards ───────────────────────────── */
    .metric-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
        gap: 1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid rgba(44, 62, 80, 0.1);
        border-radius: 8px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translate(-2px, -2px);
        box-shadow: 0 8px 12px rgba(0,0,0,0.08);
    }
    .metric-value {
        font-size: 2rem; font-weight: 900; color: #2c3e50;
    }
    .metric-label {
        font-size: 0.85rem; font-weight: 700; color: #7f8c8d; text-transform: uppercase;
        margin-top: 0.5rem; letter-spacing: 0.5px;
    }

    /* ── Sleek Content Cards ────────────────────────────── */
    .sleek-card {
        background: #ffffff;
        border: 1px solid rgba(44, 62, 80, 0.1);
        border-radius: 8px;
        padding: 1.5rem;
        height: 100%;
        color: #2c3e50;
        font-size: 1rem;
        line-height: 1.6;
        box-shadow: 0 4px 10px rgba(0,0,0,0.05);
    }
    
    .sleek-card.dark {
        background: #fafafa;
        border: 1px solid rgba(44, 62, 80, 0.15);
        border-left: 4px solid #f39c12; /* Subtle accent */
        color: #2c3e50;
    }

    .sleek-card h3 {
        margin-top: 0;
        font-weight: 700;
        border-bottom: 2px solid rgba(44, 62, 80, 0.05);
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
        color: #2c3e50;
    }
    .sleek-card.dark h3 {
        border-bottom-color: rgba(44, 62, 80, 0.05);
    }

    /* ── Highlighted keyword ────────────────────── */
    .keyword-highlight {
        background-color: rgba(241, 196, 15, 0.4);
        color: #2c3e50;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 800;
    }
    
    /* Modify default Streamlit components colors */
    [data-testid="stRadio"] label, [data-testid="stCheckbox"] label, [data-testid="stSelectbox"] label {
        font-weight: 600 !important;
        color: #2c3e50 !important;
    }
</style>
""", unsafe_allow_html=True)


# ───────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────

def _extract_keywords(text: str, top_n: int = 8) -> list[str]:
    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
    freq: dict[str, int] = {}
    _stopwords = {
        "that", "this", "with", "from", "have", "will", "been",
        "were", "also", "their", "which", "would", "could", "about",
        "more", "than", "over", "into", "some", "other",
    }
    for w in words:
        if w not in _stopwords:
            freq[w] = freq.get(w, 0) + 1
    sorted_kw = sorted(freq, key=freq.get, reverse=True)  # type: ignore
    return sorted_kw[:top_n]


# ───────────────────────────────────────────────
# Session-state defaults
# ───────────────────────────────────────────────

if "summarizer" not in st.session_state:
    st.session_state.summarizer = None
if "result" not in st.session_state:
    st.session_state.result = None


# ───────────────────────────────────────────────
# Hero banner
# ───────────────────────────────────────────────

st.markdown("""
<div class="hero-banner">
    <h1>Financial News Summarizer</h1>
    <p>AI Extractive Summarisation built for speed and clarity</p>
</div>
""", unsafe_allow_html=True)


# ───────────────────────────────────────────────
# Sidebar & Configuration (Popover pattern)
# ───────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Control Panel")
    
    # New popover button for settings, fulfilling the request to change configuration to a button
    with st.popover("⚙️ Settings configuration menu", use_container_width=True):
        st.markdown("**Model Settings**")
        model_choice = st.selectbox(
            "Embedding Model",
            options=["all-MiniLM-L6-v2", "all-mpnet-base-v2", "yiyanghkust/finbert-tone"],
            index=0,
            help="MiniLM is fastest; FinBERT is tuned for financial text."
        )

        num_sentences = st.slider(
            "Summary Sentences", min_value=1, max_value=10, value=3,
        )

        st.markdown("---")
        st.markdown("**Pipeline Tuning**")
        damping = st.slider(
            "TextRank Damping", min_value=0.5, max_value=0.99, value=0.85, step=0.01,
        )
        sim_threshold = st.slider(
            "Similarity Threshold", min_value=0.0, max_value=0.5, value=0.1, step=0.05,
        )

        st.markdown("---")
        enable_keywords = st.checkbox("Highlight Keywords", value=True)
        enable_rouge = st.checkbox("Show ROUGE Scores", value=False)
        
    st.write("")
    st.info("💡 **Tip**: Adjusting settings inside the config button directly recreates the pipeline under the hood.")


# ───────────────────────────────────────────────
# Initialise / re-initialise summariser
# ───────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading embedding model …")
def load_summarizer(model_name: str, n_sents: int, damp: float, thresh: float):
    return SummarizerService(
        model_name=model_name,
        num_sentences=n_sents,
        damping=damp,
        similarity_threshold=thresh,
    )

summarizer = load_summarizer(model_choice, num_sentences, damping, sim_threshold)


# ───────────────────────────────────────────────
# Input section
# ───────────────────────────────────────────────

col_input1, col_input2 = st.columns([3, 1])

with col_input1:
    input_method = st.radio(
        "Choose input method",
        ["Paste Text", "Enter URL", "Sample Article"],
        horizontal=True,
        label_visibility="collapsed"
    )

article_text = ""

if input_method == "Paste Text":
    article_text = st.text_area(
        "Article Content",
        height=180,
        placeholder="Enter or paste a financial news article here …",
        label_visibility="collapsed"
    )

elif input_method == "Enter URL":
    url_input = st.text_input(
        "Article URL:",
        placeholder="https://www.reuters.com/article/...",
        label_visibility="collapsed"
    )
    if url_input:
        with st.spinner("🔗 Fetching article …"):
            fetched = fetch_article_from_url(url_input)
        if fetched:
            article_text = fetched
            st.success(f"Fetched {count_words(fetched)} words from URL")
        else:
            st.error("Could not extract text from the URL. Try pasting the article instead.")

else:  # Sample Article
    csv_path = os.path.join(ROOT_DIR, "data", "sample_articles.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        titles = df["title"].tolist()
        selected = st.selectbox("Pick a sample article", titles, label_visibility="collapsed")
        article_text = df.loc[df["title"] == selected, "article"].values[0]
        st.caption(f"**Source:** {df.loc[df['title'] == selected, 'source'].values[0]}  |  "
                   f"**Date:** {df.loc[df['title'] == selected, 'date'].values[0]}")
    else:
        st.warning("Sample dataset not found. Place `sample_articles.csv` in the `data/` folder.")


# ───────────────────────────────────────────────
# Summarise button
# ───────────────────────────────────────────────

if st.button("🚀 Generate Summary", type="primary", use_container_width=True):
    if not article_text or len(article_text.strip()) < 50:
        st.warning("Please enter at least 50 characters of article text.")
    else:
        with st.spinner("⏳ Running summarisation pipeline …"):
            result = summarizer.summarize(article_text, num_sentences=num_sentences)
            st.session_state.result = result


# ───────────────────────────────────────────────
# Results section
# ───────────────────────────────────────────────

result = st.session_state.result

if result:
    st.markdown("<hr style='border: 1px solid #E0E0E0; margin: 1.5rem 0;'/>", unsafe_allow_html=True)
    
    # ── Metric cards ────────────────────────────
    st.markdown(f"""
    <div class="metric-container">
        <div class="metric-card">
            <div class="metric-value">{result['num_original']}</div>
            <div class="metric-label">Original Sentences</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{result['num_summary']}</div>
            <div class="metric-label">Summary Sentences</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{result['compression_ratio']:.1%}</div>
            <div class="metric-label">Compression Ratio</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{result['original_word_count']}</div>
            <div class="metric-label">Original Words</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{result['summary_word_count']}</div>
            <div class="metric-label">Summary Words</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Side-by-side comparison ─────────────────
    col_orig, col_summ = st.columns(2, gap="large")

    with col_orig:
        st.markdown(
            f'<div class="sleek-card">'
            f'<h3>Original Text</h3>'
            f'<div style="max-height: 500px; overflow-y: auto; padding-right: 0.5rem;">'
            f'{article_text}</div></div>',
            unsafe_allow_html=True,
        )

    with col_summ:
        summary_html = result["summary"]
        
        # Optional keyword highlighting
        if enable_keywords and article_text:
            keywords = _extract_keywords(result["summary"])
            for kw in keywords:
                pattern = re.compile(rf"\b({re.escape(kw)})\b", re.IGNORECASE)
                summary_html = pattern.sub(
                    r'<span class="keyword-highlight">\1</span>', summary_html
                )

        st.markdown(
            f'<div class="sleek-card dark">'
            f'<h3>Extractive Summary</h3>'
            f'<div style="max-height: 500px; overflow-y: auto; padding-right: 0.5rem; font-size: 1.1rem; line-height: 1.8;">'
            f'{summary_html}</div></div>',
            unsafe_allow_html=True,
        )

    # ── ROUGE evaluation (optional) ─────────────
    if enable_rouge:
        st.markdown("<br/><h3>📈 ROUGE Evaluation</h3>", unsafe_allow_html=True)
        st.info("Enter a reference summary to compute ROUGE scores against the generated summary.")
        reference = st.text_area("Reference Summary:", height=100, label_visibility="collapsed")
        if reference and st.button("Compute ROUGE Scores"):
            rouge = summarizer.evaluate_summary(reference, result["summary"])
            if "error" in rouge:
                st.error(rouge["error"])
            else:
                rouge_df = pd.DataFrame(rouge).T
                st.dataframe(rouge_df.style.format("{:.4f}"), use_container_width=True)


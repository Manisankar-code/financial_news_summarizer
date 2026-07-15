"""
text_utils.py — Utility functions for text manipulation and article scraping.

Provides:
  • URL-based article extraction via Newspaper3k and BeautifulSoup
  • Financial-text cleaning helpers
  • Token / word counting utilities
"""

import re
from typing import Optional

import requests
from bs4 import BeautifulSoup
from newspaper import Article, Config


# ──────────────────────────────────────────────
# Article scraping
# ──────────────────────────────────────────────

def fetch_article_from_url(url: str, timeout: int = 15) -> Optional[str]:
    """
    Fetch and extract the main textual content from a news-article URL.

    Uses Newspaper3k for robust article scraping (handling paywalls, 
    JavaScript, and ads). Falls back to advanced BeautifulSoup extraction 
    if Newspaper3k fails or returns insufficient text.
    """
    # 1. Try Newspaper3k extraction (very robust for news sites)
    try:
        config = Config()
        # Use a standard modern browser User-Agent to prevent 403 Forbidden errors
        config.browser_user_agent = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        )
        config.request_timeout = timeout
        config.fetch_images = False  # Speeds up processing
        config.memoize_articles = False
        
        article = Article(url, config=config)
        article.download()
        article.parse()
        text = article.text
        
        # If Newspaper3k found meaningful content, return it
        if text and len(text.strip()) > 300:
            return text.strip()
            
    except Exception as exc:
        print(f"[text_utils] Newspaper3k extraction failed/skipped: {exc}")

    # 2. Fallback to advanced BeautifulSoup extraction if Newspaper fails
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Strip unneeded structural and dynamic element tags
        for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "figure", "form"]):
            tag.decompose()
            
        # Target specific structural article containers often used by major news sites
        article_container = soup.find("article") or soup.find(class_=re.compile(r'(article|content|story|body)', re.I))
        
        # If a specific container is found, restrict search to it
        target_soup = article_container if article_container else soup

        # Extract text from <p> tags 
        paragraphs = target_soup.find_all("p")
        text = " ".join(p.get_text(strip=True) for p in paragraphs)

        # Final brute-force fallback if no <p> tags found
        if len(text) < 100:
            text = target_soup.get_text(separator=" ", strip=True)

        return text if len(text) > 50 else None

    except (requests.RequestException, Exception) as exc:
        print(f"[text_utils] Fallback BeautifulSoup extraction failed: {exc}")
        return None


# ──────────────────────────────────────────────
# Text cleaning helpers
# ──────────────────────────────────────────────

def clean_financial_text(text: str) -> str:
    """
    Clean raw text while *preserving* financial data such as dollar
    amounts ($1.5B), percentages (3.25%), and ticker symbols (AAPL).

    Steps:
      1. Normalise whitespace and line breaks.
      2. Remove URLs.
      3. Remove email addresses.
      4. Strip residual HTML entities.
      5. Collapse multiple spaces.
    """
    # Normalise line breaks → spaces
    text = re.sub(r"[\r\n\t]+", " ", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+\.\S+", "", text)

    # Strip HTML entities like &amp;, &nbsp;, etc.
    text = re.sub(r"&\w+;", " ", text)

    # Collapse multiple spaces
    text = re.sub(r"\s{2,}", " ", text)

    return text.strip()


def count_words(text: str) -> int:
    """Return the number of whitespace-delimited tokens in *text*."""
    return len(text.split())


def count_sentences(sentences: list[str]) -> int:
    """Return the number of sentences in the provided list."""
    return len(sentences)


def truncate_text(text: str, max_words: int = 500) -> str:
    """Truncate *text* to at most *max_words* words."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + "..."


def calculate_compression_ratio(original: str, summary: str) -> float:
    """
    Calculate how much shorter the summary is relative to the original.

    Returns a float between 0 and 1.  A value of 0.3 means the summary
    is 30 % the length of the original (70 % compression).
    """
    original_words = count_words(original)
    summary_words = count_words(summary)
    if original_words == 0:
        return 0.0
    return round(summary_words / original_words, 4)

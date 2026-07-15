"""
preprocessing.py — Text-preprocessing pipeline for financial articles.

Responsibilities:
  1. Sentence tokenisation (via NLTK Punkt)
  2. Stop-word removal
  3. Lightweight cleaning that preserves financial entities
"""

import re
from typing import Optional

import nltk

# ── Ensure required NLTK data is present ────────────────────
for _pkg in ("punkt", "punkt_tab", "stopwords"):
    try:
        nltk.data.find(f"tokenizers/{_pkg}" if "punkt" in _pkg else f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

from utils.text_utils import clean_financial_text


class TextPreprocessor:
    """
    Stateless preprocessor.  All heavy resources (stop-word list) are
    loaded once on construction and reused across calls.
    """

    def __init__(self, language: str = "english") -> None:
        self.language = language
        self.stop_words = set(stopwords.words(language))

        # Financial terms that should *never* be treated as stop words
        self._financial_keep = {
            "above", "below", "up", "down", "high", "low",
            "over", "under", "more", "less", "between",
            "not", "no", "against",
        }
        self.stop_words -= self._financial_keep

    # ── Public API ───────────────────────────────────────────

    def preprocess(self, text: str) -> dict:
        """
        Run the full preprocessing pipeline on raw article text.

        Returns
        -------
        dict
            {
                "cleaned_text": str,
                "sentences":    list[str],   # original case
                "processed_sentences": list[str],  # lowered & cleaned
                "num_sentences": int,
            }
        """
        # Step 1 — clean the raw text
        cleaned = clean_financial_text(text)

        # Step 2 — sentence tokenisation
        sentences = self.tokenize_sentences(cleaned)

        # Step 3 — per-sentence processing (lowercase + stop-word removal)
        processed = [self.process_sentence(s) for s in sentences]

        return {
            "cleaned_text": cleaned,
            "sentences": sentences,
            "processed_sentences": processed,
            "num_sentences": len(sentences),
        }

    def tokenize_sentences(self, text: str) -> list[str]:
        """
        Split *text* into sentences.  Filters out sentences that are
        too short to carry meaningful information (< 10 characters).
        """
        raw = sent_tokenize(text, language=self.language)
        return [s.strip() for s in raw if len(s.strip()) >= 10]

    def process_sentence(self, sentence: str) -> str:
        """
        Lowercase, tokenise into words, drop stop words, and reassemble.
        """
        words = word_tokenize(sentence.lower())
        filtered = [
            w for w in words
            if w.isalnum() and w not in self.stop_words
        ]
        return " ".join(filtered)

    def remove_stopwords(self, text: str) -> str:
        """Remove stop words from a plain-text string."""
        words = word_tokenize(text.lower())
        return " ".join(w for w in words if w not in self.stop_words)

    # ── Internals ────────────────────────────────────────────

    def __repr__(self) -> str:
        return f"TextPreprocessor(language={self.language!r})"

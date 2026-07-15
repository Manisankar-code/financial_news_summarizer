"""
summarizer_service.py — Orchestrates the full extractive-summarisation pipeline.

Coordinates every stage:
  1. Preprocessing  →  sentence tokenisation & cleaning
  2. Embedding      →  dense vector representations
  3. Similarity     →  cosine-similarity matrix
  4. Ranking        →  TextRank sentence scores
  5. Selection      →  pick top-N sentences in document order

Also computes evaluation metrics (ROUGE, compression ratio).
"""

from typing import Optional

import numpy as np

from services.preprocessing import TextPreprocessor
from services.embedding_service import EmbeddingService
from services.similarity_service import SimilarityService
from services.ranking_service import RankingService
from utils.text_utils import calculate_compression_ratio, count_words


class SummarizerService:
    """
    End-to-end extractive summariser for financial news.

    Parameters
    ----------
    model_name : str
        SentenceTransformer model identifier (or shortcut).
    num_sentences : int
        Default number of sentences to include in the summary.
    damping : float
        TextRank damping factor.
    similarity_threshold : float
        Minimum cosine similarity for an edge in the TextRank graph.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        num_sentences: int = 3,
        damping: float = 0.85,
        similarity_threshold: float = 0.1,
    ) -> None:
        self.preprocessor = TextPreprocessor()
        self.embedding_service = EmbeddingService(model_name)
        self.similarity_service = SimilarityService()
        self.ranking_service = RankingService(
            damping=damping,
            threshold=similarity_threshold,
        )
        self.default_num_sentences = num_sentences

    # ── Public API ───────────────────────────────────────────

    def summarize(
        self,
        text: str,
        num_sentences: Optional[int] = None,
    ) -> dict:
        """
        Run the full summarisation pipeline on *text*.

        Parameters
        ----------
        text : str
            The raw article body.
        num_sentences : int, optional
            How many sentences to extract.  Falls back to the instance
            default when omitted.

        Returns
        -------
        dict
            {
                "summary":            str,
                "top_sentences":      list[dict],
                "num_original":       int,
                "num_summary":        int,
                "compression_ratio":  float,
                "avg_similarity":     float,
                "sentence_scores":    dict[int, float],
                "graph_info":         dict,
            }
        """
        n = num_sentences or self.default_num_sentences

        # ── Step 1: Preprocess ──────────────────────────────
        preprocessed = self.preprocessor.preprocess(text)
        sentences = preprocessed["sentences"]

        if len(sentences) == 0:
            return self._empty_result()

        # If the article has fewer sentences than requested, return all
        n = min(n, len(sentences))

        # ── Step 2: Generate embeddings ─────────────────────
        embeddings = self.embedding_service.generate_embeddings(sentences)

        # ── Step 3: Compute similarity matrix ───────────────
        sim_matrix = self.similarity_service.compute_similarity_matrix(embeddings)

        # ── Step 4: Rank sentences ──────────────────────────
        ranked = self.ranking_service.rank_sentences(sim_matrix)

        # ── Step 5: Select top-N sentences (preserve document order) ─
        top_indices = sorted([idx for idx, _ in ranked[:n]])
        top_sentences = []
        for idx in top_indices:
            top_sentences.append({
                "index": idx,
                "sentence": sentences[idx],
                "score": round(self.ranking_service.get_scores().get(idx, 0.0), 6),
            })

        summary = " ".join(item["sentence"] for item in top_sentences)

        # ── Metrics ─────────────────────────────────────────
        compression = calculate_compression_ratio(
            preprocessed["cleaned_text"], summary,
        )

        return {
            "summary": summary,
            "top_sentences": top_sentences,
            "num_original": len(sentences),
            "num_summary": len(top_sentences),
            "compression_ratio": compression,
            "original_word_count": count_words(preprocessed["cleaned_text"]),
            "summary_word_count": count_words(summary),
            "avg_similarity": round(
                self.similarity_service.get_average_similarity(), 4
            ),
            "sentence_scores": {
                idx: round(score, 6) for idx, score in ranked
            },
            "graph_info": self.ranking_service.get_graph_info(),
        }

    def evaluate_summary(
        self,
        reference: str,
        generated: str,
    ) -> dict:
        """
        Compute ROUGE-1, ROUGE-2, and ROUGE-L scores.

        Requires the ``rouge-score`` package.
        """
        try:
            from rouge_score import rouge_scorer

            scorer = rouge_scorer.RougeScorer(
                ["rouge1", "rouge2", "rougeL"], use_stemmer=True,
            )
            scores = scorer.score(reference, generated)
            return {
                metric: {
                    "precision": round(s.precision, 4),
                    "recall":    round(s.recall, 4),
                    "f1":        round(s.fmeasure, 4),
                }
                for metric, s in scores.items()
            }
        except ImportError:
            return {"error": "rouge-score package not installed"}

    # ── Internals ────────────────────────────────────────────

    @staticmethod
    def _empty_result() -> dict:
        return {
            "summary": "",
            "top_sentences": [],
            "num_original": 0,
            "num_summary": 0,
            "compression_ratio": 0.0,
            "original_word_count": 0,
            "summary_word_count": 0,
            "avg_similarity": 0.0,
            "sentence_scores": {},
            "graph_info": {"nodes": 0, "edges": 0},
        }

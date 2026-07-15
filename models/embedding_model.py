"""
embedding_model.py — Wrapper around SentenceTransformer models.

Encapsulates model loading and sentence-embedding generation so the
rest of the codebase stays model-agnostic.  Supports both general-purpose
BERT models and the finance-specific FinBERT variant.
"""

from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """
    Loads a SentenceTransformer model and exposes a single
    ``encode`` method that returns NumPy arrays.

    Parameters
    ----------
    model_name : str
        Any model identifier accepted by ``sentence-transformers``.
        Defaults to ``"all-MiniLM-L6-v2"`` (fast & accurate).
    """

    # ── Pre-defined model shortcuts ──────────────────────────
    AVAILABLE_MODELS = {
        "minilm":  "all-MiniLM-L6-v2",          # Lightweight & fast
        "mpnet":   "all-mpnet-base-v2",           # Higher accuracy
        "finbert": "yiyanghkust/finbert-tone",    # Finance domain
    }

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        # Allow callers to pass a shortcut key ("minilm", "finbert", …)
        resolved = self.AVAILABLE_MODELS.get(model_name, model_name)
        print(f"[EmbeddingModel] Loading model: {resolved}")
        self.model = SentenceTransformer(resolved)
        self.model_name = resolved

    # ── Public API ───────────────────────────────────────────

    def encode(
        self,
        sentences: list[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode a list of sentences into dense vector embeddings.

        Returns
        -------
        np.ndarray
            Shape ``(len(sentences), embedding_dim)``.
        """
        embeddings = self.model.encode(
            sentences,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return embeddings

    def get_embedding_dimension(self) -> int:
        """Return the dimensionality of the model's embeddings."""
        return self.model.get_sentence_embedding_dimension()

    def __repr__(self) -> str:
        return (
            f"EmbeddingModel(model={self.model_name!r}, "
            f"dim={self.get_embedding_dimension()})"
        )

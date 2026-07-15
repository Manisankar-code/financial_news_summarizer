"""
embedding_service.py — High-level service for generating sentence embeddings.

Sits between the raw ``EmbeddingModel`` and the rest of the pipeline,
adding caching, normalisation, and convenience helpers.
"""

from typing import Optional

import numpy as np

from models.embedding_model import EmbeddingModel


class EmbeddingService:
    """
    Generate and optionally cache sentence embeddings.

    Parameters
    ----------
    model_name : str
        Key or full identifier passed to ``EmbeddingModel``.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = EmbeddingModel(model_name)
        self._cache: dict[str, np.ndarray] = {}  # sentence → vector

    # ── Public API ───────────────────────────────────────────

    def generate_embeddings(
        self,
        sentences: list[str],
        use_cache: bool = True,
    ) -> np.ndarray:
        """
        Return embeddings for *sentences*.

        When *use_cache* is True, previously computed vectors are reused
        and only new sentences are sent through the model.
        """
        if not sentences:
            return np.array([])

        if not use_cache:
            return self.model.encode(sentences)

        # Determine which sentences still need encoding
        to_encode: list[str] = []
        to_encode_idx: list[int] = []

        for idx, s in enumerate(sentences):
            if s not in self._cache:
                to_encode.append(s)
                to_encode_idx.append(idx)

        # Encode the missing sentences in one batch
        if to_encode:
            new_vectors = self.model.encode(to_encode)
            for s, vec in zip(to_encode, new_vectors):
                self._cache[s] = vec

        # Assemble the full matrix from cache
        embeddings = np.array([self._cache[s] for s in sentences])
        return embeddings

    def get_single_embedding(self, sentence: str) -> np.ndarray:
        """Return the embedding for a single sentence (1-D array)."""
        return self.generate_embeddings([sentence])[0]

    def get_embedding_info(self) -> dict:
        """Return metadata about the loaded model and cache state."""
        return {
            "model_name": self.model.model_name,
            "embedding_dimension": self.model.get_embedding_dimension(),
            "cached_sentences": len(self._cache),
        }

    def clear_cache(self) -> None:
        """Drop all cached embeddings to free memory."""
        self._cache.clear()

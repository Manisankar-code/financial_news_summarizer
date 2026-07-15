"""
similarity_service.py — Cosine-similarity computation between sentence embeddings.

Builds the full N×N similarity matrix used downstream by the ranking
module to construct the TextRank graph.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class SimilarityService:
    """
    Compute and query pairwise cosine similarities between sentence
    embedding vectors.
    """

    def __init__(self) -> None:
        self._similarity_matrix: np.ndarray | None = None

    # ── Public API ───────────────────────────────────────────

    def compute_similarity_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Build the N×N cosine-similarity matrix.

        Parameters
        ----------
        embeddings : np.ndarray
            Shape ``(n_sentences, embedding_dim)``.

        Returns
        -------
        np.ndarray
            Shape ``(n_sentences, n_sentences)`` with values in [−1, 1].
        """
        if len(embeddings) == 0:
            return np.array([])

        self._similarity_matrix = cosine_similarity(embeddings)

        # Zero out the diagonal so a sentence is not similar to itself
        np.fill_diagonal(self._similarity_matrix, 0)

        return self._similarity_matrix

    def get_similarity(self, idx_a: int, idx_b: int) -> float:
        """Return the similarity between two sentences by index."""
        if self._similarity_matrix is None:
            raise RuntimeError("Similarity matrix has not been computed yet.")
        return float(self._similarity_matrix[idx_a][idx_b])

    def get_most_similar(self, idx: int, top_k: int = 3) -> list[tuple[int, float]]:
        """
        Return the *top_k* most similar sentences to sentence *idx*.

        Returns a list of ``(sentence_index, similarity_score)`` tuples
        sorted by descending similarity.
        """
        if self._similarity_matrix is None:
            raise RuntimeError("Similarity matrix has not been computed yet.")

        scores = self._similarity_matrix[idx]
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_indices]

    def get_average_similarity(self) -> float:
        """Mean of all off-diagonal similarity values."""
        if self._similarity_matrix is None:
            return 0.0
        mask = ~np.eye(self._similarity_matrix.shape[0], dtype=bool)
        return float(np.mean(self._similarity_matrix[mask]))

    @property
    def matrix(self) -> np.ndarray | None:
        """Direct access to the last computed similarity matrix."""
        return self._similarity_matrix

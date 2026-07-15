"""
ranking_service.py — Graph-based sentence ranking via TextRank.

Builds an undirected weighted graph where:
  • Nodes = sentences
  • Edge weights = cosine similarities

Then applies the PageRank algorithm (TextRank variant) from NetworkX
to score each sentence by importance.
"""

import numpy as np
import networkx as nx


class RankingService:
    """
    Rank sentences using a TextRank-style algorithm.

    Parameters
    ----------
    damping : float
        PageRank damping factor (default 0.85).
    threshold : float
        Similarity below this value is treated as zero (no edge).
    """

    def __init__(
        self,
        damping: float = 0.85,
        threshold: float = 0.1,
    ) -> None:
        self.damping = damping
        self.threshold = threshold
        self._graph: nx.Graph | None = None
        self._scores: dict[int, float] = {}

    # ── Public API ───────────────────────────────────────────

    def build_graph(self, similarity_matrix: np.ndarray) -> nx.Graph:
        """
        Construct a weighted undirected graph from the similarity matrix.

        Edges with weight below ``self.threshold`` are omitted so that
        weakly related sentences don't dilute the ranking signal.
        """
        n = similarity_matrix.shape[0]
        self._graph = nx.Graph()
        self._graph.add_nodes_from(range(n))

        for i in range(n):
            for j in range(i + 1, n):
                weight = float(similarity_matrix[i][j])
                if weight >= self.threshold:
                    self._graph.add_edge(i, j, weight=weight)

        return self._graph

    def rank_sentences(
        self,
        similarity_matrix: np.ndarray,
    ) -> list[tuple[int, float]]:
        """
        End-to-end ranking: build graph → run PageRank → return sorted
        list of ``(sentence_index, score)`` tuples (highest score first).
        """
        self.build_graph(similarity_matrix)

        # Run PageRank (TextRank) on the similarity graph
        self._scores = nx.pagerank(
            self._graph,
            alpha=self.damping,
            weight="weight",
            max_iter=200,
        )

        ranked = sorted(self._scores.items(), key=lambda x: x[1], reverse=True)
        return ranked

    def get_top_sentence_indices(
        self,
        similarity_matrix: np.ndarray,
        top_n: int = 5,
    ) -> list[int]:
        """Return the indices of the *top_n* highest-ranked sentences."""
        ranked = self.rank_sentences(similarity_matrix)
        return [idx for idx, _ in ranked[:top_n]]

    def get_scores(self) -> dict[int, float]:
        """Raw score dict from the last ``rank_sentences`` call."""
        return dict(self._scores)

    def get_graph_info(self) -> dict:
        """Summary statistics about the constructed graph."""
        if self._graph is None:
            return {"nodes": 0, "edges": 0}
        return {
            "nodes": self._graph.number_of_nodes(),
            "edges": self._graph.number_of_edges(),
            "density": round(nx.density(self._graph), 4),
        }

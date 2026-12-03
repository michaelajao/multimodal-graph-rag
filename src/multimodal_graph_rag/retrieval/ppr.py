"""Personalised PageRank over the shared knowledge graph (the ``+PPR`` arm).

``+KGret`` reaches documents from the entities named in the question by a fixed
walk of one or two hops, then ranks those documents by embedding similarity.
This arm keeps the entity matching and replaces the walk and the ranking: the
matched entities become the restart distribution of a personalised PageRank
over the same graph, and a document scores the PageRank mass of the entities
its triples mention. The result is a graded ranking instead of a hop-limited
set, so it separates the question "is the bridge document connected to the
question's entities" from "how strongly".

Selecting the documents needs the graph and the question text only
(:func:`select_ppr_documents`); an embedding is used afterwards, to choose the
passage within each selected document and to fill the dense top-``k``
(:func:`retrieve_with_ppr`), exactly as ``+KGret`` does.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from weakref import WeakKeyDictionary

import networkx as nx
import numpy as np

from ..clients import ModelClient
from .graph import KnowledgeGraph
from .graph_expansion import DEFAULT_BASE_K, DEFAULT_BRIDGE_SLOTS
from .text import Passage, TextIndex, normalise_rows

DEFAULT_ALPHA = 0.85
PAGERANK_TOLERANCE = 1e-10
PAGERANK_MAX_ITERATIONS = 300


class PersonalisedPageRank:
    """Document ranking from a personalised PageRank over a knowledge graph.

    The walk follows edges in both directions by default, because ``+KGret``
    also treats an edge as linking its two endpoints whichever way it points;
    ``directed=True`` follows the stored direction only. ``alpha`` is the
    probability of continuing the walk at each step.
    """

    def __init__(
        self,
        graph: KnowledgeGraph,
        *,
        alpha: float = DEFAULT_ALPHA,
        directed: bool = False,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.graph = graph
        self.alpha = alpha
        self.directed = directed
        walk = graph.graph if directed else graph.graph.to_undirected()
        self._nodes = list(walk)
        self._position = {node: i for i, node in enumerate(self._nodes)}
        sources: list[int] = []
        targets: list[int] = []
        for subject, obj in walk.edges():
            i, j = self._position[subject], self._position[obj]
            sources.append(i)
            targets.append(j)
            if not directed and i != j:
                sources.append(j)
                targets.append(i)
        self._sources = np.asarray(sources, dtype=np.int64)
        self._targets = np.asarray(targets, dtype=np.int64)
        out_degree = np.bincount(self._sources, minlength=len(self._nodes))
        self._dangling = out_degree == 0
        self._edge_share = 1.0 / out_degree[self._sources]
        support: dict[str, set[str]] = {}
        for subject, obj, data in graph.graph.edges(data=True):
            source = data.get("source")
            if source:
                support.setdefault(source, set()).update((subject, obj))
        self._support = support

    @property
    def documents(self) -> set[str]:
        """Documents with at least one triple in the graph."""
        return set(self._support)

    def seeds(self, query: str) -> list[str]:
        """The entities ``+KGret`` would match in the question."""
        return self.graph.match_entities(query)

    def node_scores(self, seeds: Collection[str]) -> dict[str, float]:
        """PageRank restarting uniformly at the seeds; empty without seeds."""
        if not seeds:
            return {}
        size = len(self._nodes)
        restart = np.zeros(size)
        for node in seeds:
            restart[self._position[node]] = 1.0
        restart /= restart.sum()
        # The power iteration of networkx.pagerank, written out so the arm needs
        # no SciPy. Dangling nodes return their mass to the seeds, as networkx
        # does when given a personalisation. Starting from the restart
        # distribution keeps the mass of components that hold no seed at
        # exactly zero; a uniform start leaves a tolerance-dependent residue.
        scores = restart.copy()
        for _ in range(PAGERANK_MAX_ITERATIONS):
            previous = scores
            spread = np.bincount(
                self._targets,
                weights=previous[self._sources] * self._edge_share,
                minlength=size,
            )
            dangling = previous[self._dangling].sum()
            scores = (
                self.alpha * (spread + dangling * restart)
                + (1.0 - self.alpha) * restart
            )
            if np.abs(scores - previous).sum() < size * PAGERANK_TOLERANCE:
                return dict(zip(self._nodes, scores.tolist(), strict=True))
        raise nx.PowerIterationFailedConvergence(PAGERANK_MAX_ITERATIONS)

    def document_scores(
        self, query: str, *, seeds: Collection[str] | None = None
    ) -> list[tuple[str, float]]:
        """Documents by the PageRank mass of the entities they mention, best first.

        Ties break on the document name so the ranking is deterministic.
        ``seeds`` stands in for the entities matched in the query when they
        are already known.
        """
        scores = self.node_scores(self.seeds(query) if seeds is None else seeds)
        if not scores:
            return []
        ranked = [
            (document, sum(scores[node] for node in nodes))
            for document, nodes in self._support.items()
        ]
        ranked = [(document, mass) for document, mass in ranked if mass > 0.0]
        return sorted(ranked, key=lambda item: (-item[1], item[0]))


_RANKERS: WeakKeyDictionary[
    KnowledgeGraph, dict[tuple[float, bool], PersonalisedPageRank]
] = WeakKeyDictionary()


def ranker_for(
    graph: KnowledgeGraph, *, alpha: float = DEFAULT_ALPHA, directed: bool = False
) -> PersonalisedPageRank:
    """The ranker of a graph, built once however many questions use it."""
    cache = _RANKERS.setdefault(graph, {})
    key = (alpha, directed)
    if key not in cache:
        cache[key] = PersonalisedPageRank(graph, alpha=alpha, directed=directed)
    return cache[key]


def select_ppr_documents(
    query: str,
    ranker: PersonalisedPageRank,
    *,
    exclude: Collection[str] = (),
    n: int = DEFAULT_BRIDGE_SLOTS,
    ranked: Sequence[tuple[str, float]] | None = None,
) -> list[tuple[str, float]]:
    """The ``n`` best-scoring documents outside ``exclude``, with their mass.

    No embedding is involved, so this can be run and scored without a model.
    ``ranked`` is the ranker's output for the query when it is already at hand.
    """
    skipped = set(exclude)
    chosen = []
    for document, mass in ranker.document_scores(query) if ranked is None else ranked:
        if document in skipped:
            continue
        chosen.append((document, mass))
        if len(chosen) >= n:
            break
    return chosen


@dataclass(frozen=True)
class PprRetrieval:
    base: tuple[Passage, ...]
    added: tuple[Passage, ...]
    documents: tuple[tuple[str, float], ...]

    @property
    def ranked_sources(self) -> list[str]:
        return [p.source for p in self.base] + [p.source for p in self.added]


def best_passage(
    index: TextIndex, document: str, query_vector: np.ndarray, rank: int
) -> Passage:
    """The chunk of ``document`` most similar to the query."""
    positions = [i for i, source in enumerate(index.sources) if source == document]
    if not positions:
        raise ValueError(f"{document} has no chunk in the text index")
    query = normalise_rows(np.asarray(query_vector).reshape(1, -1))[0]
    scores = index.vectors[positions] @ query
    best = int(np.argmax(scores))
    return index.passage_at(positions[best], float(scores[best]), rank)


def retrieve_with_ppr(
    query: str,
    index: TextIndex,
    ranker: PersonalisedPageRank,
    client: ModelClient,
    *,
    k: int = DEFAULT_BASE_K,
    n_added: int = DEFAULT_BRIDGE_SLOTS,
) -> PprRetrieval:
    """Dense top-``k`` plus the passages of the best PageRank-scored documents."""
    embedded = client.embed([query], model=index.metadata.embedding_model)
    query_vector = embedded.vectors[0]
    base = index.search_vector(query_vector, k)
    documents = select_ppr_documents(
        query, ranker, exclude={p.source for p in base}, n=n_added
    )
    added = tuple(
        best_passage(index, document, query_vector, len(base) + offset)
        for offset, (document, _) in enumerate(documents, 1)
    )
    return PprRetrieval(tuple(base), added, tuple(documents))

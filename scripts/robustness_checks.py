"""Checks on the HotpotQA results that need no model call.

``cap``      which questions could be completed with and without the limit of 20
             neighbours per node that +KGret applies in alphabetical order
``bm25``     the stored BM25 passages against a second BM25 written here
``cutoff``   paired judge differences with five generators, with only the
             answers that reached the old token limit left out, and with four
``gained``   judge accuracy on the questions each arm completes and dense top-5
             does not

    python scripts/robustness_checks.py cap artifacts/runs/robustness_cap.json

Each check is independent, so the four can run at the same time.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from text_set_report import CORPUS, ROOT, STAMPS, scorable, trace_files

from multimodal_graph_rag.evaluation.posthoc import load_trace
from multimodal_graph_rag.evaluation.statistics import (
    cluster_bootstrap_delta,
    sign_flip_test,
)
from multimodal_graph_rag.pipelines.evaluate import capped_records
from multimodal_graph_rag.retrieval.graph import (
    MIN_ENTITY_LENGTH,
    KnowledgeGraph,
    default_cache_path,
    load_graph,
)
from multimodal_graph_rag.retrieval.graph_expansion import MAX_NEIGHBOURS
from multimodal_graph_rag.retrieval.text import iter_corpus_chunks

RUNS = ROOT / "artifacts" / "runs"
# Written by ppr_completeness.py; holds the passages +KGret supplied.
RETRIEVAL = RUNS / "ppr_completeness_hotpotqa.json"
SETS = ("bridge", "comparison")
LEFT_OUT = "gemini-3.8-flash"
REFERENCE = "baseline"
K1, B, TOP_K = 1.5, 0.75, 5


@cache
def judged(trace: Path) -> list[dict[str, Any]]:
    """The fields of a trace that the judge comparisons need, read once."""
    fields = ("question_id", "system", "metrics", "output_tokens", "model_versions")
    return [{field: record[field] for field in fields} for record in load_trace(trace)]


def gold_of(question: Any) -> set[str]:
    return set(question.text_gold_sources or question.gold_sources)


def matched_nodes(graph: KnowledgeGraph, question: str) -> list[str]:
    """As ``KnowledgeGraph.match_entities``, with a substring test first."""
    query = question.lower()
    return [
        node
        for node in graph.graph.nodes
        if len(node) >= MIN_ENTITY_LENGTH
        and node in query
        and re.search(rf"\b{re.escape(node)}\b", query)
    ]


def candidate_articles(
    graph: KnowledgeGraph, nodes: list[str], limit: int | None
) -> set[str]:
    articles: set[str] = set()
    for node in nodes:
        articles |= graph.pages_of(node)
        for neighbour in sorted(graph.neighbours(node))[:limit]:
            articles |= graph.pages_of(neighbour)
    return articles


def neighbour_cap() -> dict[str, Any]:
    retrieval = json.loads(RETRIEVAL.read_text(encoding="utf-8"))
    graph = load_graph(CORPUS, default_cache_path(CORPUS, ROOT / "data" / "graphs"))
    report = {}
    for name in SETS:
        questions = scorable(name)
        stored = {row["question_id"]: row for row in retrieval[name]["outcomes"]}
        counts: Counter[str] = Counter()
        sizes: dict[str, list[int]] = {"with_limit": [], "without_limit": []}
        for question in questions:
            nodes = matched_nodes(graph, question.question)
            supplied = stored[question.id]["+KGret"]["sources"]
            base = set(supplied) - set(stored[question.id]["kgret_added"])
            counts["questions"] += 1
            counts["limit_applies"] += any(
                len(graph.neighbours(node)) > MAX_NEIGHBOURS for node in nodes
            )
            counts["completed_by_kgret"] += gold_of(question) <= set(supplied)
            for label, limit in (
                ("with_limit", MAX_NEIGHBOURS),
                ("without_limit", None),
            ):
                articles = candidate_articles(graph, nodes, limit)
                counts[f"both_gold_reachable_{label}"] += (
                    gold_of(question) <= base | articles
                )
                sizes[label].append(len(articles - base))
        report[name] = {
            **counts,
            "median_candidate_articles": {k: median(v) for k, v in sizes.items()},
        }
    return report


class PlainBM25:
    """BM25 from its published formula, sharing no code with the project's own."""

    def __init__(self, texts: list[str]) -> None:
        tokens = [self.tokens(text) for text in texts]
        self.size = len(tokens)
        lengths = np.array([len(t) for t in tokens], dtype=float)
        self.norm = K1 * (1 - B + B * lengths / lengths.mean())
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for position, words in enumerate(tokens):
            for word, frequency in Counter(words).items():
                self.postings[word].append((position, frequency))

    @staticmethod
    def tokens(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def top(self, query: str) -> list[int]:
        scores = np.zeros(self.size)
        for word in self.tokens(query):
            if word not in self.postings:
                continue
            positions, frequencies = np.array(self.postings[word]).T
            found = len(positions)
            weight = math.log(1 + (self.size - found + 0.5) / (found + 0.5))
            scores[positions] += (
                weight * frequencies * (K1 + 1) / (frequencies + self.norm[positions])
            )
        return list(np.lexsort((np.arange(self.size), -scores))[:TOP_K])


def bm25_check() -> dict[str, Any]:
    chunks = list(iter_corpus_chunks(CORPUS))
    ranker = PlainBM25([chunk.text for chunk in chunks])
    report = {}
    for name in SETS:
        trace = trace_files(RUNS, STAMPS, name, set())[0]
        stored = {
            record["question_id"]: [i["source"] for i in record["evidence"]["items"]]
            for record in load_trace(trace)
            if record["system"] == "bm25"
        }
        counts: Counter[str] = Counter()
        for question in scorable(name):
            mine = [chunks[i].source for i in ranker.top(question.question)]
            counts["questions"] += 1
            counts["identical_sources"] += mine == stored[question.id]
            counts["complete_stored"] += gold_of(question) <= set(stored[question.id])
            counts["complete_second"] += gold_of(question) <= set(mine)
        report[name] = dict(counts)
    return report


def judge_difference(name: str, arm: str, mode: str) -> dict[str, Any]:
    """Arm minus dense top-5 in judge accuracy, averaged over generators first."""
    excluded = {LEFT_OUT} if mode == "four_generators" else set()
    keep = [q.id for q in scorable(name)]
    cells: dict[str, list[int]] = defaultdict(list)
    dropped = 0
    for trace in trace_files(RUNS, STAMPS, name, excluded):
        records = judged(trace)
        verdict = {
            (r["question_id"], r["system"]): int(r["metrics"]["acc"]) for r in records
        }
        cut = set()
        if mode == "cut_off_left_out" and LEFT_OUT in trace.name:
            cut = {(r["question_id"], r["system"]) for r in capped_records(records)}
        for question_id in keep:
            pair = (question_id, arm), (question_id, REFERENCE)
            if cut.intersection(pair):
                dropped += 1
            else:
                cells[question_id].append(verdict[pair[0]] - verdict[pair[1]])
    differences = [float(np.mean(cells[key])) for key in keep if key in cells]
    estimate = cluster_bootstrap_delta(
        [[0.0]] * len(differences), [[d] for d in differences]
    )
    return {
        "delta": estimate.delta,
        "lower": estimate.lower,
        "upper": estimate.upper,
        "p": sign_flip_test(differences),
        "pairs_left_out": dropped,
        "questions": len(differences),
    }


def cutoff_sensitivity() -> dict[str, Any]:
    arms = {
        "bridge": ("+KGret", "+HippoRAG", "control:closed-book"),
        "comparison": ("+KGret", "+HippoRAG", "control:closed-book"),
        "cross": ("+KGret",),
    }
    modes = ("four_generators", "cut_off_left_out", "five_generators")
    return {
        name: {
            arm: {mode: judge_difference(name, arm, mode) for mode in modes}
            for arm in names
        }
        for name, names in arms.items()
    }


def newly_completed() -> dict[str, Any]:
    report: dict[str, Any] = {}
    for name in SETS:
        cells: dict[tuple[str, str], list[tuple[str, int, int]]] = defaultdict(list)
        for trace in trace_files(RUNS, STAMPS, name, {LEFT_OUT}):
            metrics = {
                (r["question_id"], r["system"]): r["metrics"] for r in judged(trace)
            }
            for (question_id, arm), mine in metrics.items():
                if arm not in ("+KGret", "+HippoRAG"):
                    continue
                other = metrics[question_id, REFERENCE]
                group = (
                    f"dense_{'complete' if other['complete'] else 'incomplete'}"
                    f"_arm_{'complete' if mine['complete'] else 'incomplete'}"
                )
                cells[arm, group].append(
                    (question_id, int(other["acc"]), int(mine["acc"]))
                )
        report[name] = {
            f"{arm} {group}": {
                "questions": len({q for q, _, _ in rows}),
                "dense_top5_accuracy": float(np.mean([a for _, a, _ in rows])),
                "arm_accuracy": float(np.mean([b for _, _, b in rows])),
            }
            for (arm, group), rows in sorted(cells.items())
        }
    return report


CHECKS = {
    "cap": neighbour_cap,
    "bm25": bm25_check,
    "cutoff": cutoff_sensitivity,
    "gained": newly_completed,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("check", choices=sorted(CHECKS))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = CHECKS[args.check]()
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

"""Gold completeness of the +PPR arm on stored HotpotQA questions, with no model call.

Each question's dense top-3 is read from a stored +KGret record (retrieval is
the same for every generator, which the script checks across the traces given).
The +PPR documents are then selected from the graph alone, with the same two
slots and the same exclusion of dense documents that +KGret has, so the result
is what the arm would hand a generator, apart from which chunk of each
document is shown. Dense top-5 and +KGret come from the same traces.

    python scripts/ppr_completeness.py \
        --set bridge data/questions/questions_hotpotqa_bridge.json <5 traces> \
        --set comparison data/questions/questions_hotpotqa_comparison.json <5 traces> \
        --output artifacts/runs/ppr_completeness_hotpotqa.json

``--set`` takes a label, a question file, and one or more traces. Selection
settings are fixed in advance (alpha 0.85, edges followed both ways); the
other settings are reported as a sensitivity check only. Each --set needs a
graph triple cache that already covers the corpus.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from multimodal_graph_rag.retrieval.graph import (
    KnowledgeGraph,
    default_cache_path,
    load_graph,
)
from multimodal_graph_rag.retrieval.ppr import (
    DEFAULT_ALPHA,
    PersonalisedPageRank,
    select_ppr_documents,
)
from multimodal_graph_rag.schemas import QuestionRecord, load_questions

PRIMARY = "alpha0.85-undirected"
SENSITIVITY = {
    "alpha0.5-undirected": {"alpha": 0.5, "directed": False},
    "alpha0.85-directed": {"alpha": DEFAULT_ALPHA, "directed": True},
}
ADDED_SLOTS = 2
DENSE_REASON = "dense"


def stored_retrieval(
    traces: Sequence[str | Path], question_ids: set[str]
) -> tuple[dict[str, dict[str, list[str]]], dict[str, int]]:
    """Text sources per question and system, by majority over the traces.

    The query embedding comes back from the API with small differences between
    calls, so a near-tie in the ranking can order two passages differently in
    two traces; the commonest ordering is kept (the first trace's on a tie) and
    the number of disagreements is returned.
    """
    seen: dict[tuple[str, str], list[tuple[str, ...]]] = {}
    for trace in traces:
        with Path(trace).open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["system"] not in ("baseline", "+KGret", "dense-top3"):
                    continue
                if row["question_id"] not in question_ids:
                    continue
                text = [
                    item
                    for item in row["evidence"]["items"]
                    if item["modality"] == "text"
                ]
                key = (row["question_id"], row["system"])
                seen.setdefault(key, []).append(tuple(item["source"] for item in text))
                seen.setdefault((key[0], f"{key[1]}:dense"), []).append(
                    tuple(
                        item["source"]
                        for item in text
                        if item["selection_reason"] == DENSE_REASON
                    )
                )
    found: dict[str, dict[str, list[str]]] = {}
    disagreements = {"retrievals_differing": 0, "question_arms_affected": 0}
    for (question_id, name), values in seen.items():
        counts = Counter(values)
        top = max(counts.values())
        chosen = next(value for value in values if counts[value] == top)
        found.setdefault(question_id, {})[name] = list(chosen)
        if len(counts) > 1 and not name.endswith(":dense"):
            disagreements["question_arms_affected"] += 1
            disagreements["retrievals_differing"] += len(values) - top
    return found, disagreements


def complete(sources: Sequence[str], golds: Sequence[str]) -> bool:
    return all(gold in sources for gold in golds)


def selection_for(
    question: QuestionRecord,
    stored: Mapping[str, list[str]],
    ranker: PersonalisedPageRank,
    seeds: Sequence[str],
) -> dict[str, Any]:
    base = stored["+KGret:dense"]
    ranked = ranker.document_scores(question.question, seeds=seeds)
    chosen = select_ppr_documents(
        question.question, ranker, exclude=set(base), n=ADDED_SLOTS, ranked=ranked
    )
    documents = [document for document, _ in chosen]
    only = [document for document, _ in ranked]
    return {
        "documents": documents,
        "mass": [round(mass, 6) for _, mass in chosen],
        "sources": [*base, *documents],
        "ppr_only_top5": only[: len(base) + ADDED_SLOTS],
    }


def analyse(
    label: str,
    questions: Sequence[QuestionRecord],
    traces: Sequence[str],
    graph: KnowledgeGraph,
) -> dict[str, Any]:
    stored, disagreements = stored_retrieval(traces, {q.id for q in questions})
    absent = [q.id for q in questions if q.id not in stored]
    if absent:
        raise ValueError(f"{label}: no stored retrieval for {absent[:3]}")
    rankers = {PRIMARY: PersonalisedPageRank(graph)}
    rankers.update(
        {
            name: PersonalisedPageRank(graph, **kwargs)
            for name, kwargs in SENSITIVITY.items()
        }
    )
    rows = []
    tally: dict[str, Counter[str]] = {
        name: Counter()
        for name in (
            "dense-top3",
            "dense-top5",
            "+KGret",
            "+PPR",
            "+PPR-only-top5",
            *(f"+PPR[{name}]" for name in SENSITIVITY),
        )
    }
    paired = Counter()
    for count, question in enumerate(questions, 1):
        golds = question.text_gold_sources or question.gold_sources
        record = stored[question.id]
        arms: dict[str, list[str]] = {
            "dense-top3": record["dense-top3"],
            "dense-top5": record["baseline"],
            "+KGret": record["+KGret"],
        }
        tally["+KGret"]["base_differs_from_dense_top3"] += (
            record["dense-top3"] != record["+KGret:dense"]
        )
        seeds = rankers[PRIMARY].seeds(question.question)
        selected = selection_for(question, record, rankers[PRIMARY], seeds)
        arms["+PPR"] = selected["sources"]
        arms["+PPR-only-top5"] = selected["ppr_only_top5"]
        for name in SENSITIVITY:
            arms[f"+PPR[{name}]"] = selection_for(
                question, record, rankers[name], seeds
            )["sources"]
        row: dict[str, Any] = {
            "question_id": question.id,
            "gold_sources": list(golds),
            "ppr_documents": selected["documents"],
            "ppr_mass": selected["mass"],
        }
        for name, sources in arms.items():
            flags = [gold in sources for gold in golds]
            tally[name]["questions"] += 1
            tally[name]["complete"] += all(flags)
            tally[name]["any_gold"] += any(flags)
            tally[name]["passages"] += len(sources)
            row[name] = {"sources": sources, "complete": all(flags)}
        kgret_added = arms["+KGret"][len(record["+KGret:dense"]) :]
        row["kgret_added"] = kgret_added
        paired[
            (
                f"both_{'complete' if row['+PPR']['complete'] else 'incomplete'}"
                if row["+PPR"]["complete"] == row["+KGret"]["complete"]
                else "ppr_only"
                if row["+PPR"]["complete"]
                else "kgret_only"
            )
        ] += 1
        tally["+PPR"]["short_of_slots"] += len(selected["documents"]) < ADDED_SLOTS
        tally["+KGret"]["short_of_slots"] += len(kgret_added) < ADDED_SLOTS
        tally["+PPR"]["same_added_as_kgret"] += set(selected["documents"]) == set(
            kgret_added
        )
        rows.append(row)
        if count % 25 == 0:
            print(f"  {label}: {count}/{len(questions)} questions")
    summary = {
        name: {
            **{key: value for key, value in counts.items() if key != "passages"},
            "mean_passages": round(counts["passages"] / counts["questions"], 2),
        }
        for name, counts in tally.items()
    }
    return {
        "summary": summary,
        "stored_retrieval_disagreements": disagreements,
        "ppr_vs_kgret_complete": dict(paired),
        "outcomes": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--set",
        dest="sets",
        action="append",
        nargs="+",
        metavar=("LABEL", "QUESTIONS"),
        required=True,
        help="label, question file, then the traces holding its stored retrieval",
    )
    parser.add_argument("--corpus-dir", default="hotpotqa_corpus")
    parser.add_argument("--graphs-dir", default="data/graphs")
    parser.add_argument("--limit", type=int, help="first N questions of each set")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"{output} exists; give a new file name")
    graph = load_graph(
        args.corpus_dir, default_cache_path(args.corpus_dir, args.graphs_dir)
    )
    report: dict[str, Any] = {
        "design": {
            "alpha": DEFAULT_ALPHA,
            "walk": "edges followed both ways",
            "seeds": "graph nodes matched in the question, as +KGret does",
            "added_slots": ADDED_SLOTS,
            "document_score": "sum of PageRank over the entities a document mentions",
            "sensitivity": SENSITIVITY,
            "graph": {
                "nodes": graph.node_count,
                "edges": graph.edge_count,
            },
        }
    }
    for label, questions_path, *traces in args.sets:
        if not traces:
            raise SystemExit(f"--set {label} names no trace")
        questions = load_questions(questions_path)[: args.limit]
        report[label] = analyse(label, questions, traces, graph)
        print(label, json.dumps(report[label]["summary"], indent=1))
        print(label, report[label]["ppr_vs_kgret_complete"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

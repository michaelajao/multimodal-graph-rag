"""Where CLIP ranks the gold crop, over every crop and within the question's paper.

    python scripts/image_scope_retrieval.py artifacts/runs/image_scope_retrieval.json

Embeds each question with the local CLIP text encoder and scores it against the
cached crop index (no model is called over the network). For the screened and the
caption-flagged SPIQA sets it reports how often the gold crop ranks first, and in
the top three and five, when the search covers all crops (the retrieval of the
reported runs) and when it covers only the crops of the paper the question was
written on. For the screened and flagged sets it also checks that the global rank
one agrees with the crop the stored pixel traces sent.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from multimodal_graph_rag.evaluation.multimodal import gold_sent
from multimodal_graph_rag.retrieval.visual import ClipImageIndex
from multimodal_graph_rag.schemas import QuestionRecord, load_questions

IMAGE_DIR = Path("spiqa_images")
CACHE_DIR = Path(".cache")
RUNS = Path("artifacts/runs")
PIXELS = "+multimodal"
SETS = {
    "screened": {
        "questions": Path("data/questions/questions_spiqa_native_primary.json"),
        "stem": "questions_spiqa_native_primary",
        "stamps": {
            "llama4-scout": "20261103_195807",
            "gpt-6-luna": "20261103_195822",
            "gemma-4-31b": "20261103_195837",
            "gemini-3.8-flash": "20261103_195852",
        },
    },
    "flagged": {
        "questions": Path("data/questions/questions_spiqa_native_flagged.json"),
        "stem": "questions_spiqa_native_flagged",
        "stamps": {
            "llama4-scout": "20261103_222849",
            "gpt-6-luna": "20261103_222901",
            "gemma-4-31b": "20261103_224510",
            "gemini-3.8-flash": "20261103_222916",
        },
    },
}


def ranks(
    index: ClipImageIndex, questions: list[QuestionRecord]
) -> list[dict[str, Any]]:
    """Gold crop rank per question over all crops and within its own paper."""
    scores = np.stack(
        [index.vectors @ index.query_vector(q.question)[0] for q in questions]
    )
    rows = []
    for row, question in zip(scores, questions, strict=True):
        gold = question.gold_sources[0]
        paper = str(question.metadata["paper_id"])
        position = index.names.index(gold)
        own = index.positions_with_prefix(f"{paper}-")
        if position not in own:
            raise SystemExit(f"{gold} is not among the crops of paper {paper}")
        rows.append(
            {
                "question_id": question.id,
                "paper_id": paper,
                "gold": gold,
                "paper_crops": int(own.size),
                "global_rank": int(1 + np.count_nonzero(row > row[position])),
                "global_ties": int(np.count_nonzero(row == row[position]) - 1),
                "paper_rank": int(1 + np.count_nonzero(row[own] > row[position])),
                "paper_ties": int(np.count_nonzero(row[own] == row[position]) - 1),
            }
        )
    return rows


def summarise(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = np.array([row[field] for row in rows])
    return {
        "top1": int(np.count_nonzero(values <= 1)),
        "top3": int(np.count_nonzero(values <= 3)),
        "top5": int(np.count_nonzero(values <= 5)),
        "mean_reciprocal_rank": float((1 / values).mean()),
        "median_rank": float(np.median(values)),
    }


def report_set(
    index: ClipImageIndex, name: str, spec: dict[str, Any]
) -> dict[str, Any]:
    questions = load_questions(spec["questions"])
    rows = ranks(index, questions)
    traces = sorted(
        RUNS / f"trace_{spec['stem']}_{generator}_{stamp}.jsonl"
        for generator, stamp in spec["stamps"].items()
    )
    sent = gold_sent(traces, questions, PIXELS)
    first = np.array([row["global_rank"] == 1 for row in rows])
    papers = {row["paper_id"] for row in rows}
    paper_crops = [row["paper_crops"] for row in rows]
    return {
        "questions": len(rows),
        "papers": len(papers),
        "crops_in_index": index.size,
        "median_crops_per_question_paper": float(np.median(paper_crops)),
        "questions_whose_paper_has_one_crop": int(
            np.count_nonzero(np.array(paper_crops) == 1)
        ),
        "questions_whose_paper_has_three_or_fewer_crops": int(
            np.count_nonzero(np.array(paper_crops) <= 3)
        ),
        "global": summarise(rows, "global_rank"),
        "same_paper": summarise(rows, "paper_rank"),
        "ties_at_gold_score": {
            "global": int(sum(row["global_ties"] > 0 for row in rows)),
            "same_paper": int(sum(row["paper_ties"] > 0 for row in rows)),
        },
        "stored_traces": {
            "gold_sent_by_pixels": int(sent.sum()),
            "agrees_with_global_rank_one": bool((sent == first).all()),
        },
        "per_question": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    index = ClipImageIndex.build(IMAGE_DIR, cache_dir=CACHE_DIR)
    report = {
        "retriever": index.metadata.retriever,
        "image_index_fingerprint": index.metadata.fingerprint,
        **{name: report_set(index, name, spec) for name, spec in SETS.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name in SETS:
        entry = report[name]
        print(
            f"{name} (n={entry['questions']}, {entry['papers']} papers): "
            f"global top1 {entry['global']['top1']} top3 {entry['global']['top3']} "
            f"top5 {entry['global']['top5']}; same paper top1 "
            f"{entry['same_paper']['top1']} top3 {entry['same_paper']['top3']} "
            f"top5 {entry['same_paper']['top5']}; traces agree: "
            f"{entry['stored_traces']['agrees_with_global_rank_one']} "
            f"(sent {entry['stored_traces']['gold_sent_by_pixels']})"
        )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

"""The results the paper reports on the text sets, for a chosen set of generators.

    python scripts/text_set_report.py artifacts/runs artifacts/runs/text_sets_4gen \
        --exclude gemini-3.8-flash

No model is called. The HotpotQA and SPIQA cross-paper traces and their stored
verdicts are read from the runs folder. The output folder receives the pooled
reports (same format as ``rag pooled-analysis`` followed by ``rag
holm-family``, so ``hotpotqa_table_rows.py`` reads them), and
``text_set_report.json`` with the H2 contrast, the evidence states, the judge
checks, faithfulness, cost and token counts. Without ``--exclude`` it covers all
five generators.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
from text_set_checks import declining_replies, judge_checks

from multimodal_graph_rag.evaluation.answer_match import normalise_answer
from multimodal_graph_rag.evaluation.multimodal import gain_difference
from multimodal_graph_rag.evaluation.pooled import (
    adjust_family,
    compare,
    load_outcomes,
)
from multimodal_graph_rag.evaluation.posthoc import (
    JudgementStore,
    assign_states,
    judgements_path,
    load_trace,
    primary_accuracy,
)
from multimodal_graph_rag.evaluation.statistics import wilson_interval
from multimodal_graph_rag.schemas import load_questions

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "data" / "questions"
CORPUS = ROOT / "hotpotqa_corpus"
FILES = {
    "bridge": "questions_hotpotqa_bridge",
    "comparison": "questions_hotpotqa_comparison",
    "cross": "questions_spiqa_multihop_cross",
}
STAMPS = {
    "bridge": {
        "llama4-scout": "20261021_165636",
        "gpt-6-luna": "20261021_171837",
        "gemma-4-31b": "20261021_191110",
        "gemini-3.8-flash": "20261021_171920",
        "qwen3.8-max": "20261021_171940",
    },
    "comparison": {
        "llama4-scout": "20261022_003832",
        "gpt-6-luna": "20261022_003849",
        "gemma-4-31b": "20261022_003908",
        "gemini-3.8-flash": "20261022_003936",
        "qwen3.8-max": "20261022_003952",
    },
    "cross": {
        "llama4-scout": "20261022_054531",
        "gpt-6-luna": "20261022_054548",
        "gemma-4-31b": "20261022_054608",
        "gemini-3.8-flash": "20261022_054630",
        "qwen3.8-max": "20261022_054650",
    },
}
# The short-answer rerun, which Qwen 3.8 Max was not part of.
SHORT_STAMPS = {
    "bridge": {
        "llama4-scout": "20261204_002656",
        "gpt-6-luna": "20261204_002712",
        "gemma-4-31b": "20261204_002728",
        "gemini-3.8-flash": "20261204_003218",
    },
    "comparison": {
        "llama4-scout": "20261204_002800",
        "gpt-6-luna": "20261204_002816",
        "gemma-4-31b": "20261204_002832",
        "gemini-3.8-flash": "20261204_002848",
    },
}
SPLITS = [("+KGret", "baseline"), ("+KG", "dense-top3"), ("+HippoRAG", "baseline")]
MEASURES = ("em", "f1", "contains", "acc")


def trace_files(
    runs: Path, stamps: dict[str, dict[str, str]], name: str, exclude: set[str]
) -> list[Path]:
    paths = [
        runs / f"trace_{FILES[name]}_{generator}_{stamp}.jsonl"
        for generator, stamp in stamps[name].items()
        if generator not in exclude
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit(f"missing traces: {missing}")
    return paths


def scorable(name: str) -> list[Any]:
    questions = load_questions(QUESTIONS / f"{FILES[name]}.json")
    return [q for q in questions if normalise_answer(q.answer)]


def h2_contrast(bridge: Any, comparison: Any) -> dict[str, Any]:
    def gain(outcomes: Any, measure: str) -> np.ndarray:
        arrays = outcomes.values
        return (arrays["+KGret"][measure] - arrays["baseline"][measure]).mean(axis=1)

    return {
        measure: gain_difference(gain(bridge, measure), gain(comparison, measure))
        for measure in ("em", "contains", "acc")
    }


def states(traces: list[Path], questions: list[Any]) -> dict[str, Any]:
    """Counts of each state per system, pooled and per generator, and the bounds.

    An answer is correct when the primary judge accepts it, as in every table.
    """
    by_id = {q.id: q for q in questions}
    available = {p.name for p in CORPUS.iterdir()}
    pooled: dict[str, Counter] = defaultdict(Counter)
    per_generator: dict[str, dict[str, dict[str, int]]] = {}
    upper: Counter = Counter()
    upper_closed_book: Counter = Counter()
    closed_book_too: Counter = Counter()
    for trace in traces:
        records = load_trace(trace)
        generator = next(iter(records[0]["model_versions"]))
        rows = assign_states(
            records,
            by_id,
            JudgementStore(judgements_path(trace)),
            available_sources=available,
            correctness="primary",
        )
        closed_book = {
            r["question_id"]: primary_accuracy(r)
            for r in records
            if r["system"] == "control:closed-book"
        }
        own: dict[str, Counter] = defaultdict(Counter)
        for row in rows:
            own[row["system"]][row["state"]] += 1
            if row["state"] == "non_gold_supported_answer":
                closed_book_too[row["system"]] += closed_book[row["question_id"]]
            pooled[row["system"]][row["state"]] += 1
            if row["correct"] and row["gold_received"] == row["gold_required"]:
                upper[row["system"]] += 1
                if row["state"] == "closed_book_answer":
                    upper_closed_book[row["system"]] += 1
        per_generator[generator] = {system: dict(c) for system, c in own.items()}
    return {
        "pooled": {system: dict(counts) for system, counts in pooled.items()},
        "per_generator": per_generator,
        "state_3_also_closed_book": dict(closed_book_too),
        "correct_with_all_gold": dict(upper),
        "correct_with_all_gold_in_state_4": dict(upper_closed_book),
    }


def faithfulness(records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    def rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        faithful = sum(int(r["metrics"]["faith"]) for r in rows)
        low, high = wilson_interval(faithful, len(rows))
        return {
            "faithful": faithful,
            "n": len(rows),
            "rate": faithful / len(rows),
            "wilson95": [low, high],
        }

    kept = {
        name: [r for r in rows if not r["system"].startswith("control:")]
        for name, rows in records.items()
    }
    every = [r for rows in kept.values() for r in rows]
    return {
        **{name: rate(rows) for name, rows in kept.items()},
        "by_system": {
            system: rate([r for r in every if r["system"] == system])
            for system in sorted({r["system"] for r in every})
        },
    }


def cost_and_tokens(records: list[dict[str, Any]]) -> dict[str, Any]:
    systems = sorted({r["system"] for r in records})
    generators = sorted({g for r in records for g in r["model_versions"]})
    return {
        "input_tokens": {
            s: mean(r["input_tokens"] for r in records if r["system"] == s)
            for s in systems
        },
        "median_latency_ms": {
            s: median(r["latency_ms"] for r in records if r["system"] == s)
            for s in systems
        },
        "dense_top5_cost_usd": {
            g: sum(
                r["cost_usd"]
                for r in records
                if r["system"] == "baseline" and g in r["model_versions"]
            )
            for g in generators
        },
    }


def pooled_reports(
    runs: Path, exclude: set[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    outcomes = {}
    for name in FILES:
        paths = trace_files(runs, STAMPS, name, exclude)
        outcomes[name] = load_outcomes(paths, scorable(name))
        splits = [] if name == "cross" else SPLITS
        reports[name] = compare(outcomes[name], "baseline", splits=splits)
        if name != "cross":
            reports[f"{name}_ref_top3"] = compare(outcomes[name], "dense-top3")
            short = load_outcomes(
                trace_files(runs, SHORT_STAMPS, name, exclude), scorable(name)
            )
            reports[f"{name}_short"] = compare(short, "baseline")
            original = load_outcomes(
                trace_files(runs, STAMPS, name, exclude | {"qwen3.8-max"}),
                scorable(name),
            )
            reports[f"{name}_short"]["original_prompt_same_generators"] = {
                system: {m: float(original.values[system][m].mean()) for m in MEASURES}
                for system in short.systems
            }
    adjust_family([reports["bridge"], reports["comparison"]])
    adjust_family([reports["bridge_short"], reports["comparison_short"]])
    return reports, outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, help="the artifacts/runs directory")
    parser.add_argument("output", type=Path, help="folder for the reports")
    parser.add_argument("--exclude", action="append", default=[], metavar="GENERATOR")
    args = parser.parse_args()
    exclude = set(args.exclude)
    unknown = exclude - set(STAMPS["bridge"])
    if unknown:
        raise SystemExit(f"not a generator of the text sets: {sorted(unknown)}")
    args.output.mkdir(parents=True, exist_ok=True)

    reports, outcomes = pooled_reports(args.runs, exclude)
    for name, report in reports.items():
        path = args.output / f"pooled_{name}.json"
        path.write_text(json.dumps(report, indent=1), encoding="utf-8")

    hotpotqa = ("bridge", "comparison")
    traces = {n: trace_files(args.runs, STAMPS, n, exclude) for n in FILES}
    records = {n: [r for t in traces[n] for r in load_trace(t)] for n in FILES}
    text = {n: records[n] for n in hotpotqa}
    questions = {n: {q.id: q for q in scorable(n)} for n in hotpotqa}
    document = {
        "generators": reports["bridge"]["generators"],
        "h2_contrast": h2_contrast(outcomes["bridge"], outcomes["comparison"]),
        "states": {n: states(traces[n], scorable(n)) for n in hotpotqa},
        "faithfulness": faithfulness(text),
        "judge_checks": judge_checks(traces, questions, outcomes),
        "declining_replies": declining_replies(text, questions, outcomes),
        "cost": {n: cost_and_tokens(records[n]) for n in hotpotqa},
    }
    path = args.output / "text_set_report.json"
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")
    print(f"{len(reports)} pooled reports and {path}")


if __name__ == "__main__":
    main()

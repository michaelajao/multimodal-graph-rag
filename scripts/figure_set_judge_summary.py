"""Summary of the figure-set faithfulness, adjudication and caption sufficiency verdicts.

    python scripts/figure_set_judge_summary.py artifacts/runs \
        artifacts/runs/figure_faithfulness_summary.json

Joins the GPT-6.1 Sol ``second-faithfulness`` verdicts (a stratified 20% of the
``+multimodal`` and ``control:oracle-image`` outputs of every figure-set trace) to
their trace records and writes the rates the manuscript reports: by set and arm,
by generator, GPT-6 Luna against the other three generators, and two exploratory
splits (by primary accuracy and by whether gold evidence reached the generator).
It also counts how often the adjudicator kept the primary accuracy verdict and
reads the caption-arm sufficiency shares from the evidence-state files. Intervals
are Wilson 95%. Nothing here is a significance test.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from multimodal_graph_rag.evaluation.posthoc import (
    gold_received,
    judgements_path,
    load_trace,
    primary_accuracy,
)
from multimodal_graph_rag.evaluation.statistics import wilson_interval
from multimodal_graph_rag.schemas import load_questions

QUESTIONS = Path("data/questions")
ARMS = ("+multimodal", "control:oracle-image")
LUNA = "gpt-6-luna"
SETS: dict[str, dict[str, Any]] = {
    "screened_pixels": {
        "questions": "questions_spiqa_native_primary.json",
        "stem": "questions_spiqa_native_primary",
        "stamps": {
            "llama4-scout": "20261103_195807",
            "gpt-6-luna": "20261103_195822",
            "gemma-4-31b": "20261103_195837",
            "gemini-3.8-flash": "20261103_195852",
        },
    },
    "flagged_pixels": {
        "questions": "questions_spiqa_native_flagged.json",
        "stem": "questions_spiqa_native_flagged",
        "stamps": {
            "llama4-scout": "20261103_222849",
            "gpt-6-luna": "20261103_222901",
            "gemma-4-31b": "20261103_224510",
            "gemini-3.8-flash": "20261103_222916",
        },
    },
    "screened_captions": {
        "questions": "questions_spiqa_native_primary.json",
        "stem": "questions_spiqa_native_primary_captions",
        "stamps": {
            "llama4-scout": "20261104_010230",
            "gpt-6-luna": "20261104_010245",
            "gemma-4-31b": "20261104_010300",
            "gemini-3.8-flash": "20261104_010315",
        },
    },
    "flagged_captions": {
        "questions": "questions_spiqa_native_flagged.json",
        "stem": "questions_spiqa_native_flagged_captions",
        "stamps": {
            "llama4-scout": "20261118_232013",
            "gpt-6-luna": "20261118_232029",
            "gemma-4-31b": "20261118_232044",
            "gemini-3.8-flash": "20261118_232100",
        },
    },
    "publaynet_pixels": {
        "questions": "questions_publaynet_figures.json",
        "stem": "questions_publaynet_figures",
        "stamps": {
            "llama4-scout": "20261104_010239",
            "gpt-6-luna": "20261104_010254",
            "gemma-4-31b": "20261104_010309",
            "gemini-3.8-flash": "20261104_010325",
        },
    },
}
STATE_FILES = {
    "screened_captions": "evidence_states_spiqa_captions",
    "flagged_captions": "evidence_states_spiqa_flagged_captions",
}


def rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    faithful = sum(r["faithful"] for r in rows)
    if not total:
        return {"n": 0, "faithful": 0, "rate": None, "wilson95": None}
    low, high = wilson_interval(faithful, total)
    return {
        "n": total,
        "faithful": faithful,
        "rate": round(faithful / total, 4),
        "wilson95": [round(low, 4), round(high, 4)],
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def collect(runs: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One row per faithfulness verdict, and the adjudication counts by set."""
    rows: list[dict[str, Any]] = []
    adjudication: dict[str, Any] = {}
    for name, spec in SETS.items():
        questions = {q.id: q for q in load_questions(QUESTIONS / spec["questions"])}
        kept = total = 0
        for generator, stamp in spec["stamps"].items():
            trace = runs / f"trace_{spec['stem']}_{generator}_{stamp}.jsonl"
            records = {
                (r["question_id"], r["system"]): r
                for r in load_trace(trace)
                if not r.get("error")
            }
            entries = read_jsonl(judgements_path(trace))
            keys = [e["key"] for e in entries]
            if len(keys) != len(set(keys)):
                raise SystemExit(f"duplicate keys in {judgements_path(trace).name}")
            for entry in entries:
                record = records[(entry["question_id"], entry["system"])]
                if entry["pass"] == "adjudicate":
                    total += 1
                    kept += entry["value"] == primary_accuracy(record)
                if entry["pass"] != "second-faithfulness":
                    continue
                if entry["judge"] != "gpt-6.1-sol" or entry["value"] not in (0, 1):
                    raise SystemExit(f"unexpected faithfulness entry {entry['key']}")
                rows.append(
                    {
                        "set": name,
                        "generator": generator,
                        "arm": entry["system"],
                        "faithful": entry["value"],
                        "correct": primary_accuracy(record),
                        "gold": gold_received(record, questions[entry["question_id"]]),
                    }
                )
        adjudication[name] = {"disagreements": total, "primary_kept": kept}
    return rows, adjudication


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "by_set": {},
        "by_set_arm": {},
        "by_generator": {},
        "luna_vs_other_three": {},
        "by_primary_accuracy": {},
        "by_gold_received": {},
    }
    for name in SETS:
        here = [r for r in rows if r["set"] == name]
        out["by_set"][name] = rate(here)
        out["by_set_arm"][name] = {
            arm: rate([r for r in here if r["arm"] == arm]) for arm in ARMS
        }
        out["by_generator"][name] = {
            g: rate([r for r in here if r["generator"] == g])
            for g in SETS[name]["stamps"]
        }
        out["luna_vs_other_three"][name] = {
            LUNA: rate([r for r in here if r["generator"] == LUNA]),
            "other_three_pooled": rate([r for r in here if r["generator"] != LUNA]),
        }
        out["by_primary_accuracy"][name] = {
            arm: {
                "correct": rate([r for r in here if r["arm"] == arm and r["correct"]]),
                "incorrect": rate(
                    [r for r in here if r["arm"] == arm and not r["correct"]]
                ),
            }
            for arm in ARMS
        }
        out["by_gold_received"][name] = {
            "gold_received_ge1": rate([r for r in here if r["gold"] >= 1]),
            "gold_received_0": rate([r for r in here if r["gold"] == 0]),
        }
    out["luna_vs_other_three"]["all_sets_pooled"] = {
        LUNA: rate([r for r in rows if r["generator"] == LUNA]),
        "other_three_pooled": rate([r for r in rows if r["generator"] != LUNA]),
    }
    cells = [
        (name, arm, cell["correct"], cell["incorrect"])
        for name, arms in out["by_primary_accuracy"].items()
        for arm, cell in arms.items()
        if cell["correct"]["n"] and cell["incorrect"]["n"]
    ]
    gaps = [
        (name, arm, round(c["rate"] - i["rate"], 4), c["n"], i["n"])
        for name, arm, c, i in cells
    ]
    out["by_primary_accuracy_cells"] = {
        "cells_with_both": len(cells),
        "correct_higher": sorted(g for g in gaps if g[2] > 0),
        "correct_lower": sorted(g for g in gaps if g[2] < 0),
        "smallest_cell_n": min(min(g[3], g[4]) for g in gaps),
        "largest_cell_n": max(max(g[3], g[4]) for g in gaps),
    }
    scout = [out["by_generator"][s]["llama4-scout"]["rate"] for s in SETS]
    others = [
        cell["rate"]
        for s in SETS
        for g, cell in out["by_generator"][s].items()
        if g != "llama4-scout"
    ]
    sizes = [cell["n"] for s in SETS for cell in out["by_generator"][s].values()]
    out["generator_ranges"] = {
        "llama4-scout": [min(scout), max(scout)],
        "other_three": [min(others), max(others)],
        "answers_per_generator_and_set": [min(sizes), max(sizes)],
    }
    return out


def caption_states(runs: Path) -> dict[str, Any]:
    """Correct counts and the sufficiency share of the caption arms, by verdict rule."""
    out: dict[str, Any] = {}
    for name, stem in STATE_FILES.items():
        out[name] = {}
        for label, suffix in (("primary", ""), ("adjudicated", "_adjudicated")):
            with (runs / f"{stem}{suffix}.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            states = Counter((r["system"], r["state"]) for r in rows)
            correct = Counter(r["system"] for r in rows if r["correct"] == "1")
            answers = Counter(r["system"] for r in rows)
            sufficient = states[("+multimodal", "non_gold_supported_answer")]
            without_gold = sufficient + states[("+multimodal", "unsupported_answer")]
            out[name][label] = {
                "answers": dict(answers),
                "correct": dict(correct),
                "accuracy": {
                    arm: round(correct[arm] / answers[arm], 4) for arm in answers
                },
                "correct_without_gold": without_gold,
                "judged_sufficient": sufficient,
                "sufficient_share": round(sufficient / without_gold, 4),
            }
    return out


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    runs, output = Path(sys.argv[1]), Path(sys.argv[2])
    rows, adjudication = collect(runs)
    report = {
        "source": {
            "pass": "second-faithfulness",
            "judge": "gpt-6.1-sol",
            "note": (
                "Stratified 20% sample per trace over +multimodal and "
                "control:oracle-image. Wilson 95% intervals. No significance tests."
            ),
            "script": "scripts/figure_set_judge_summary.py",
        },
        "total_entries": len(rows),
        "faithfulness": summarise(rows),
        "adjudication_figure_sets": {
            **adjudication,
            "all": {
                key: sum(a[key] for a in adjudication.values())
                for key in ("disagreements", "primary_kept")
            },
        },
        "caption_arm_states": caption_states(runs),
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output} ({len(rows)} faithfulness verdicts)")


if __name__ == "__main__":
    main()

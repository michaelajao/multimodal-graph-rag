"""Checks of the HotpotQA text judge, for ``text_set_report.py``.

Agreement with answer containment and exact match, with a second judge, and with
the judge itself on repeated calls, and the verdicts on replies that open by
declining to answer. Everything is read from stored traces and verdicts.
"""

import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from multimodal_graph_rag.evaluation.answer_match import (
    contains_reference,
    exact_match,
    normalise_answer,
)
from multimodal_graph_rag.evaluation.posthoc import (
    JudgementStore,
    judgements_path,
    load_trace,
)

NOUN = (
    r"(?:contexts?|texts?|passages?|documents?|information|excerpts?|sources?"
    r"|articles?|evidence)"
)
LEAD_IN = re.compile(
    rf"^(?:based on|according to|from|in|per) (?:the )?(?:provided |given )?{NOUN}"
    r"(?: provided| given)?,? *"
)
DECLINE = re.compile(
    r"^(?:i (?:do not|don't) know"
    r"|i(?: am|'m) (?:not sure|unsure|unable)"
    r"|i (?:cannot|can't|could not|couldn't) "
    r"(?:determine|answer|find|say|tell|identify|confirm|verify)"
    rf"|(?:the )?(?:provided |given |supplied )?{NOUN}(?: provided| given)? "
    r"(?:does not|doesn't|do not|don't|did not|didn't|is not|isn't|are not|aren't"
    r"|is insufficient|contains no|has no|provides no|lacks|gives no)"
    r"|there (?:is|are) (?:no|not enough|insufficient) "
    r"(?:information|mention|evidence|data|context)"
    r"|(?:not enough|insufficient|no) (?:information|context|evidence)"
    r"|it is (?:not (?:possible|clear|stated|specified|mentioned)|unclear|impossible)"
    r"|(?:it|this) cannot be (?:determined|answered))"
)


def opens_by_declining(answer: str) -> bool:
    text = answer.strip().lower().replace("’", "'").replace("*", "")
    return bool(DECLINE.match(LEAD_IN.sub("", text, count=1)))


def kappa(pairs: list[tuple[int, int]]) -> dict[str, float]:
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    p, q = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    chance = p * q + (1 - p) * (1 - q)
    return {"n": n, "agree": observed, "kappa": (observed - chance) / (1 - chance)}


def largest_shift(
    outcomes: Any, changed: dict[tuple[str, str, str], int]
) -> dict[str, float]:
    """Largest move of a pooled paired difference when verdicts are replaced."""
    shift = {}
    for system in outcomes.systems:
        moved = 0.0
        for (question, name, generator), value in changed.items():
            if name == system and generator in outcomes.generators:
                i = outcomes.questions.index(question)
                j = outcomes.generators.index(generator)
                moved += value - outcomes.values[system]["acc"][i, j]
        shift[system] = moved / outcomes.values[system]["acc"].size
    values = np.array(list(shift.values()))
    reference = shift["baseline"]
    return {
        "any_pair": float(values.max() - values.min()),
        "against_dense_top5": float(np.abs(values - reference).max()),
    }


def judge_checks(
    traces: dict[str, list[Path]],
    questions: dict[str, dict[str, Any]],
    outcomes: dict[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, by_id in questions.items():
        judge_contains, judge_em, second = [], [], []
        same = total = flipped = sampled = empty = 0
        adjudicated: Counter = Counter()
        replaced: dict[tuple[str, str, str], int] = {}
        for trace in traces[name]:
            store = JudgementStore(judgements_path(trace))
            seconds, third = store.values("second-accuracy"), store.values("adjudicate")
            repeats = store.values("stability")
            for record in load_trace(trace):
                key = (record["question_id"], record["system"])
                verdict = int(record["metrics"]["acc"])
                reference = by_id[key[0]].answer
                if normalise_answer(record["answer"]):
                    contained = int(contains_reference(record["answer"], reference))
                    judge_contains.append((verdict, contained))
                    judge_em.append(
                        (verdict, int(exact_match(record["answer"], reference)))
                    )
                    if key in repeats:
                        votes = [int(e["value"]) for e in repeats[key]]
                        same += sum(v == verdict for v in votes)
                        total += len(votes)
                        flipped += any(v != verdict for v in votes)
                        sampled += 1
                else:
                    empty += 1
                if key in seconds:
                    second.append((verdict, int(seconds[key][0]["value"])))
                if key in third:
                    final = int(third[key][0]["value"])
                    adjudicated["primary" if final == verdict else "second"] += 1
                    generator = next(iter(record["model_versions"]))
                    replaced[(*key, generator)] = final
        result[name] = {
            "empty_answers": empty,
            "judge_vs_containment": kappa(judge_contains),
            "judge_vs_exact_match": kappa(judge_em),
            "judge_vs_second_judge": kappa(second),
            "stability": {
                "answers": sampled,
                "same_verdict_share": same / total,
                "answers_that_flipped_share": flipped / sampled,
            },
            "adjudicated_for": dict(adjudicated),
            "adjudicated_shift": largest_shift(outcomes[name], replaced),
        }
    return result


def declining_replies(
    records: dict[str, list[dict[str, Any]]],
    questions: dict[str, dict[str, Any]],
    outcomes: dict[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, rows in records.items():
        declines = [r for r in rows if opens_by_declining(r["answer"])]
        accepted = [r for r in declines if int(r["metrics"]["acc"])]
        zeroed = {
            (r["question_id"], r["system"], next(iter(r["model_versions"]))): 0
            for r in accepted
        }
        shuffled = Counter(
            next(iter(r["model_versions"]))
            for r in declines
            if r["system"] == "control:shuffled"
        )
        result[name] = {
            "declining": len(declines),
            "accepted": len(accepted),
            "accepted_with_reference_no": sum(
                normalise_answer(questions[name][r["question_id"]].answer) == "no"
                for r in accepted
            ),
            "shift_if_scored_incorrect": largest_shift(outcomes[name], zeroed),
            "shuffled_arm_by_generator": dict(shuffled),
        }
    return result

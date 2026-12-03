"""The multimodal contrasts of RQ3, pooled over generators.

The primary set is reported four ways: the caption-flagged contrast set, the
screened set, the screened items whose answer is not in the paper's own text,
and those of them no generator answers closed-book. On each, pixels and
captions are compared with text-only retrieval and the oracle image separates
image retrieval from figure reading.

The caption runs hold only the arms that use the image path. Text-only and
closed-book do not use it, so their outcomes come from the pixel run of the
same questions.

``metrics["complete"]`` counts the gold crop among the five crops CLIP scored,
but the pixel arm sends only the top crop and the caption arm the top three, so
what a generator received is read from the evidence items instead.

Questions of one paper share its text and figures, so they are not independent.
Giving the outcomes a group label per question (:func:`with_papers`) makes every
interval and test resample whole papers instead of single questions.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ConfigurationError
from ..schemas import QuestionRecord
from .pooled import CONTROL_PREFIX, Outcomes, compare
from .posthoc import JudgementStore, gold_received, judgements_path, load_trace
from .statistics import (
    cluster_bootstrap_delta,
    cluster_labels,
    cluster_weights,
    holm_adjust,
)

BASELINE = "baseline"
PIXELS = "+multimodal"
CAPTIONS = "+multimodal-captions"
CLOSED_BOOK = f"{CONTROL_PREFIX}closed-book"
ORACLE_IMAGE = f"{CONTROL_PREFIX}oracle-image"
ORACLE_CAPTION = f"{CONTROL_PREFIX}oracle-caption"
CAPTION_ARMS = {PIXELS: CAPTIONS, ORACLE_IMAGE: ORACLE_CAPTION}


def apply_adjudication(outcomes: Outcomes, traces: Iterable[str | Path]) -> int:
    """Replace judge accuracy with the adjudicator's verdict wherever there is one.

    The outcomes are changed in place. Returns how many verdicts were replaced,
    counting only those that differ from the primary judge.
    """
    rows = {qid: i for i, qid in enumerate(outcomes.questions)}
    changed = 0
    for trace in traces:
        records = load_trace(trace)
        names = {name for record in records for name in record["model_versions"]}
        if len(names) != 1:
            raise ConfigurationError(f"{trace} holds answers of {sorted(names)}")
        column = outcomes.generators.index(names.pop())
        store = JudgementStore(judgements_path(trace))
        for (qid, system), entries in store.values("adjudicate").items():
            if qid not in rows:
                continue
            verdict = float(entries[0]["value"])
            accuracy = outcomes.values[system]["acc"]
            changed += accuracy[rows[qid], column] != verdict
            accuracy[rows[qid], column] = verdict
    return int(changed)


def merge_caption_arms(pixels: Outcomes, captions: Outcomes) -> Outcomes:
    """Add a caption run's arms to the pixel run of the same questions."""
    if pixels.questions != captions.questions:
        raise ConfigurationError("the pixel and caption runs hold different questions")
    if set(pixels.generators) != set(captions.generators):
        raise ConfigurationError("the pixel and caption runs hold different generators")
    unknown = set(captions.values) - set(CAPTION_ARMS)
    if unknown:
        raise ConfigurationError(f"not caption arms: {sorted(unknown)}")
    order = [captions.generators.index(name) for name in pixels.generators]
    values = dict(pixels.values)
    strata = dict(pixels.strata)
    for system, name in CAPTION_ARMS.items():
        values[name] = {
            measure: array[:, order]
            for measure, array in captions.values[system].items()
        }
        strata[name] = captions.strata[system][:, order]
    return replace(pixels, values=values, strata=strata)


def paper_of(question: QuestionRecord) -> str:
    """The paper or document a question was written on.

    SPIQA questions carry it in their metadata; PubLayNet questions name it in
    the figure's file name, which starts with the PMC article id.
    """
    paper = question.metadata.get("paper_id")
    if paper:
        return str(paper)
    gold = question.gold_sources[0]
    if gold.startswith("PMC") and "_" in gold:
        return gold.split("_", 1)[0]
    raise ConfigurationError(f"question {question.id} names no paper")


def with_papers(outcomes: Outcomes, questions: Sequence[QuestionRecord]) -> Outcomes:
    """The same outcomes, resampled by paper in every interval and test."""
    papers = {question.id: paper_of(question) for question in questions}
    missing = [qid for qid in outcomes.questions if qid not in papers]
    if missing:
        raise ConfigurationError(f"{len(missing)} questions are not in the file")
    return replace(outcomes, groups=tuple(papers[qid] for qid in outcomes.questions))


def restrict(outcomes: Outcomes, keep: Iterable[str]) -> Outcomes:
    """The same outcomes over the questions in ``keep``."""
    kept = set(keep)
    rows = [i for i, qid in enumerate(outcomes.questions) if qid in kept]
    if not rows:
        raise ConfigurationError("no question is left after filtering")
    return Outcomes(
        questions=tuple(outcomes.questions[i] for i in rows),
        generators=outcomes.generators,
        values={
            system: {measure: array[rows] for measure, array in arrays.items()}
            for system, arrays in outcomes.values.items()
        },
        strata={system: array[rows] for system, array in outcomes.strata.items()},
        groups=(
            None if outcomes.groups is None else tuple(outcomes.groups[i] for i in rows)
        ),
    )


def text_recoverable(integrity_csv: str | Path) -> set[str]:
    """Questions the figure audit flags against the paper's own text."""
    with Path(integrity_csv).open(newline="", encoding="utf-8") as stream:
        return {
            row["question_id"]
            for row in csv.DictReader(stream)
            if row["corpus_exact"] == "True" or row["corpus_numeric"] == "True"
        }


def closed_book_recoverable(outcomes: Outcomes) -> set[str]:
    """Questions at least one generator answers correctly with no evidence."""
    correct = outcomes.values[CLOSED_BOOK]["acc"].max(axis=1) > 0
    return {qid for qid, hit in zip(outcomes.questions, correct, strict=True) if hit}


def gains(outcomes: Outcomes, treatment: str = PIXELS) -> np.ndarray:
    """Per-question accuracy difference from text-only, averaged over generators."""
    arms = outcomes.values
    return (arms[treatment]["acc"] - arms[BASELINE]["acc"]).mean(axis=1)


def gain_difference(
    first: Sequence[float],
    second: Sequence[float],
    *,
    iterations: int = 10_000,
    seed: int = 20261022,
    groups_first: Sequence[object] | None = None,
    groups_second: Sequence[object] | None = None,
) -> dict[str, float]:
    """Compare two disjoint question sets' mean gains, first minus second.

    The interval resamples each set's questions separately; the p-value permutes
    the set labels, the exchange that no difference between the sets allows.

    With a group label per question in each set, papers are resampled instead,
    jointly across the two sets since a paper can hold questions of both. The
    p-value is then the bootstrap one, twice the smaller tail on either side of
    zero, because permuting labels would split papers.
    """
    a, b = np.asarray(first, float), np.asarray(second, float)
    if a.size == 0 or b.size == 0:
        raise ValueError("both question sets must be non-empty")
    if (groups_first is None) != (groups_second is None):
        raise ValueError("give group labels for both sets or for neither")
    if groups_first is not None:
        return _paper_gain_difference(
            a, b, groups_first, groups_second, iterations=iterations, seed=seed
        )
    rng = np.random.default_rng(seed)
    draws_a = a[rng.integers(0, a.size, size=(iterations, a.size))].mean(axis=1)
    draws_b = b[rng.integers(0, b.size, size=(iterations, b.size))].mean(axis=1)
    observed = float(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    shuffled = rng.permuted(np.tile(pooled, (iterations, 1)), axis=1)
    permuted = shuffled[:, : a.size].mean(axis=1) - shuffled[:, a.size :].mean(axis=1)
    p = (1 + np.count_nonzero(np.abs(permuted) >= abs(observed) - 1e-12)) / (
        iterations + 1
    )
    return {
        "delta": observed,
        "lower": float(np.quantile(draws_a - draws_b, 0.025)),
        "upper": float(np.quantile(draws_a - draws_b, 0.975)),
        "p": float(p),
    }


def _paper_gain_difference(
    a: np.ndarray,
    b: np.ndarray,
    groups_first: Sequence[object],
    groups_second: Sequence[object],
    *,
    iterations: int,
    seed: int,
) -> dict[str, float]:
    if len(groups_first) != a.size or len(groups_second) != b.size:
        raise ValueError("one group label per question is required")
    clusters, count = cluster_labels([*groups_first, *groups_second])
    rng = np.random.default_rng(seed)
    papers = cluster_weights(np.arange(count), count, iterations, rng)
    first_weights, second_weights = (
        papers[:, clusters[: a.size]],
        papers[:, clusters[a.size :]],
    )
    first_total, second_total = first_weights.sum(axis=1), second_weights.sum(axis=1)
    usable = (first_total > 0) & (second_total > 0)
    draws = ((first_weights @ a)[usable] / first_total[usable]) - (
        (second_weights @ b)[usable] / second_total[usable]
    )
    observed = float(a.mean() - b.mean())
    tail = min(np.count_nonzero(draws <= 0), np.count_nonzero(draws >= 0))
    return {
        "delta": observed,
        "lower": float(np.quantile(draws, 0.025)),
        "upper": float(np.quantile(draws, 0.975)),
        "p": float(min(1.0, 2 * (1 + tail) / (draws.size + 1))),
    }


def filtering_change(
    per_question: Sequence[float],
    kept: Sequence[bool],
    *,
    iterations: int = 10_000,
    seed: int = 20261022,
    groups: Sequence[object] | None = None,
) -> dict[str, float]:
    """How the mean gain moves when a set is filtered down to ``kept``.

    The interval resamples the whole set, so the filtered set's size varies as it
    did in the sampling. The p-value compares the kept and removed questions.
    With ``groups`` the resampling draws whole papers.
    """
    values, mask = np.asarray(per_question, float), np.asarray(kept, bool)
    if not mask.any() or mask.all():
        raise ValueError("the filter must keep some questions and remove some")
    if groups is None:
        draws = np.random.default_rng(seed).integers(
            0, values.size, size=(iterations, values.size)
        )
        sampled, sampled_mask = values[draws], mask[draws]
        counts = sampled_mask.sum(axis=1)
        usable = counts > 0
        filtered = (sampled * sampled_mask).sum(axis=1)[usable] / counts[usable]
        change = filtered - sampled.mean(axis=1)[usable]
        test = gain_difference(
            values[mask], values[~mask], iterations=iterations, seed=seed
        )
    else:
        labels = np.asarray(list(groups), dtype=object)
        clusters, count = cluster_labels(labels)
        weights = cluster_weights(
            clusters, count, iterations, np.random.default_rng(seed)
        )
        kept_weights = weights * mask
        counts = kept_weights.sum(axis=1)
        usable = counts > 0
        filtered = (kept_weights @ values)[usable] / counts[usable]
        change = filtered - ((weights @ values) / weights.sum(axis=1))[usable]
        test = gain_difference(
            values[mask],
            values[~mask],
            iterations=iterations,
            seed=seed,
            groups_first=labels[mask],
            groups_second=labels[~mask],
        )
    return {
        "delta": float(values[mask].mean() - values.mean()),
        "lower": float(np.quantile(change, 0.025)),
        "upper": float(np.quantile(change, 0.975)),
        "p": test["p"],
    }


def gold_sent(
    traces: Iterable[str | Path], questions: Sequence[QuestionRecord], system: str
) -> np.ndarray:
    """Whether each question's gold crop reached the generator in ``system``.

    Image retrieval does not depend on the generator, so traces that disagree
    point at mixed runs and are refused.
    """
    by_id = {question.id: question for question in questions}
    sent: dict[str, bool] = {}
    for trace in traces:
        for record in load_trace(trace):
            qid = record["question_id"]
            if record["system"] != system or qid not in by_id:
                continue
            question = by_id[qid]
            received = gold_received(record, question) == len(question.gold_sources)
            if sent.setdefault(qid, received) != received:
                raise ConfigurationError(
                    f"traces disagree on the crop sent for question {qid}"
                )
    missing = [question.id for question in questions if question.id not in sent]
    if missing:
        raise ConfigurationError(f"{len(missing)} questions have no {system} record")
    return np.array([sent[question.id] for question in questions])


def by_gold_sent(outcomes: Outcomes, sent: np.ndarray) -> dict[str, dict[str, Any]]:
    """Arm accuracy on the questions whose top crop was gold, and on the others.

    The split follows retrieval, so it is descriptive: questions CLIP ranks well
    can differ from the rest in other ways.
    """
    groups = {"gold_sent": sent, "other_sent": ~sent}
    result: dict[str, dict[str, Any]] = {}
    for name, mask in groups.items():
        result[name] = {"n": int(mask.sum())}
        if mask.any():
            for system, arrays in outcomes.values.items():
                result[name][system] = float(arrays["acc"][mask].mean())
    return result


def _interval(estimate: Any) -> dict[str, float]:
    return {
        "delta": estimate.delta,
        "lower": estimate.lower,
        "upper": estimate.upper,
    }


def _gain_interval(
    outcomes: Outcomes, rows: np.ndarray, treatment: str, iterations: int, seed: int
) -> dict[str, Any]:
    """Treatment minus text-only accuracy on ``rows``, with paired intervals.

    The question-clustered interval is always given; the paper-clustered one is
    added when the outcomes carry papers.
    """
    arms = outcomes.values
    base, other = arms[BASELINE]["acc"][rows], arms[treatment]["acc"][rows]
    result: dict[str, Any] = {
        "n": int(rows.size),
        "baseline": float(base.mean()),
        "treatment": float(other.mean()),
        "wins": int(np.count_nonzero((other == 1) & (base == 0))),
        "losses": int(np.count_nonzero((other == 0) & (base == 1))),
        "question_clustered": _interval(
            cluster_bootstrap_delta(base, other, iterations=iterations, seed=seed)
        ),
    }
    if outcomes.groups is not None:
        papers = [outcomes.groups[i] for i in rows]
        result["papers"] = len(set(papers))
        result["paper_clustered"] = _interval(
            cluster_bootstrap_delta(
                base, other, iterations=iterations, seed=seed, groups=papers
            )
        )
    return result


def gold_sent_gain(
    outcomes: Outcomes,
    sent: np.ndarray,
    *,
    treatment: str = PIXELS,
    iterations: int = 10_000,
    seed: int = 20261022,
) -> dict[str, Any]:
    """Treatment minus text-only gain where the top crop was gold, and elsewhere.

    The gain is the paired difference in judge accuracy pooled over generators,
    with a bootstrap interval resampling questions and, when the outcomes carry
    papers, one resampling papers. The two groups are then compared. The split
    follows retrieval, so it is descriptive: questions CLIP ranks well can differ
    from the rest in other ways.
    """
    masks = {"gold_sent": np.asarray(sent, bool), "other_sent": ~np.asarray(sent, bool)}
    report: dict[str, Any] = {"treatment": treatment}
    per_question = gains(outcomes, treatment)
    for name, mask in masks.items():
        rows = np.flatnonzero(mask)
        if rows.size == 0:
            report[name] = {"n": 0}
            continue
        entry = _gain_interval(outcomes, rows, treatment, iterations, seed)
        entry["per_generator"] = {
            generator: float(
                (
                    outcomes.values[treatment]["acc"][rows, j]
                    - outcomes.values[BASELINE]["acc"][rows, j]
                ).mean()
            )
            for j, generator in enumerate(outcomes.generators)
        }
        report[name] = entry
    if masks["gold_sent"].any() and masks["other_sent"].any():
        gold, other = masks["gold_sent"], masks["other_sent"]
        report["gold_minus_other"] = {
            "question_clustered": gain_difference(
                per_question[gold],
                per_question[other],
                iterations=iterations,
                seed=seed,
            ),
        }
        if outcomes.groups is not None:
            labels = np.asarray(outcomes.groups, dtype=object)
            report["gold_minus_other"]["paper_clustered"] = gain_difference(
                per_question[gold],
                per_question[other],
                iterations=iterations,
                seed=seed,
                groups_first=labels[gold],
                groups_second=labels[other],
            )
    return report


def _column(outcomes: Outcomes, iterations: int, seed: int) -> dict[str, Any]:
    report = compare(outcomes, BASELINE, iterations=iterations, seed=seed)
    return {
        "n": report["n_questions"],
        "generators": report["generators"],
        "arms": {
            system: {
                "acc": entry["acc"],
                **(
                    {"difference": entry["differences"]["acc"]}
                    if "acc" in entry["differences"]
                    else {}
                ),
            }
            for system, entry in report["systems"].items()
        },
        "per_generator": {
            system: {name: cells["acc"] for name, cells in generators.items()}
            for system, generators in report["per_generator"].items()
        },
    }


def analyse(
    *,
    flagged: Outcomes,
    screened: Outcomes,
    obscure: Outcomes,
    recoverable_from_text: set[str],
    flagged_sent: np.ndarray,
    screened_sent: np.ndarray,
    obscure_sent: np.ndarray,
    iterations: int = 10_000,
    seed: int = 20261022,
) -> dict[str, Any]:
    """Every RQ3 number, with one Holm family over the tests of H3 and PubLayNet."""
    if set(flagged.questions) & set(screened.questions):
        raise ConfigurationError("the flagged and screened sets share questions")
    without_text = [q for q in screened.questions if q not in recoverable_from_text]
    from_closed_book = closed_book_recoverable(screened)
    without_both = [q for q in without_text if q not in from_closed_book]
    columns = {
        "flagged": _column(flagged, iterations, seed),
        "screened": _column(screened, iterations, seed),
        "no_text": _column(restrict(screened, without_text), iterations, seed),
        "no_text_no_closed_book": _column(
            restrict(screened, without_both), iterations, seed
        ),
        "publaynet": _column(obscure, iterations, seed),
    }
    screened_gains = gains(screened)
    tests: dict[str, dict[str, Any]] = {
        "pixels_flagged": dict(columns["flagged"]["arms"][PIXELS]["difference"]),
        "pixels_screened": dict(columns["screened"]["arms"][PIXELS]["difference"]),
        "pixels_no_text": dict(columns["no_text"]["arms"][PIXELS]["difference"]),
        "pixels_no_text_no_closed_book": dict(
            columns["no_text_no_closed_book"]["arms"][PIXELS]["difference"]
        ),
        "captions_screened": dict(columns["screened"]["arms"][CAPTIONS]["difference"]),
        "pixels_publaynet": dict(columns["publaynet"]["arms"][PIXELS]["difference"]),
        "flagged_minus_screened": gain_difference(
            gains(flagged),
            screened_gains,
            iterations=iterations,
            seed=seed,
            groups_first=flagged.groups,
            groups_second=screened.groups,
        ),
        "filtered_minus_screened": filtering_change(
            screened_gains,
            [q in set(without_both) for q in screened.questions],
            iterations=iterations,
            seed=seed,
            groups=screened.groups,
        ),
    }
    names = list(tests)
    for name, adjusted in zip(
        names, holm_adjust(tests[name]["p"] for name in names), strict=True
    ):
        tests[name]["p_holm"] = adjusted
    clustered: dict[str, Any] = {}
    if screened.groups is not None:
        clustered = {
            "cluster": "paper",
            "papers": {
                name: len(set(outcomes.groups or ()))
                for name, outcomes in (
                    ("flagged", flagged),
                    ("screened", screened),
                    ("publaynet", obscure),
                )
            },
        }
    return {
        **clustered,
        "columns": columns,
        "family": tests,
        "filtered_out": {
            "text_recoverable": sorted(set(screened.questions) & recoverable_from_text),
            "closed_book_recoverable": sorted(from_closed_book),
        },
        "gold_sent": {
            "flagged": _sent_summary(flagged, flagged_sent),
            "screened": _sent_summary(screened, screened_sent),
            "publaynet": _sent_summary(obscure, obscure_sent),
        },
    }


def _sent_summary(outcomes: Outcomes, sent: np.ndarray) -> dict[str, Any]:
    return {
        "rate": float(sent.mean()),
        "count": int(sent.sum()),
        "accuracy": by_gold_sent(outcomes, sent),
    }


__all__ = [
    "BASELINE",
    "CAPTIONS",
    "CLOSED_BOOK",
    "ORACLE_CAPTION",
    "ORACLE_IMAGE",
    "PIXELS",
    "analyse",
    "apply_adjudication",
    "by_gold_sent",
    "closed_book_recoverable",
    "filtering_change",
    "gain_difference",
    "gains",
    "gold_sent",
    "gold_sent_gain",
    "merge_caption_arms",
    "paper_of",
    "restrict",
    "text_recoverable",
    "with_papers",
]

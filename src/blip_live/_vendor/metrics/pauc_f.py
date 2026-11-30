from __future__ import annotations

import argparse

import importlib.util

import json

import math

from pathlib import Path

from types import ModuleType

from typing import Any

OFFICIAL_SCORER = Path(__file__).with_name("official_pauc.py")

SCORER_VERSION = "pauc-f-v1"

DEFAULT_OMEGA = 0.5

def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)

def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]

def _load_official_scorer(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_blip_live_pauc_f_official", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import official PAUC scorer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def fire_times(record: dict) -> list[float]:
    """Return every physical assistant fire, preserving duplicates."""
    return [
        float(turn["time"])
        for turn in record.get("model_response_list", [])
        if str(turn.get("role", "assistant")).lower() == "assistant"
    ]

def assign_value_adding_fires(
    fires: list[float],
    turns: list[dict],
    *,
    timestamp_tolerance: float = 1e-6,
) -> set[int]:
    """Assign the earliest positive judged fire to each gold turn.

    Gold windows are disjoint by task construction. Returned values are indices
    into ``fires``, rather than timestamps, so two physical fires with the same
    timestamp remain distinct denominator entries.
    """
    assigned: set[int] = set()
    ordered_turns = sorted(
        enumerate(turns),
        key=lambda item: (
            float(item[1]["reply_timespan"][0]),
            float(item[1]["reply_timespan"][1]),
            item[0],
        ),
    )
    for _, turn in ordered_turns:
        judged = sorted(
            (
                (float(timestamp), float(score))
                for timestamp, score in (turn.get("judge_scores") or {}).items()
            ),
            key=lambda item: item[0],
        )
        for timestamp, score in judged:
            if score <= 0:
                continue
            fire_index = next(
                (
                    index
                    for index, fire_time in enumerate(fires)
                    if index not in assigned
                    and math.isclose(
                        fire_time,
                        timestamp,
                        rel_tol=0.0,
                        abs_tol=timestamp_tolerance,
                    )
                ),
                None,
            )
            if fire_index is not None:
                assigned.add(fire_index)
                break
    return assigned

def precision_counts(predictions: list[dict], scored: list[dict]) -> dict[str, int]:
    """Count physical fires and at most one value-adding fire per gold turn."""
    scores_by_id = {str(item["question_id"]): item for item in scored}
    prediction_ids = {str(item["question_id"]) for item in predictions}
    missing = sorted(prediction_ids - scores_by_id.keys())
    if missing:
        raise ValueError(
            f"{len(missing)} prediction IDs are absent from scored artifacts; first={missing[0]}"
        )

    total = 0
    useful = 0
    for prediction in predictions:
        question_id = str(prediction["question_id"])
        fires = fire_times(prediction)
        total += len(fires)
        useful += len(assign_value_adding_fires(fires, scores_by_id[question_id]["answer"]))
    return {
        "num_fires": total,
        "num_value_adding_fires": useful,
        "num_wasted_fires": total - useful,
    }

def score_pauc_f(
    predictions_path: Path,
    scores_path: Path,
    *,
    omega: float = DEFAULT_OMEGA,
    judge_model: str = "gpt-4.1",
    official_scorer_path: Path = OFFICIAL_SCORER,
) -> dict[str, Any]:
    """Compute PAUC-F from raw predictions and official judged artifacts."""
    predictions = _read_jsonl(predictions_path)
    scored = _read_json(scores_path)
    counts = precision_counts(predictions, scored)
    official = _load_official_scorer(official_scorer_path)
    recall_result = official.stat_metric(str(scores_path), omega=omega, max_score=2)
    recall = float(recall_result["mean_auc"])
    precision = (
        counts["num_value_adding_fires"] / counts["num_fires"]
        if counts["num_fires"]
        else 0.0
    )
    harmonic = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "metric": "PAUC-F",
        "scorer_version": SCORER_VERSION,
        "headline_eligible": judge_model != "timing",
        "judge_model": judge_model,
        "omega": omega,
        "fire_assignment": "earliest-positive-per-turn; disjoint-windows",
        "pauc_f": 100.0 * harmonic,
        "fire_precision": 100.0 * precision,
        "pauc_recall_component": 100.0 * recall,
        "num_videos": int(recall_result["num_videos"]),
        "num_gold_turns": int(recall_result["num_turns"]),
        **counts,
    }

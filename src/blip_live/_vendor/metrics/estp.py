from __future__ import annotations

import copy

import hashlib

import importlib.util

import json

import math

from collections import Counter

from collections.abc import Iterable

from pathlib import Path

from types import ModuleType

from typing import Any

from .pauc_f import assign_value_adding_fires

EXPECTED_ANNOTATION_SHA256 = "d1fda1f8456553b6e61dfe23aa83153928e711fc6b624a4822b58cc8b7b4a2b5"

SCORER_VERSION = "estp-pauc-f-v1"

DEFAULT_OMEGA = 0.5

DUPLICATE_TIME_EPS = 1e-4

TASK_ABBREV = {
    "Object Recognition": "OR",
    "Attribute Perception": "AP",
    "Text-Rich Understanding": "TRU",
    "Object Localization": "OL",
    "Object State Change Recognition": "OSC",
    "Ego Object Localization": "EOL",
    "Ego Object State Change Recognition": "EOSC",
    "Action Recognition": "AR",
}

EXPECTED_TASK_CASES = {
    "Action Recognition": 189,
    "Attribute Perception": 118,
    "Ego Object Localization": 123,
    "Ego Object State Change Recognition": 83,
    "Object Localization": 81,
    "Object Recognition": 102,
    "Object State Change Recognition": 66,
    "Text-Rich Understanding": 89,
}

EXPECTED_EXPLICIT_CASES = 851

EXPECTED_GOLD_TURNS = 3538

EXPECTED_POSITIVE_TURNS = 3467

EXPECTED_ZERO_TURNS = 71

def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def task_type_of(question: dict) -> str:
    return str(question.get("Task Type") or question.get("task_type") or "").strip()

def clip_bounds(question: dict) -> tuple[float, float]:
    start = question.get("clip_start_time", question.get("start_time"))
    end = question.get("clip_end_time", question.get("end_time"))
    if start is None or end is None:
        raise ValueError("ESTP item is missing clip_start_time/clip_end_time")
    return float(start), float(end)

def question_time_of(question: dict, clip_start: float) -> float:
    if question.get("question_time") is not None:
        return float(question["question_time"])
    user = next(
        (
            turn
            for turn in question.get("conversation", [])
            if str(turn.get("role", "")).lower() == "user" and turn.get("time") is not None
        ),
        None,
    )
    if user is not None:
        return float(user["time"])
    return clip_start

def assistant_turns(question: dict) -> list[dict]:
    turns = []
    for turn in question.get("conversation", []):
        if str(turn.get("role", "")).lower() != "assistant":
            continue
        if turn.get("start_time") is None or turn.get("end_time") is None:
            continue
        start = float(turn["start_time"])
        end = float(turn["end_time"])
        turns.append(
            {
                "content": str(turn.get("content", "")),
                "reply_timespan": [start, end],
                "related_timespan": [start, end],
                "positive_duration": end > start,
            }
        )
    return turns

def eval_horizon(
    question: dict,
    *,
    horizon: str = "clip",
) -> tuple[float, float]:
    clip_start, clip_end = clip_bounds(question)
    query_time = question_time_of(question, clip_start)
    if horizon == "clip":
        return clip_start, clip_end
    if horizon != "legacy_gold_end":
        raise ValueError(f"unknown horizon: {horizon}")
    gold_ends = [
        float(turn["reply_timespan"][1])
        for turn in assistant_turns(question)
        if turn["positive_duration"] or True
    ]
    latest = max(gold_ends) if gold_ends else clip_end
    return min(clip_start, query_time), min(clip_end, latest)

def iter_explicit_items(
    nested: dict,
    explicit_tasks: Iterable[str],
) -> list[dict]:
    allowed = set(explicit_tasks)
    items = []
    seen: set[str] = set()
    for video_id, clips in nested.items():
        if not isinstance(clips, dict):
            continue
        for clip_id, questions in clips.items():
            if not isinstance(questions, list):
                continue
            for qa_index, question in enumerate(questions):
                task = task_type_of(question)
                if task not in allowed:
                    continue
                question_id = f"{video_id}/{clip_id}/{qa_index}"
                if question_id in seen:
                    raise ValueError(f"duplicate question_id: {question_id}")
                seen.add(question_id)
                clip_start, clip_end = clip_bounds(question)
                query_time = question_time_of(question, clip_start)
                gold = assistant_turns(question)
                items.append(
                    {
                        "question_id": question_id,
                        "video_id": str(video_id),
                        "clip_id": str(clip_id),
                        "qa_index": qa_index,
                        "task_type": task,
                        "question": str(question.get("question") or ""),
                        "clip_start_time": clip_start,
                        "clip_end_time": clip_end,
                        "question_time": query_time,
                        "gold_turns": gold,
                    }
                )
    return items

def build_manifest(
    annotation_path: Path,
    video_root: Path,
    *,
    horizon: str = "clip",
    expected_sha256: str | None = EXPECTED_ANNOTATION_SHA256,
    explicit_tasks: list[str] | None = None,
) -> dict[str, Any]:
    annotation_path = annotation_path.resolve()
    video_root = video_root.resolve()
    digest = _sha256_file(annotation_path)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError(
            f"annotation hash {digest} != expected {expected_sha256}; inspect the linked file"
        )
    tasks = explicit_tasks or load_explicit_tasks()
    nested = _read_json(annotation_path)
    items = iter_explicit_items(nested, tasks)
    if not items:
        raise ValueError("no explicit ESTP cases found")

    records = []
    missing_videos: list[str] = []
    question_time_ne_start = 0
    gold_end_ne_clip_end = 0
    task_cases: Counter[str] = Counter()
    task_positive: Counter[str] = Counter()
    gold_turns = 0
    positive_turns = 0
    zero_turns = 0
    for item in items:
        video_name = f"{item['video_id']}.mp4"
        video_path = video_root / video_name
        if not video_path.is_file():
            missing_videos.append(item["video_id"])
            continue
        eval_start, eval_end = eval_horizon(
            {
                "clip_start_time": item["clip_start_time"],
                "clip_end_time": item["clip_end_time"],
                "question_time": item["question_time"],
                "conversation": [
                    {
                        "role": "assistant",
                        "start_time": turn["reply_timespan"][0],
                        "end_time": turn["reply_timespan"][1],
                    }
                    for turn in item["gold_turns"]
                ],
            },
            horizon=horizon,
        )
        if eval_end < eval_start:
            raise ValueError(f"invalid eval horizon for {item['question_id']}")
        if item["question_time"] != item["clip_start_time"]:
            question_time_ne_start += 1
        latest_gold = max(
            (float(turn["reply_timespan"][1]) for turn in item["gold_turns"]),
            default=item["clip_end_time"],
        )
        if latest_gold != item["clip_end_time"]:
            gold_end_ne_clip_end += 1
        n_gold = len(item["gold_turns"])
        n_pos = sum(1 for turn in item["gold_turns"] if turn["positive_duration"])
        n_zero = n_gold - n_pos
        gold_turns += n_gold
        positive_turns += n_pos
        zero_turns += n_zero
        task_cases[item["task_type"]] += 1
        task_positive[item["task_type"]] += n_pos
        records.append(
            {
                **item,
                "video": video_name,
                "video_path": str(video_path),
                "eval_start_time": eval_start,
                "eval_end_time": eval_end,
                "horizon": horizon,
            }
        )

    if missing_videos:
        raise FileNotFoundError(
            f"{len(set(missing_videos))} manifest videos missing under {video_root}; "
            f"first={min(set(missing_videos))}"
        )
    missing_tasks = [task for task in tasks if task_cases[task] == 0]
    frozen = horizon == "clip" and digest == EXPECTED_ANNOTATION_SHA256
    if missing_tasks and (frozen or expected_sha256 == EXPECTED_ANNOTATION_SHA256):
        raise ValueError(f"explicit tasks absent from annotation: {missing_tasks}")

    if frozen:
        if len(records) != EXPECTED_EXPLICIT_CASES:
            raise ValueError(f"explicit cases {len(records)} != {EXPECTED_EXPLICIT_CASES}")
        if gold_turns != EXPECTED_GOLD_TURNS:
            raise ValueError(f"gold turns {gold_turns} != {EXPECTED_GOLD_TURNS}")
        if positive_turns != EXPECTED_POSITIVE_TURNS:
            raise ValueError(f"positive-duration turns {positive_turns} != {EXPECTED_POSITIVE_TURNS}")
        if zero_turns != EXPECTED_ZERO_TURNS:
            raise ValueError(f"zero-duration turns {zero_turns} != {EXPECTED_ZERO_TURNS}")
        for task, expected in EXPECTED_TASK_CASES.items():
            if task_cases[task] != expected:
                raise ValueError(f"{task} cases {task_cases[task]} != {expected}")

    summary = {
        "annotation": str(annotation_path),
        "annotation_sha256": digest,
        "video_root": str(video_root),
        "horizon": horizon,
        "explicit_cases": len(records),
        "explicit_tasks": len(tasks),
        "gold_turns": gold_turns,
        "positive_duration_pauc_turns": positive_turns,
        "zero_duration_turns_excluded": zero_turns,
        "question_time_ne_clip_start": question_time_ne_start,
        "latest_gold_end_ne_clip_end": gold_end_ne_clip_end,
        "per_task_cases": dict(sorted(task_cases.items())),
        "per_task_positive_duration_turns": dict(sorted(task_positive.items())),
    }
    inference_records = [
        {
            "question_id": record["question_id"],
            "task_type": record["task_type"],
            "video_id": record["video_id"],
            "clip_id": record["clip_id"],
            "qa_index": record["qa_index"],
            "question": record["question"],
            "video": record["video"],
            "video_path": record["video_path"],
            "clip_start_time": record["clip_start_time"],
            "clip_end_time": record["clip_end_time"],
            "question_time": record["question_time"],
            "eval_start_time": record["eval_start_time"],
            "eval_end_time": record["eval_end_time"],
        }
        for record in records
    ]
    payload = {
        "summary": summary,
        "records": records,
        "inference_records": inference_records,
        "manifest_sha256": _sha256_text(json.dumps(records, sort_keys=True, ensure_ascii=False)),
    }
    return payload

def official_gold_from_manifest(records: list[dict]) -> list[dict]:
    gold = []
    for record in records:
        gold.append(
            {
                "question_id": record["question_id"],
                "video": record.get("video", f"{record['video_id']}.mp4"),
                "duration": float(record["eval_end_time"]),
                "task_type": record["task_type"],
                "conversation": [{"role": "user", "content": record["question"]}],
                "answer": [
                    {
                        "content": turn["content"],
                        "reply_timespan": list(turn["reply_timespan"]),
                        "related_timespan": list(turn["related_timespan"]),
                    }
                    for turn in record["gold_turns"]
                    if turn["positive_duration"]
                ],
            }
        )
    return gold

def canonical_fires(record: dict) -> list[dict]:
    fires = []
    for index, turn in enumerate(record.get("model_response_list") or []):
        role = str(turn.get("role", "assistant")).lower()
        if role != "assistant":
            continue
        if "absolute_time" in turn:
            absolute = float(turn["absolute_time"])
        elif "time" in turn:
            origin = float(record.get("eval_start_time", 0.0))
            absolute = origin + float(turn["time"])
        else:
            raise ValueError(f"{record.get('question_id')}: fire {index} has no time")
        fires.append(
            {
                "fire_id": int(turn.get("fire_id", index)),
                "time": float(turn.get("time", absolute - float(record.get("eval_start_time", 0.0)))),
                "absolute_time": absolute,
                "content": str(turn.get("content", "")),
                "role": "assistant",
            }
        )
    return fires

def apply_duplicate_time_offsets(fires: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep raw times; give the official scorer unique timestamp keys."""
    seen: dict[float, int] = {}
    scoring = []
    offsets = []
    for fire in fires:
        raw = float(fire["absolute_time"])
        count = seen.get(raw, 0)
        offset = count * DUPLICATE_TIME_EPS
        seen[raw] = count + 1
        scoring_time = raw + offset
        scoring.append({**fire, "time": scoring_time, "absolute_time": scoring_time})
        if offset:
            offsets.append(
                {
                    "fire_id": fire["fire_id"],
                    "raw_absolute_time": raw,
                    "scoring_time": scoring_time,
                    "epsilon": offset,
                }
            )
    return scoring, offsets

def official_predictions(records: list[dict]) -> tuple[list[dict], list[dict]]:
    official = []
    all_offsets = []
    for record in records:
        fires = canonical_fires(record)
        scoring, offsets = apply_duplicate_time_offsets(fires)
        official.append(
            {
                "question_id": record["question_id"],
                "task_type": record.get("task_type"),
                "eval_start_time": record.get("eval_start_time"),
                "eval_end_time": record.get("eval_end_time"),
                "model_response_list": [
                    {
                        "role": "assistant",
                        "time": fire["absolute_time"],
                        "content": fire["content"],
                        "fire_id": fire["fire_id"],
                    }
                    for fire in scoring
                ],
                "raw_model_response_list": fires,
                "timestamp_offsets": offsets,
            }
        )
        all_offsets.extend(
            {"question_id": record["question_id"], **offset} for offset in offsets
        )
    return official, all_offsets

def harmonic_mean(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)

def score_task(
    predictions: list[dict],
    scored: list[dict],
    *,
    omega: float,
    official: ModuleType,
    judge_model: str,
) -> dict[str, Any]:
    if not scored:
        raise ValueError("no scored examples for task")
    scores_path_payload = scored
    recall_result = _stat_metric_from_rows(official, scores_path_payload, omega=omega)
    total = 0
    useful = 0
    scores_by_id = {str(item["question_id"]): item for item in scored}
    for prediction in predictions:
        fires = [
            float(turn["time"])
            for turn in prediction.get("model_response_list") or []
            if str(turn.get("role", "assistant")).lower() == "assistant"
        ]
        total += len(fires)
        useful += len(
            assign_value_adding_fires(fires, scores_by_id[str(prediction["question_id"])]["answer"])
        )
    precision = useful / total if total else 0.0
    recall = float(recall_result["mean_auc"])
    return {
        "metric": "PAUC-F",
        "scorer_version": SCORER_VERSION,
        "judge_model": judge_model,
        "omega": omega,
        "pauc_f": 100.0 * harmonic_mean(precision, recall),
        "fire_precision": 100.0 * precision,
        "pauc_recall_component": 100.0 * recall,
        "num_cases": len(scored),
        "num_gold_turns": int(recall_result["num_turns"]),
        "num_fires": total,
        "num_value_adding_fires": useful,
        "num_wasted_fires": total - useful,
    }

def _stat_metric_from_rows(official: ModuleType, rows: list[dict], *, omega: float) -> dict:
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(rows, handle)
        path = handle.name
    try:
        return official.stat_metric(path, omega=omega, max_score=2)
    finally:
        Path(path).unlink(missing_ok=True)

def group_by_task(
    predictions: list[dict],
    scored: list[dict],
    records: list[dict],
) -> dict[str, tuple[list[dict], list[dict]]]:
    task_by_id = {str(record["question_id"]): record["task_type"] for record in records}
    grouped: dict[str, tuple[list[dict], list[dict]]] = {}
    preds_by_id = {str(item["question_id"]): item for item in predictions}
    for item in scored:
        question_id = str(item["question_id"])
        task = item.get("task_type") or task_by_id[question_id]
        grouped.setdefault(task, ([], []))
        grouped[task][0].append(preds_by_id[question_id])
        grouped[task][1].append(item)
    return grouped

def summarize_pauc_f(
    predictions: list[dict],
    scored: list[dict],
    records: list[dict],
    *,
    official: ModuleType,
    judge_model: str,
    omegas: tuple[float, ...] = (0.0, 0.5, 1.0),
    zero_duration_turns: int = 0,
) -> dict[str, Any]:
    tasks = load_explicit_tasks()
    grouped = group_by_task(predictions, scored, records)
    missing = [task for task in tasks if task not in grouped]
    if missing:
        raise ValueError(f"refusing to macro-average a partial task set; missing={missing}")
    per_task: dict[str, dict[str, Any]] = {}
    for task in tasks:
        task_preds, task_scored = grouped[task]
        per_task[task] = {
            "abbrev": TASK_ABBREV[task],
            "by_omega": {
                str(omega): score_task(
                    task_preds,
                    task_scored,
                    omega=omega,
                    official=official,
                    judge_model=judge_model,
                )
                for omega in omegas
            },
        }
    headline = {
        task: per_task[task]["by_omega"][str(DEFAULT_OMEGA)]["pauc_f"] for task in tasks
    }
    pooled = {
        str(omega): score_task(
            predictions,
            scored,
            omega=omega,
            official=official,
            judge_model=judge_model,
        )
        for omega in omegas
    }
    macro = {
        str(omega): sum(per_task[task]["by_omega"][str(omega)]["pauc_f"] for task in tasks)
        / len(tasks)
        for omega in omegas
    }
    return {
        "benchmark": "ESTP-Bench SQ explicit",
        "metric": "PAUC-F",
        "scorer_version": SCORER_VERSION,
        "aggregation": "unweighted eight-task macro-average",
        "all_definition": "unweighted mean of the eight explicit-task PAUC-F values",
        "headline_omega": DEFAULT_OMEGA,
        "judge_model": judge_model,
        "headline_eligible": judge_model != "timing",
        "zero_duration_turns_excluded": zero_duration_turns,
        "all": {
            "omega_0.5": macro[str(DEFAULT_OMEGA)],
            "by_omega": macro,
        },
        "per_task": per_task,
        "pooled_explicit_diagnostic": {
            "label": "pooled-explicit; not All",
            "by_omega": pooled,
        },
        "headline_task_pauc_f": headline,
    }

def load_explicit_tasks(path=None):
    from blip_live.data.estp import EXPLICIT_TASKS
    return list(EXPLICIT_TASKS)

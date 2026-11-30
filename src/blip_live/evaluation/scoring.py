"""Unchanged official PAUC requests/metrics with strict population accounting."""
from __future__ import annotations

import copy
from pathlib import Path

from blip_live._vendor.metrics import official_pauc as official
from blip_live._vendor.metrics.pauc_f import score_pauc_f
from blip_live.io import atomic_json, dump_rows, read_json, rows
from .judge import judge_requests


def validate_judgments(requests, outputs):
    expected = [r['custom_id'] for r in requests]
    actual = [r['custom_id'] for r in outputs]
    if len(expected) != len(set(expected)) or len(actual) != len(set(actual)) or set(expected) != set(actual):
        raise ValueError('Incomplete or duplicate judge request coverage')
    for record in outputs:
        if record.get('error') or record['response'].get('status_code', 200) != 200:
            raise ValueError('Judge request failed')
        if str(record['response']['body']['choices'][0]['message']['content']).strip() not in ('1', '2', '3'):
            raise ValueError('Invalid official judgment')


def score_predictions(predictions, gold, directory, cache, *, model='gpt-4.1', concurrency=8, supplied_outputs=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ids = [p['question_id'] for p in predictions]
    gids = [g['question_id'] for g in gold]
    if not ids or len(set(ids)) != len(ids) or len(set(gids)) != len(gids) or set(ids) != set(gids):
        raise ValueError('Prediction/gold population mismatch or duplicate IDs')
    pred_path, gold_path = directory / 'predictions.jsonl', directory / 'gold.json'
    dump_rows(pred_path, predictions)
    atomic_json(gold_path, gold)
    request_path, output_path = directory / 'requests.jsonl', directory / 'responses.jsonl'
    official.create_openai_batch_input(str(pred_path), str(gold_path), str(request_path), -1, model)
    requests = list(rows(request_path))
    if supplied_outputs is None:
        outputs, usage = judge_requests(requests, cache, concurrency=concurrency)
    else:
        outputs, usage = supplied_outputs, {'requests': len(requests), 'backend': 'supplied'}
    validate_judgments(requests, outputs)
    outputs = copy.deepcopy(outputs)
    for output in outputs:
        message = output['response']['body']['choices'][0]['message']
        message['content'] = str(message['content']).strip()
    dump_rows(output_path, outputs)
    scores_path = directory / 'scores.json'
    official.process_openai_batch_output(str(pred_path), str(gold_path), str(output_path), str(scores_path))
    scored = read_json(scores_path)
    if {r['question_id'] for r in scored} != set(ids):
        raise ValueError('Scorer dropped examples')
    # No-event episodes have no PAUC recall; all their fires still enter precision.
    if any(g['answer'] for g in gold):
        summary = score_pauc_f(pred_path, scores_path, judge_model=model)
    else:
        summary = dict(pauc_f=0., num_gold_turns=0, num_fires=sum(len(p['model_response_list']) for p in predictions),
                       num_value_adding_fires=0, judge_model=model, metric='PAUC-F')
    atomic_json(directory / 'summary.json', summary)
    return summary, scored, usage


def score_suite(specs, predictions, directory, *, model='gpt-4.1', concurrency=8, supplied_outputs=None):
    directory = Path(directory)
    suite = specs[0]['suite']
    kwargs = dict(model=model, concurrency=concurrency, supplied_outputs=supplied_outputs)
    if suite != 'estp_bench':
        return score_predictions(predictions, [s['gold_record'] for s in specs], directory,
                                 directory / 'judge-cache.sqlite', **kwargs)[0]
    from blip_live._vendor.metrics import estp
    by_id = {s['span_id']: s for s in specs}
    converted = []
    for prediction in predictions:
        spec = by_id[prediction['question_id']]
        origin = spec['time_origin']
        record = spec['estp_record']
        fires = [dict(t, absolute_time=t['time'] + origin, fire_id=i)
                 for i, t in enumerate(prediction['model_response_list'])]
        converted.append(dict(question_id=prediction['question_id'], task_type=record['task_type'],
                              eval_start_time=record['eval_start_time'], model_response_list=fires))
    official_preds, offsets = estp.official_predictions(converted)
    records = [s['estp_record'] for s in specs]
    gold = estp.official_gold_from_manifest(records)
    _, scored, _ = score_predictions(official_preds, gold, directory, directory / 'judge-cache.sqlite', **kwargs)
    summary = estp.summarize_pauc_f(official_preds, scored, records, official=official, judge_model=model,
        zero_duration_turns=sum(not t['positive_duration'] for r in records for t in r['gold_turns']))
    atomic_json(directory / 'estp-summary.json', summary)
    if offsets:
        atomic_json(directory / 'timestamp-offsets.json', offsets)
    return summary

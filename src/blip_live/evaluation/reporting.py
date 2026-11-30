"""Explicit population and timing summaries for saved benchmark runs."""
from collections import Counter


def population_summary(predictions):
    ids = [p['question_id'] for p in predictions]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate prediction IDs')
    return dict(episodes=len(ids), videos=len({p['video_id'] for p in predictions}),
                suites=dict(Counter(p['suite'] for p in predictions)),
                fires=sum(len(p['model_response_list']) for p in predictions),
                inference_worker_seconds=sum(p.get('inference_seconds', 0.) for p in predictions))


def score_saved(config):
    import time
    from pathlib import Path
    from blip_live.io import atomic_json, rows
    from .runner import merge
    from .scoring import score_suite
    directory = Path(config['output_dir'])
    predictions = merge(directory)
    specs = list(rows(config['manifest']))
    summaries = {}
    for suite in sorted({s['suite'] for s in specs}):
        selected = [s for s in specs if s['suite'] == suite]
        ids = {s['span_id'] for s in selected}
        preds = [p for p in predictions if p['question_id'] in ids]
        tick = time.monotonic()
        metric = score_suite(selected, preds, directory / suite,
                             model=config.get('judge_model', 'gpt-4.1'),
                             concurrency=config.get('judge_concurrency', 8))
        summaries[suite] = dict(population=population_summary(preds), metrics=metric,
                                scoring_wall_seconds=time.monotonic()-tick)
        if suite != 'estp_bench':
            from blip_live._vendor.metrics.pauc_f import score_pauc_f
            summaries[suite]['by_omega'] = {
                str(omega): score_pauc_f(directory / suite / 'predictions.jsonl',
                                        directory / suite / 'scores.json', omega=omega,
                                        judge_model=config.get('judge_model', 'gpt-4.1'))
                for omega in (0.0, 0.5, 1.0)}
    atomic_json(directory / 'report.json', summaries)
    return summaries

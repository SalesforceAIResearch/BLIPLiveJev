"""Complete-request cached OpenAI-compatible judging, using environment credentials."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def judge_requests(requests, cache, *, concurrency=8):
    if concurrency < 1:
        raise ValueError('Judge concurrency must be positive')
    cache = Path(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    key = lambda body: hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    bodies = {key(r['body']): r['body'] for r in requests}
    found = {}
    with sqlite3.connect(cache) as db:
        db.execute('CREATE TABLE IF NOT EXISTS judgments (key TEXT PRIMARY KEY, response TEXT)')
        for digest in bodies:
            record = db.execute('SELECT response FROM judgments WHERE key=?', (digest,)).fetchone()
            if record:
                found[digest] = json.loads(record[0])
        pending = {k: v for k, v in bodies.items() if k not in found}
        if pending:
            from openai import OpenAI
            # No implicit gateway or credential discovery outside the environment.
            gateway_key = os.environ.get('X_API_KEY')
            api_key = os.environ.get('OPENAI_API_KEY')
            if not api_key and not gateway_key:
                raise RuntimeError('Set OPENAI_API_KEY or X_API_KEY for judging')
            client = OpenAI(api_key=api_key or 'dummy', base_url=os.environ.get('OPENAI_BASE_URL'),
                            default_headers={'X-Api-Key': gateway_key} if gateway_key and not api_key else None,
                            timeout=120., max_retries=4)
            def one(digest, body):
                response = client.chat.completions.create(**body)
                raw = response.model_dump(mode='json')
                if str(raw['choices'][0]['message']['content']).strip() not in ('1', '2', '3'):
                    raise ValueError('Invalid official judge response; expected 1, 2, or 3')
                return digest, raw
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(one, k, b) for k, b in pending.items()]
                for future in as_completed(futures):
                    digest, raw = future.result()
                    found[digest] = raw
                    db.execute('INSERT OR REPLACE INTO judgments VALUES (?, ?)', (digest, json.dumps(raw)))
                    db.commit()
        outputs = []
        for request in requests:
            raw = found[key(request['body'])]
            if str(raw['choices'][0]['message']['content']).strip() not in ('1', '2', '3'):
                raise ValueError('Invalid cached judgment')
            outputs.append(dict(custom_id=request['custom_id'], response=dict(status_code=200, body=raw), error=None))
    return outputs, dict(requests=len(requests), unique_requests=len(bodies), new_requests=len(pending))

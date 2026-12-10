"""Responses API with durable exact requests, sanitized responses and no hidden edits."""
from pathlib import Path
import hashlib
import json
import os
import re
import time
import requests


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(obj):
    return hashlib.sha256(encode(obj).encode('utf-8')).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(p)


def parse(text):
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.I)
        text = re.sub(r'\s*```$', '', text)
    value = json.loads(text, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    if not isinstance(value, dict): raise ValueError('Expected JSON object')
    return value


class API:
    def _endpoint(self):
        return self.protocol.get('api_endpoint') or os.environ['LLM_RULE_API_ENDPOINT']

    def __init__(self, protocol, run_root):
        self.protocol = protocol; self.root = Path(run_root)

    def call(self, domain, stage, messages):
        if (self.root / 'holdout_started.json').exists():
            raise RuntimeError('API disabled after final test access')
        secret_file = os.environ.get('LLM_DIRECT_SECRET_FILE')
        key = read(secret_file)['api_key'] if secret_file else os.environ.get('LLM_RULE_API_KEY')
        if not key: raise RuntimeError('API key not configured')
        payload = {'model': self.protocol.get('api_model', os.environ.get('LLM_RULE_API_MODEL', '')), 'input': messages,
                   'max_output_tokens': 14000, 'store': False}
        identity = digest({'endpoint': self._endpoint(), 'payload': payload})
        folder = self.root / domain / 'api_calls' / stage
        folder.mkdir(parents=True, exist_ok=True)
        request_path = folder / 'request.json'
        request = {'identity': identity, 'endpoint': self._endpoint(), 'payload': payload}
        if request_path.exists():
            if read(request_path) != request: raise RuntimeError('Existing API stage has different request')
        else: write(request_path, request)
        if (folder / 'parsed.json').exists():
            cached = read(folder / 'parsed.json')
            if cached['identity'] != identity: raise RuntimeError('API cache identity mismatch')
            return cached['parsed']
        prompt = '\n\n'.join('[' + m['role'] + ']\n' + m['content'] for m in messages)
        (folder / 'prompt.md').write_text(prompt, encoding='utf-8')
        failures = []
        for attempt in range(3):
            raw_path = folder / f'raw_attempt{attempt}.json'
            if raw_path.exists():
                saved = read(raw_path)
                # Never re-charge an already completed malformed response on resume.
                if saved.get('http_status') == 200:
                    try:
                        parsed = self.extract(saved['response'])
                        write(folder / 'parsed.json', {'identity': identity, 'parsed': parsed})
                        return parsed
                    except ValueError:
                        raise RuntimeError('Completed response is not valid JSON; raw response preserved')
                continue
            start = time.time()
            print(encode({'event': 'api_start', 'domain': domain, 'stage': stage, 'attempt': attempt}), flush=True)
            try:
                with requests.Session() as session:
                    session.trust_env = False
                    response = session.post(self._endpoint(), json=payload,
                        headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'},
                        timeout=(25, 420))
                safe_text = response.text.replace(key, '[REDACTED]')
                try: body = json.loads(safe_text)
                except ValueError: body = {'non_json_response': safe_text[:2000]}
                saved = {'identity': identity, 'http_status': response.status_code,
                         'started_unix': start, 'ended_unix': time.time(), 'response': body}
                write(raw_path, saved)
                if response.status_code != 200:
                    failures.append({'attempt': attempt, 'http_status': response.status_code})
                    if response.status_code not in (408, 429, 500, 502, 503, 504): break
                    continue
                parsed = self.extract(body)
                write(folder / 'parsed.json', {'identity': identity, 'parsed': parsed})
                print(encode({'event': 'api_complete', 'domain': domain, 'stage': stage,
                              'returned_model': body.get('model'), 'usage': body.get('usage')}), flush=True)
                return parsed
            except requests.RequestException as exc:
                failures.append({'attempt': attempt, 'error_type': type(exc).__name__})
                write(raw_path, {'identity': identity, 'error_type': type(exc).__name__})
        write(folder / 'failure.json', {'identity': identity, 'failures': failures})
        raise RuntimeError('API call failed; sanitized details saved in ' + str(folder))

    @staticmethod
    def extract(body):
        if body.get('status') in ('failed', 'incomplete', 'cancelled'):
            raise ValueError('Incomplete response')
        texts = []
        for item in body.get('output', []):
            for part in item.get('content', []):
                if part.get('type') == 'refusal':
                    raise RuntimeError('Provider declined the request; response preserved')
                if part.get('type') == 'output_text': texts.append(part.get('text', ''))
        return parse('\n'.join(texts))

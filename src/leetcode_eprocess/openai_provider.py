from __future__ import annotations
import json, os
from pathlib import Path
from typing import Any
import time
import requests
from .jsonio import write_json
from .prompting import SYSTEM_PROMPT, choose_prompt_decision, render_search_prompt, response_json_schema
from .runner import strip_code_fences
from .types import AttemptRecord, ProblemSpec

class OpenAIAttemptProvider:
    def __init__(self, *, task_id: str, artifacts_root: str | Path, config: dict[str, Any], session: requests.Session | None = None):
        self.task_id = task_id
        self.artifacts_root = Path(artifacts_root)
        self.config = config
        self.session = session or requests.Session()
        self._attempts: list[AttemptRecord] = []
        self._last_openai_retry_count = 0
    def next_attempt(self, problem: ProblemSpec, history: list[dict[str, Any]]) -> AttemptRecord | None:
        attempt_id = f"attempt_{len(history) + 1:03d}"
        attempt_dir = self.artifacts_root / f"task_{problem.task_id}" / attempt_id
        attempt_dir.mkdir(parents=True, exist_ok=True)
        llm_cfg = self.config['llm']
        search_cfg = self.config['search_control']
        decision = choose_prompt_decision(history, small_failure_threshold=search_cfg['small_failure_threshold'], moderate_failure_threshold=search_cfg['moderate_failure_threshold'])
        previous = self._attempts[-1] if self._attempts else None
        previous_code = Path(previous.code_path).read_text(encoding='utf-8') if previous else None
        prompt = render_search_prompt(problem, history, decision, previous_code, llm_cfg['max_history_items'])
        (attempt_dir / 'prompt.md').write_text(prompt, encoding='utf-8')
        (attempt_dir / 'history_snapshot.json').write_text(json.dumps(history, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        code_path = attempt_dir / 'candidate.py'
        request_path = attempt_dir / 'request.json'
        response_path = attempt_dir / 'response.json'
        structured_path = attempt_dir / 'structured_response.json'
        checkpoint_path = attempt_dir / 'checkpoint_metadata.json'
        resumed_from_checkpoint = False
        if decision.use_previous_code_without_model:
            if previous_code is None:
                raise RuntimeError('cannot reuse missing previous code')
            parsed = {'summary': 'Reused previous candidate for confirmation.', 'python_code': previous_code}
            write_json(request_path, {'note': 'no API call; reused previous code'})
            write_json(response_path, {'note': 'no API call; reused previous code'})
            response_payload = {}
            api_latency_sec = 0.0
            self._last_openai_retry_count = 0
        else:
            request_payload = self._build_request(prompt, problem, attempt_id)
            if request_path.exists():
                existing_request = json.loads(request_path.read_text(encoding='utf-8'))
                if existing_request != request_payload:
                    raise RuntimeError(
                        f'attempt checkpoint request differs from the current request: {request_path}'
                    )
            else:
                write_json(request_path, request_payload)

            checkpoint_metadata: dict[str, Any] = {}
            if checkpoint_path.exists():
                try:
                    checkpoint_metadata = json.loads(checkpoint_path.read_text(encoding='utf-8'))
                except (OSError, TypeError, ValueError, json.JSONDecodeError):
                    checkpoint_metadata = {}
            if response_path.exists():
                try:
                    response_payload = json.loads(response_path.read_text(encoding='utf-8'))
                    parsed = self._parse_response(response_payload)
                    api_latency_sec = float(checkpoint_metadata.get('api_latency_sec', 0.0))
                    self._last_openai_retry_count = int(checkpoint_metadata.get('openai_retry_count', 0))
                    resumed_from_checkpoint = True
                except (OSError, TypeError, ValueError, json.JSONDecodeError, RuntimeError):
                    resumed_from_checkpoint = False

            if not resumed_from_checkpoint:
                start = time.time()
                response_payload = self._create_response(request_payload)
                api_latency_sec = time.time() - start
                write_json(response_path, response_payload)
                parsed = self._parse_response(response_payload)
        write_json(structured_path, parsed)
        code_path.write_text(strip_code_fences(str(parsed['python_code'])).rstrip() + '\n', encoding='utf-8')
        usage = response_payload.get('usage') or {}
        write_json(
            checkpoint_path,
            {
                'api_latency_sec': api_latency_sec,
                'openai_retry_count': self._last_openai_retry_count,
                'completed': True,
            },
        )
        attempt = AttemptRecord(attempt_id, problem.task_id, 'openai', code_path, {'summary': parsed.get('summary', ''), 'model': llm_cfg['model'], 'prompt_path': str(attempt_dir / 'prompt.md'), 'request_path': str(request_path), 'response_path': str(response_path), 'structured_response_path': str(structured_path), 'controller_mode': decision.mode, 'used_model_call': not decision.use_previous_code_without_model, 'api_latency_sec': api_latency_sec, 'usage': usage, 'input_tokens': usage.get('input_tokens'), 'output_tokens': usage.get('output_tokens'), 'total_tokens': usage.get('total_tokens'), 'cost': usage.get('cost') or response_payload.get('cost'), 'openai_retry_count': self._last_openai_retry_count, 'recovered_from_malformed_json': bool(parsed.get('recovered_from_malformed_json')), 'resumed_from_checkpoint': resumed_from_checkpoint})
        self._attempts.append(attempt)
        return attempt
    def _build_request(self, prompt: str, problem: ProblemSpec, attempt_id: str) -> dict[str, Any]:
        llm = self.config['llm']
        payload: dict[str, Any] = {'model': llm['model'], 'instructions': SYSTEM_PROMPT, 'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': prompt}]}], 'max_output_tokens': llm['max_output_tokens'], 'store': llm.get('store', False), 'text': {'format': {'type': 'json_schema', 'name': 'leetcode_solution', 'strict': True, 'schema': response_json_schema()}}, 'metadata': {'task_id': problem.task_id, 'attempt_id': attempt_id}}
        model = str(llm['model']).lower()
        if not (model.startswith('gpt-5') or model.startswith('o')):
            payload['temperature'] = self.config['attempt_provider'].get('temperature', 0.2)
        if llm.get('reasoning_effort') and (model.startswith('gpt-5') or model.startswith('o')):
            payload['reasoning'] = {'effort': llm['reasoning_effort']}
        return payload
    def _create_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._load_env()
        llm = self.config['llm']
        api_key = os.environ.get(llm['api_key_env_var'])
        if not api_key:
            raise ValueError(f"Missing {llm['api_key_env_var']}; set it in the shell or .env")
        max_retries = int(llm.get('max_retries', 0))
        delay_sec = float(llm.get('retry_initial_delay_sec', 1.0))
        backoff = float(llm.get('retry_backoff', 2.0))
        retryable_status_codes = {408, 409, 429}
        last_error: BaseException | None = None
        self._last_openai_retry_count = 0
        for retry_count in range(max_retries + 1):
            try:
                response = self.session.post(f"{llm['api_base'].rstrip('/')}/responses", headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}, json=payload, timeout=llm['timeout_sec'])
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError) as exc:
                last_error = exc
                if retry_count >= max_retries:
                    raise RuntimeError(f"OpenAI request failed after {retry_count + 1} attempt(s): {exc}") from exc
                _sleep_before_retry(delay_sec, backoff, retry_count)
                continue
            except requests.exceptions.RequestException as exc:
                last_error = exc
                if retry_count >= max_retries:
                    raise RuntimeError(f"OpenAI request failed after {retry_count + 1} attempt(s): {exc}") from exc
                _sleep_before_retry(delay_sec, backoff, retry_count)
                continue

            if response.ok:
                payload = response.json()
                self._last_openai_retry_count = retry_count
                return payload

            is_retryable_status = response.status_code in retryable_status_codes or response.status_code >= 500
            if retry_count >= max_retries or not is_retryable_status:
                raise RuntimeError(f"OpenAI request failed {response.status_code}: {response.text[:2000]}")
            last_error = RuntimeError(f"OpenAI retryable status {response.status_code}: {response.text[:500]}")
            _sleep_before_retry(delay_sec, backoff, retry_count)

        raise RuntimeError(f"OpenAI request failed after {max_retries + 1} attempt(s): {last_error}")
    def _parse_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = _extract_text(payload)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            parsed = _repair_response_json(text, exc)
        if not isinstance(parsed, dict) or 'python_code' not in parsed:
            raise RuntimeError('model JSON missing python_code')
        return parsed
    def _load_env(self) -> None:
        if os.environ.get(self.config['llm']['api_key_env_var']):
            return
        env_path = Path.cwd() / '.env'
        if not env_path.exists():
            return
        for line in env_path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

class ReferenceAttemptProvider:
    def __init__(self):
        self.used = False
    def next_attempt(self, problem: ProblemSpec, history: list[dict[str, Any]]) -> AttemptRecord | None:
        if self.used:
            return None
        self.used = True
        if problem.reference_solution_path is None:
            raise ValueError(f'problem {problem.task_id} has no reference solution')
        return AttemptRecord('reference_001', problem.task_id, 'reference', problem.reference_solution_path)

def _extract_text(payload: dict[str, Any]) -> str:
    for item in payload.get('output') or []:
        if item.get('type') != 'message':
            continue
        for content in item.get('content') or []:
            if content.get('type') == 'output_text':
                return content.get('text', '')
            if content.get('type') == 'refusal':
                raise RuntimeError(f"model refused: {content.get('refusal', '')}")
    if isinstance(payload.get('output_text'), str):
        return payload['output_text']
    raise RuntimeError('could not extract text from model response')

def _sleep_before_retry(delay_sec: float, backoff: float, retry_count: int) -> None:
    if delay_sec <= 0:
        return
    time.sleep(delay_sec * (backoff ** retry_count))

def _repair_response_json(text: str, original_error: json.JSONDecodeError) -> dict[str, Any]:
    summary = _extract_json_string_field(text, 'summary') or f'Recovered from malformed JSON: {original_error}'
    code = _extract_json_string_field(text, 'python_code') or _extract_fenced_code(text) or _extract_class_solution_code(text)
    if not code:
        raise RuntimeError(f'model did not return JSON: {original_error}: {text[:1000]}') from original_error
    return {'summary': summary, 'python_code': code, 'recovered_from_malformed_json': True}

def _extract_json_string_field(text: str, field: str) -> str | None:
    field_token = json.dumps(field)
    start = text.find(field_token)
    if start < 0:
        return None
    colon = text.find(':', start + len(field_token))
    if colon < 0:
        return None
    quote = text.find('"', colon + 1)
    if quote < 0:
        return None
    index = quote + 1
    escaped = False
    while index < len(text):
        char = text[index]
        if escaped:
            escaped = False
        elif char == '\\':
            escaped = True
        elif char == '"':
            raw = text[quote:index + 1]
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                return None
            return value if isinstance(value, str) else None
        index += 1
    return None

def _extract_fenced_code(text: str) -> str | None:
    start = text.find('```')
    while start >= 0:
        body_start = text.find('\n', start + 3)
        if body_start < 0:
            return None
        end = text.find('```', body_start + 1)
        if end < 0:
            return None
        code = text[body_start + 1:end].strip()
        if 'class Solution' in code:
            return code
        start = text.find('```', end + 3)
    return None

def _extract_class_solution_code(text: str) -> str | None:
    start = text.find('class Solution')
    if start < 0:
        return None
    tail = text[start:]
    for marker in ['\n```', '\n\n#', '\n\nExplanation:', '\n\nSummary:']:
        marker_index = tail.find(marker)
        if marker_index > 0:
            tail = tail[:marker_index]
            break
    return tail.strip() or None

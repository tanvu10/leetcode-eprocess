from __future__ import annotations
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any
from .dataset import ensure_case_split, load_case_split, load_cases, load_problem, subset_cases
from .evaluator import CandidateEvaluator
from .evalues import compute_binomial_lr_log_evalue, exp_or_boundary, should_stop_log, update_log_eprocess
from .jsonio import append_jsonl, read_json, write_json
from .openai_provider import OpenAIAttemptProvider, ReferenceAttemptProvider
from .runner import PythonCaseRunner
from .types import AttemptRecord, EValueStep, HistoryEntry, LoopState, dataclass_to_dict

def run_tasks(*, config: dict[str, Any], task_ids: list[str], run_label: str | None = None, provider_type: str | None = None, certification_rounds: int = 3, skip_certification: bool = False, overwrite_splits: bool = False, continue_on_error: bool = True, resume: bool = False) -> dict[str, Any]:
    runs_root = Path(config['paths']['runs_root'])
    label = run_label or datetime.now(timezone.utc).strftime('llm_procedure_%Y%m%dT%H%M%SZ')
    procedure_root = runs_root / label
    procedure_root.mkdir(parents=True, exist_ok=resume)
    write_json(procedure_root / 'config_snapshot.json', config)
    runner = PythonCaseRunner(config['paths']['temp_root'], timeout_sec=config['execution']['timeout_sec'], cleanup_workdir=config['execution'].get('cleanup_workdir', True))
    evaluator = CandidateEvaluator(runner)
    summary_path = procedure_root / 'procedure_summary.json'
    summary = read_json(summary_path) if resume and summary_path.exists() else {'procedure_root': str(procedure_root), 'task_ids': task_ids, 'tasks': []}
    completed = {task.get('task_id') for task in summary.get('tasks', []) if task.get('status') != 'error'}
    total_tasks = len(task_ids)
    print(f"procedure_root: {procedure_root}", flush=True)
    print(f"selected_tasks: {total_tasks}", flush=True)
    for index, task_id in enumerate(task_ids, start=1):
        if task_id in completed:
            print(f"\n[{index}/{total_tasks}] skipping already completed {task_id}", flush=True)
            continue
        print(f"\n[{index}/{total_tasks}] starting {task_id}", flush=True)
        try:
            task_summary = run_one_task(config=config, task_id=task_id, procedure_root=procedure_root, evaluator=evaluator, provider_type=provider_type or config['attempt_provider']['provider_type'], certification_rounds=certification_rounds, skip_certification=skip_certification, overwrite_splits=overwrite_splits)
            task_summary['status'] = 'ok'
        except Exception as exc:
            task_summary = {
                'status': 'error',
                'task_id': task_id,
                'error_type': type(exc).__name__,
                'error': str(exc),
            }
            print(f"[{index}/{total_tasks}] error {task_summary}", flush=True)
            if not continue_on_error:
                raise
        summary['tasks'].append(task_summary)
        write_json(procedure_root / 'procedure_summary.json', summary)
        print_task_progress(index, total_tasks, task_summary, procedure_root)
    return summary

def print_task_progress(index: int, total_tasks: int, task_summary: dict[str, Any], procedure_root: Path) -> None:
    search = task_summary.get('search') or {}
    cert = task_summary.get('certification') or {}
    if task_summary.get('status') == 'error':
        print(f"[{index}/{total_tasks}] recorded error for {task_summary.get('task_id')}: {task_summary.get('error')}", flush=True)
        print(f"summary_so_far: {procedure_root / 'procedure_summary.json'}", flush=True)
        return
    message = {
        'progress': f'{index}/{total_tasks}',
        'task_id': task_summary.get('task_id'),
        'difficulty': task_summary.get('difficulty'),
        'search_stop': search.get('stop_reason'),
        'search_attempts': search.get('attempt_count'),
        'search_best_z_fail': search.get('best_z_fail'),
        'cert_stop': cert.get('stop_reason') if cert else None,
        'cert_attempts': cert.get('attempt_count') if cert else None,
        'cert_best_z_fail': cert.get('best_z_fail') if cert else None,
    }
    print(f"[{index}/{total_tasks}] finished {message}", flush=True)
    print(f"summary_so_far: {procedure_root / 'procedure_summary.json'}", flush=True)

def run_one_task(*, config: dict[str, Any], task_id: str, procedure_root: Path, evaluator: CandidateEvaluator, provider_type: str, certification_rounds: int, skip_certification: bool, overwrite_splits: bool) -> dict[str, Any]:
    data_root = Path(config['paths']['data_root'])
    problem = load_problem(data_root, task_id)
    cases = load_cases(data_root, task_id)
    ensure_case_split(
        data_root,
        task_id,
        seed=config['sampling']['split_seed'],
        search_fraction=config['sampling']['search_fraction'],
        certification_fraction=config['sampling']['certification_fraction'],
        overwrite=overwrite_splits,
    )
    split = load_case_split(data_root, task_id)
    search_cases = subset_cases(cases, split['search_indices'])
    cert_cases = subset_cases(cases, split['certification_indices'])
    task_root = procedure_root / f'task_{task_id}'
    task_root.mkdir(parents=True, exist_ok=True)
    if provider_type == 'reference':
        provider = ReferenceAttemptProvider()
    elif provider_type == 'openai':
        provider = OpenAIAttemptProvider(task_id=task_id, artifacts_root=task_root / 'llm_attempts', config=config)
    else:
        raise ValueError(f'unknown provider_type {provider_type!r}')
    search_state = run_search_loop(config=config, problem=problem, cases=search_cases, evaluator=evaluator, provider=provider, run_root=task_root / 'search')
    selected = select_candidate(search_state, task_id)
    certification_summary = None
    if not skip_certification and selected is not None:
        cert_state = run_certification_loop(config=config, problem=problem, cases=cert_cases, evaluator=evaluator, attempt=selected, run_root=task_root / 'certification', rounds=certification_rounds)
        certification_summary = cert_state.final_summary()
    return {'task_id': task_id, 'difficulty': problem.difficulty, 'case_count': len(cases), 'split': split, 'search': search_state.final_summary(), 'selected_candidate': dataclass_to_dict(selected) if selected else None, 'certification': certification_summary}

def run_search_loop(*, config: dict[str, Any], problem, cases, evaluator, provider, run_root: Path) -> LoopState:
    run_root.mkdir(parents=True, exist_ok=True)
    initial_capital = config['evalues']['initial_capital']
    state = LoopState(problem.task_id, alpha=config['evalues']['alpha'], current_M=initial_capital, current_log_M=math.log(initial_capital))
    search_sample_seed = f"{config['sampling']['split_seed']}:{problem.task_id}:search_panel"
    while state.attempt_count < config['attempt_provider']['max_attempts']:
        attempt = provider.next_attempt(problem, state.provider_history())
        if attempt is None:
            break
        append_jsonl(run_root / 'attempts.jsonl', dataclass_to_dict(attempt))
        grading = evaluator.evaluate_attempt(attempt=attempt, problem=problem, cases=cases, sample_size=config['sampling']['search_case_sample_size'], seed=search_sample_seed, sample_with_replacement=config['sampling'].get('sample_with_replacement', False))
        append_jsonl(run_root / 'grading.jsonl', dataclass_to_dict(grading))
        entry = build_history_entry(config, attempt, grading, state.current_log_M, enable_stopping=False)
        append_jsonl(run_root / 'eprocess.jsonl', dataclass_to_dict(entry.evalue))
        state.history.append(entry)
        state.current_M = entry.evalue.M_t
        state.current_log_M = entry.evalue.log_M_t
        update_best(state, entry)
        if entry.evalue.z_fail == 0:
            state.stopped = True; state.stop_reason = 'zero_fail_on_search_panel'; break
    if state.stop_reason is None:
        state.stop_reason = 'max_attempts_reached' if state.attempt_count >= config['attempt_provider']['max_attempts'] else 'attempt_provider_exhausted'
    write_json(run_root / 'final_summary.json', state.final_summary())
    return state

def run_certification_loop(*, config: dict[str, Any], problem, cases, evaluator, attempt: AttemptRecord, run_root: Path, rounds: int) -> LoopState:
    run_root.mkdir(parents=True, exist_ok=True)
    initial_capital = config['evalues']['initial_capital']
    state = LoopState(problem.task_id, alpha=config['evalues']['alpha'], current_M=initial_capital, current_log_M=math.log(initial_capital), best_attempt_id=attempt.attempt_id, best_code_path=str(attempt.code_path))
    for idx in range(rounds):
        round_attempt = AttemptRecord(f'{attempt.attempt_id}_cert_{idx + 1:03d}', attempt.task_id, f'{attempt.provider_type}_certification', attempt.code_path, dict(attempt.metadata))
        append_jsonl(run_root / 'attempts.jsonl', dataclass_to_dict(round_attempt))
        grading = evaluator.evaluate_attempt(attempt=round_attempt, problem=problem, cases=cases, sample_size=config['sampling']['certification_case_sample_size'], seed=f"{config['sampling']['split_seed']}:{problem.task_id}:certification:{idx}", sample_with_replacement=True)
        append_jsonl(run_root / 'grading.jsonl', dataclass_to_dict(grading))
        entry = build_history_entry(config, round_attempt, grading, state.current_log_M)
        append_jsonl(run_root / 'eprocess.jsonl', dataclass_to_dict(entry.evalue))
        state.history.append(entry)
        state.current_M = entry.evalue.M_t
        state.current_log_M = entry.evalue.log_M_t
        state.best_z_fail = entry.evalue.z_fail
        if entry.stopped_after_attempt:
            state.stopped = True; state.stop_reason = 'threshold_crossed'; break
    if state.stop_reason is None:
        state.stop_reason = 'max_certification_rounds_reached'
    write_json(run_root / 'final_summary.json', state.final_summary())
    return state

def build_history_entry(config: dict[str, Any], attempt: AttemptRecord, grading, current_log_M: float, *, enable_stopping: bool = True) -> HistoryEntry:
    q0, q1 = config['evalues']['q0'], config['evalues']['q1']
    log_e_t = compute_binomial_lr_log_evalue(grading.failure_cases, grading.total_cases, q0, q1)
    log_M_t = update_log_eprocess(current_log_M, log_e_t)
    e_t = exp_or_boundary(log_e_t)
    M_prev = exp_or_boundary(current_log_M)
    M_t = exp_or_boundary(log_M_t)
    step = EValueStep(attempt.attempt_id, grading.failure_cases, grading.total_cases, q0, q1, e_t, M_prev, M_t, log_e_t, current_log_M, log_M_t)
    return HistoryEntry(attempt=attempt, grading=grading, evalue=step, stopped_after_attempt=enable_stopping and should_stop_log(log_M_t, config['evalues']['alpha']))

def update_best(state: LoopState, entry: HistoryEntry) -> None:
    if state.best_z_fail is None or entry.evalue.z_fail < state.best_z_fail:
        entry.became_best_candidate = True
        state.best_attempt_id = entry.attempt.attempt_id
        state.best_code_path = str(entry.attempt.code_path)
        state.best_z_fail = entry.evalue.z_fail
        state.last_improvement_attempt_index = state.attempt_count

def select_candidate(state: LoopState, task_id: str) -> AttemptRecord | None:
    if not state.best_code_path or not state.best_attempt_id:
        return None
    return AttemptRecord(state.best_attempt_id, task_id, 'selected_best', Path(state.best_code_path))

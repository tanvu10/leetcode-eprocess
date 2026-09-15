from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

class AttemptStatus(Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    TIMEOUT = "timeout"

class FailureReason(Enum):
    PASS = "pass"
    ASSERTION_FAILED = "assertion_failed"
    RUNTIME_ERROR = "runtime_error"
    TIMEOUT = "timeout"
    SYNTAX_ERROR = "syntax_error"
    MISSING_ENTRYPOINT = "missing_entrypoint"

@dataclass(slots=True)
class ProblemSpec:
    task_id: str
    question_id: int
    difficulty: str
    tags: list[str]
    problem_description: str
    starter_code: str
    entry_point: str
    estimated_date: str | None = None
    source_split: str | None = None
    reference_solution_path: Path | None = None
    cases_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(slots=True)
class TestCase:
    task_id: str
    case_id: str
    assertion: str
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(slots=True)
class AttemptRecord:
    attempt_id: str
    task_id: str
    provider_type: str
    code_path: Path
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(slots=True)
class ExecutionResult:
    task_id: str
    attempt_id: str
    case_id: str
    status: AttemptStatus
    reason: FailureReason
    return_code: int | None = None
    duration_sec: float | None = None
    stdout: str = ""
    stderr: str = ""
    work_dir: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(slots=True)
class FeedbackSummary:
    total_cases: int
    success_cases: int
    failure_cases: int
    failure_reason_counts: dict[str, int] = field(default_factory=dict)
    text_summary: str = ""
    runtime_sec_mean: float | None = None
    runtime_sec_max: float | None = None

@dataclass(slots=True)
class AttemptResult:
    task_id: str
    attempt_id: str
    total_cases: int
    success_cases: int
    failure_cases: int
    case_results: list[ExecutionResult] = field(default_factory=list)
    sampled_case_ids: list[str] = field(default_factory=list)
    feedback_summary: FeedbackSummary | None = None
    runtime_sec_total: float | None = None
    runtime_sec_mean: float | None = None
    runtime_sec_max: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    @property
    def success_rate(self) -> float:
        return self.success_cases / self.total_cases if self.total_cases else 0.0

@dataclass(slots=True)
class EValueStep:
    attempt_id: str
    z_fail: int
    m: int
    q0: float
    q1: float
    e_t: float
    M_prev: float
    M_t: float
    log_e_t: float
    log_M_prev: float
    log_M_t: float

@dataclass(slots=True)
class HistoryEntry:
    attempt: AttemptRecord
    grading: AttemptResult
    evalue: EValueStep
    became_best_candidate: bool = False
    stopped_after_attempt: bool = False

@dataclass(slots=True)
class LoopState:
    task_id: str
    alpha: float
    current_M: float
    current_log_M: float
    history: list[HistoryEntry] = field(default_factory=list)
    stopped: bool = False
    stop_reason: str | None = None
    best_attempt_id: str | None = None
    best_code_path: str | None = None
    best_z_fail: int | None = None
    zero_fail_streak: int = 0
    last_improvement_attempt_index: int | None = None
    @property
    def attempt_count(self) -> int:
        return len(self.history)
    def provider_history(self) -> list[dict[str, Any]]:
        return [{
            "attempt_id": e.attempt.attempt_id,
            "z_fail": e.evalue.z_fail,
            "m": e.evalue.m,
            "e_t": e.evalue.e_t,
            "M_t": e.evalue.M_t,
            "log_M_t": e.evalue.log_M_t,
            "feedback_summary": dataclass_to_dict(e.grading.feedback_summary),
            "code_path": str(e.attempt.code_path),
        } for e in self.history]
    def final_summary(self) -> dict[str, Any]:
        sampled_case_ids = [case_id for entry in self.history for case_id in entry.grading.sampled_case_ids]
        return {
            "task_id": self.task_id,
            "attempt_count": self.attempt_count,
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
            "final_M": self.current_M,
            "final_log_M": self.current_log_M,
            "best_attempt_id": self.best_attempt_id,
            "best_code_path": self.best_code_path,
            "best_z_fail": self.best_z_fail,
            "total_draws": sum(entry.grading.total_cases for entry in self.history),
            "unique_case_count": len(set(sampled_case_ids)),
            "total_failures": sum(entry.grading.failure_cases for entry in self.history),
        }

def dataclass_to_dict(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        return {key: dataclass_to_dict(getattr(value, key)) for key in value.__dataclass_fields__}
    if isinstance(value, Mapping):
        return {str(k): dataclass_to_dict(v) for k, v in value.items()}
    if isinstance(value, list):
        return [dataclass_to_dict(v) for v in value]
    if isinstance(value, tuple):
        return [dataclass_to_dict(v) for v in value]
    return value

from __future__ import annotations
import random
from collections import Counter
from statistics import mean
from .runner import PythonCaseRunner
from .types import AttemptRecord, AttemptResult, AttemptStatus, FeedbackSummary, ProblemSpec, TestCase

class CandidateEvaluator:
    def __init__(self, runner: PythonCaseRunner):
        self.runner = runner
    def select_cases(self, cases: list[TestCase], sample_size: int, seed: int | str, sample_with_replacement: bool = False) -> list[TestCase]:
        rng = random.Random(seed)
        if sample_with_replacement:
            return [rng.choice(cases) for _ in range(sample_size)]
        if sample_size >= len(cases):
            return list(cases)
        return [cases[i] for i in sorted(rng.sample(range(len(cases)), sample_size))]
    def evaluate_attempt(self, *, attempt: AttemptRecord, problem: ProblemSpec, cases: list[TestCase], sample_size: int, seed: int | str, sample_with_replacement: bool = False) -> AttemptResult:
        chosen = self.select_cases(cases, sample_size, seed, sample_with_replacement)
        return self.evaluate_cases(
            attempt=attempt,
            problem=problem,
            cases=chosen,
            sample_seed=seed,
            sample_with_replacement=sample_with_replacement,
            requested_sample_size=sample_size,
        )
    def evaluate_cases(self, *, attempt: AttemptRecord, problem: ProblemSpec, cases: list[TestCase], sample_seed: int | str, sample_with_replacement: bool, requested_sample_size: int | None = None) -> AttemptResult:
        results = [self.runner.run_case(attempt, problem, case) for case in cases]
        success = sum(r.status == AttemptStatus.SUCCESS for r in results)
        durations = [r.duration_sec for r in results if r.duration_sec is not None]
        feedback = self.build_feedback_summary(results)
        metadata = {
            "sample_seed": str(sample_seed),
            "sample_with_replacement": sample_with_replacement,
            "requested_sample_size": requested_sample_size if requested_sample_size is not None else len(cases),
        }
        return AttemptResult(problem.task_id, attempt.attempt_id, len(results), success, len(results) - success, results, [c.case_id for c in cases], feedback, sum(durations) if durations else None, mean(durations) if durations else None, max(durations) if durations else None, metadata)
    def build_feedback_summary(self, results) -> FeedbackSummary:
        counts = Counter(r.reason.value for r in results if r.status != AttemptStatus.SUCCESS)
        total = len(results)
        success = sum(r.status == AttemptStatus.SUCCESS for r in results)
        durations = [r.duration_sec for r in results if r.duration_sec is not None]
        failure = total - success
        text = f'Passed all {total} sampled assertion tests.' if failure == 0 else f"Passed {success}/{total} sampled assertion tests. Failures: " + ', '.join(f'{count} {name}' for name, count in counts.most_common()) + '.'
        return FeedbackSummary(total, success, failure, dict(counts), text, mean(durations) if durations else None, max(durations) if durations else None)

import json
import subprocess

from leetcode_eprocess.evaluator import CandidateEvaluator
from leetcode_eprocess.runner import PythonCaseRunner
from leetcode_eprocess.types import AttemptRecord, AttemptStatus, ProblemSpec, TestCase, dataclass_to_dict

def test_runner_executes_solution(tmp_path):
    code = tmp_path / 'candidate.py'
    code.write_text('class Solution:\n    def add(self, a, b):\n        return a + b\n', encoding='utf-8')
    problem = ProblemSpec('toy', 0, 'Medium', [], '', '', 'Solution().add')
    cases = [TestCase('toy', 'case_0001', 'assert candidate(a = 2,b = 3) == 5')]
    evaluator = CandidateEvaluator(PythonCaseRunner(tmp_path / 'tmp', timeout_sec=3))
    result = evaluator.evaluate_attempt(attempt=AttemptRecord('a1', 'toy', 'unit', code), problem=problem, cases=cases, sample_size=1, seed=0)
    assert result.failure_cases == 0


def test_runner_timeout_output_is_json_serializable_text(tmp_path, monkeypatch):
    code = tmp_path / 'candidate.py'
    code.write_text('class Solution:\n    def add(self, a, b):\n        return a + b\n', encoding='utf-8')
    problem = ProblemSpec('toy', 0, 'Medium', [], '', '', 'Solution().add')
    case = TestCase('toy', 'case_0001', 'assert candidate(a=2, b=3) == 5')

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=args[0],
            timeout=1,
            output=b'partial stdout \xff',
            stderr=b'partial stderr \xfe',
        )

    monkeypatch.setattr(subprocess, 'run', timeout)
    result = PythonCaseRunner(tmp_path / 'tmp', timeout_sec=1).run_case(
        AttemptRecord('a1', 'toy', 'unit', code),
        problem,
        case,
    )

    assert result.status is AttemptStatus.TIMEOUT
    assert isinstance(result.stdout, str)
    assert isinstance(result.stderr, str)
    assert 'partial stdout' in result.stdout
    json.dumps(dataclass_to_dict(result))

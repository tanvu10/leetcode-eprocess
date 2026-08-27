from leetcode_eprocess.evaluator import CandidateEvaluator
from leetcode_eprocess.runner import PythonCaseRunner
from leetcode_eprocess.types import AttemptRecord, ProblemSpec, TestCase

def test_runner_executes_solution(tmp_path):
    code = tmp_path / 'candidate.py'
    code.write_text('class Solution:\n    def add(self, a, b):\n        return a + b\n', encoding='utf-8')
    problem = ProblemSpec('toy', 0, 'Medium', [], '', '', 'Solution().add')
    cases = [TestCase('toy', 'case_0001', 'assert candidate(a = 2,b = 3) == 5')]
    evaluator = CandidateEvaluator(PythonCaseRunner(tmp_path / 'tmp', timeout_sec=3))
    result = evaluator.evaluate_attempt(attempt=AttemptRecord('a1', 'toy', 'unit', code), problem=problem, cases=cases, sample_size=1, seed=0)
    assert result.failure_cases == 0


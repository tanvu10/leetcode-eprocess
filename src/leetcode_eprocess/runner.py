from __future__ import annotations
import subprocess, sys, tempfile, textwrap, time
from pathlib import Path
from .types import AttemptRecord, AttemptStatus, ExecutionResult, FailureReason, ProblemSpec, TestCase

COMMON_PREAMBLE = """
from __future__ import annotations
import bisect, collections, functools, heapq, itertools, math, operator, random, string
from bisect import *
from collections import *
from functools import *
from heapq import *
from itertools import *
from math import *
from operator import *
from string import *
from typing import *
try:
    from sortedcontainers import SortedList
except Exception:
    class SortedList(list):
        def add(self, value):
            import bisect as _bisect
            _bisect.insort(self, value)
        def discard(self, value):
            i = self.bisect_left(value)
            if i < len(self) and self[i] == value:
                self.pop(i)
        def bisect_left(self, value):
            import bisect as _bisect
            return _bisect.bisect_left(self, value)
        def bisect_right(self, value):
            import bisect as _bisect
            return _bisect.bisect_right(self, value)
inf = float('inf')
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def list_node(values):
    dummy = ListNode(0)
    cur = dummy
    for value in values:
        cur.next = ListNode(value)
        cur = cur.next
    return dummy.next

def list_values(node):
    out = []
    seen = 0
    while node is not None and seen < 100000:
        out.append(node.val)
        node = node.next
        seen += 1
    return out

def is_same_list(a, b):
    return list_values(a) == list_values(b)
class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

def tree_node(values):
    values = list(values)
    if not values:
        return None
    root = TreeNode(values[0]) if values[0] is not None else None
    queue = collections.deque([root])
    i = 1
    while queue and i < len(values):
        node = queue.popleft()
        if node is None:
            continue
        if i < len(values) and values[i] is not None:
            node.left = TreeNode(values[i])
        queue.append(node.left)
        i += 1
        if i < len(values) and values[i] is not None:
            node.right = TreeNode(values[i])
        queue.append(node.right)
        i += 1
    return root

def tree_values(root):
    if root is None:
        return []
    out = []
    queue = collections.deque([root])
    while queue:
        node = queue.popleft()
        if node is None:
            out.append(None)
        else:
            out.append(node.val)
            queue.append(node.left)
            queue.append(node.right)
    while out and out[-1] is None:
        out.pop()
    return out

def is_same_tree(a, b):
    return tree_values(a) == tree_values(b)

def is_same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= 1e-6
    return a == b
"""

def strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith('```'):
        lines = stripped.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == '```':
            lines = lines[:-1]
        return '\n'.join(lines).strip()
    return stripped

class PythonCaseRunner:
    def __init__(self, temp_root: str | Path, *, timeout_sec: int = 8, cleanup_workdir: bool = True):
        self.temp_root = Path(temp_root)
        self.timeout_sec = timeout_sec
        self.cleanup_workdir = cleanup_workdir
        self.temp_root.mkdir(parents=True, exist_ok=True)
    def run_case(self, attempt: AttemptRecord, problem: ProblemSpec, case: TestCase) -> ExecutionResult:
        start = time.time()
        code = strip_code_fences(Path(attempt.code_path).read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory(prefix=f'{problem.task_id}-{case.case_id}-', dir=self.temp_root) as tmp:
            work_dir = Path(tmp)
            driver = work_dir / 'driver.py'
            driver.write_text(self._build_driver(code, problem, case), encoding='utf-8')
            try:
                proc = subprocess.run([sys.executable, str(driver)], cwd=work_dir, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=self.timeout_sec)
            except subprocess.TimeoutExpired as exc:
                # TimeoutExpired can expose bytes even when subprocess.run was
                # called with text=True. Normalize here so grading records are
                # always JSON serializable.
                stdout = _subprocess_text(exc.stdout)[-4000:]
                stderr = _subprocess_text(exc.stderr)[-4000:]
                return ExecutionResult(problem.task_id, attempt.attempt_id, case.case_id, AttemptStatus.TIMEOUT, FailureReason.TIMEOUT, duration_sec=time.time() - start, stdout=stdout, stderr=stderr, work_dir=work_dir if not self.cleanup_workdir else None)
            reason = self._reason_from_result(proc.returncode, proc.stderr)
            status = AttemptStatus.SUCCESS if proc.returncode == 0 else AttemptStatus.FAILURE
            return ExecutionResult(problem.task_id, attempt.attempt_id, case.case_id, status, reason, proc.returncode, time.time() - start, proc.stdout[-4000:], proc.stderr[-4000:], work_dir if not self.cleanup_workdir else None)
    def _build_driver(self, code: str, problem: ProblemSpec, case: TestCase) -> str:
        return '\n'.join([COMMON_PREAMBLE, '# candidate code', code, '', 'try:', f'    candidate = {problem.entry_point}', 'except Exception as exc:', "    raise RuntimeError('missing or invalid entry point') from exc", '', 'def check_case(candidate):', textwrap.indent(case.assertion, '    '), '', 'check_case(candidate)', ''])
    def _reason_from_result(self, return_code: int, stderr: str) -> FailureReason:
        if return_code == 0:
            return FailureReason.PASS
        if 'SyntaxError' in stderr or 'IndentationError' in stderr:
            return FailureReason.SYNTAX_ERROR
        if 'missing or invalid entry point' in stderr or 'AttributeError' in stderr or "NameError: name 'Solution'" in stderr:
            return FailureReason.MISSING_ENTRYPOINT
        if 'AssertionError' in stderr:
            return FailureReason.ASSERTION_FAILED
        return FailureReason.RUNTIME_ERROR


def _subprocess_text(value: str | bytes | None) -> str:
    if value is None:
        return ''
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')
    return value

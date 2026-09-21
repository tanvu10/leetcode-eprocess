from __future__ import annotations

import json
import os
import random
import signal
import sys
import textwrap
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from leetcode_eprocess.runner import COMMON_PREAMBLE


class CaseTimeout(BaseException):
    pass


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    code = str(payload["code"])
    entry_point = str(payload["entry_point"])
    timeout_sec = float(payload["timeout_sec"])
    random_seed_root = str(payload.get("candidate_random_seed") or "candidate-random-default")
    isolation = str(payload.get("case_isolation") or "fork_per_case")
    memory_limit_mb = int(payload.get("memory_limit_mb") or 0)
    try:
        compiled_code = compile(code, "<candidate>", "exec")
    except (SyntaxError, IndentationError):
        return {
            "case_isolation": isolation,
            "case_results": [
                {
                    "case_id": str(case["case_id"]),
                    "status": "failure",
                    "reason": "syntax_error",
                    "return_code": 1,
                    "duration_sec": 0.0,
                }
                for case in payload["cases"]
            ],
        }
    compiled_preamble = compile(COMMON_PREAMBLE, "<common_preamble>", "exec")
    prepared_cases = [
        (
            str(case["case_id"]),
            compile(
                "def check_case(candidate):\n" + textwrap.indent(str(case["assertion"]), "    "),
                f"<{case['case_id']}>",
                "exec",
            ),
        )
        for case in payload["cases"]
    ]
    if isolation == "fork_per_case":
        if not hasattr(os, "fork"):
            raise RuntimeError("fork-isolated execution requires os.fork")
        results = [
            run_case_forked(
                compiled_preamble=compiled_preamble,
                compiled_code=compiled_code,
                entry_point=entry_point,
                compiled_check=compiled_check,
                case_id=case_id,
                timeout_sec=timeout_sec,
                random_seed=f"{random_seed_root}:{case_id}",
                memory_limit_mb=memory_limit_mb,
            )
            for case_id, compiled_check in prepared_cases
        ]
    elif isolation == "fresh_namespace":
        results = [
            run_case_in_fresh_namespace(
                compiled_preamble=compiled_preamble,
                compiled_code=compiled_code,
                entry_point=entry_point,
                compiled_check=compiled_check,
                case_id=case_id,
                timeout_sec=timeout_sec,
                random_seed=f"{random_seed_root}:{case_id}",
            )
            for case_id, compiled_check in prepared_cases
        ]
    else:
        raise ValueError(f"unknown case isolation mode: {isolation}")
    return {"case_isolation": isolation, "case_results": results}


def run_case_in_fresh_namespace(
    *,
    compiled_preamble: Any,
    compiled_code: Any,
    entry_point: str,
    compiled_check: Any,
    case_id: str,
    timeout_sec: float,
    random_seed: str,
) -> dict[str, Any]:
    started = time.monotonic()
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_recursion_limit = sys.getrecursionlimit()

    def raise_timeout(_signum: int, _frame: Any) -> None:
        raise CaseTimeout()

    signal.signal(signal.SIGALRM, raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_sec)
    try:
        result = _execute_case(
            compiled_preamble,
            compiled_code,
            entry_point,
            compiled_check,
            case_id,
            random_seed,
        )
    except CaseTimeout:
        result = {
            "case_id": case_id,
            "status": "timeout",
            "reason": "timeout",
            "return_code": None,
        }
    finally:
        # A computation can finish at the exact timer boundary. In that case
        # SIGALRM may arrive while cleanup itself is cancelling the timer.
        # Install SIG_IGN first and retry if the old handler wins that race.
        while True:
            try:
                signal.signal(signal.SIGALRM, signal.SIG_IGN)
                break
            except CaseTimeout:
                continue
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        sys.setrecursionlimit(previous_recursion_limit)
    result["duration_sec"] = time.monotonic() - started
    return result


def run_case_forked(
    *,
    compiled_preamble: Any,
    compiled_code: Any,
    entry_point: str,
    compiled_check: Any,
    case_id: str,
    timeout_sec: float,
    random_seed: str,
    memory_limit_mb: int = 0,
) -> dict[str, Any]:
    read_fd, write_fd = os.pipe()
    started = time.monotonic()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(read_fd)
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 1)
            os.dup2(devnull, 2)
            os.close(devnull)
            result = _execute_case(
                compiled_preamble,
                compiled_code,
                entry_point,
                compiled_check,
                case_id,
                random_seed,
            )
            os.write(write_fd, json.dumps(result, sort_keys=True).encode("utf-8"))
        except BaseException:
            fallback = {
                "case_id": case_id,
                "status": "failure",
                "reason": "runtime_error",
                "return_code": 1,
            }
            try:
                os.write(write_fd, json.dumps(fallback, sort_keys=True).encode("utf-8"))
            except BaseException:
                pass
        finally:
            try:
                os.close(write_fd)
            finally:
                os._exit(0)

    os.close(write_fd)
    deadline = started + timeout_sec
    timed_out = False
    memory_exceeded = False
    while True:
        finished_pid, _status = os.waitpid(pid, os.WNOHANG)
        if finished_pid == pid:
            break
        if memory_limit_mb and _rss_bytes(pid) > memory_limit_mb * 1024 * 1024:
            memory_exceeded = True
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            break
        if time.monotonic() >= deadline:
            timed_out = True
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            break
        time.sleep(0.001)
    duration = time.monotonic() - started
    if memory_exceeded:
        os.close(read_fd)
        return {
            "case_id": case_id,
            "status": "failure",
            "reason": "memory_limit",
            "return_code": -signal.SIGKILL,
            "duration_sec": duration,
        }
    if timed_out:
        os.close(read_fd)
        return {
            "case_id": case_id,
            "status": "timeout",
            "reason": "timeout",
            "return_code": None,
            "duration_sec": duration,
        }
    raw = b""
    while True:
        chunk = os.read(read_fd, 4096)
        if not chunk:
            break
        raw += chunk
    os.close(read_fd)
    if not raw:
        result = {
            "case_id": case_id,
            "status": "failure",
            "reason": "runtime_error",
            "return_code": 1,
        }
    else:
        try:
            result = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            result = {
                "case_id": case_id,
                "status": "failure",
                "reason": "runtime_error",
                "return_code": 1,
            }
    result["duration_sec"] = duration
    return result


def _rss_bytes(pid: int) -> int:
    try:
        return psutil.Process(pid).memory_info().rss
    except (psutil.Error, OSError):
        return 0


def _execute_case(
    compiled_preamble: Any,
    compiled_code: Any,
    entry_point: str,
    compiled_check: Any,
    case_id: str,
    random_seed: str,
) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "__main__", "__file__": "driver.py"}
    random.seed(random_seed)
    try:
        exec(compiled_preamble, namespace)
        exec(compiled_code, namespace)
    except CaseTimeout:
        raise
    except (SyntaxError, IndentationError):
        return _failure(case_id, "syntax_error")
    except BaseException as exc:
        return _failure(case_id, _legacy_exception_reason(exc))
    try:
        candidate = eval(entry_point, namespace)
    except CaseTimeout:
        raise
    except BaseException:
        return _failure(case_id, "missing_entrypoint")
    try:
        exec(compiled_check, namespace)
        namespace["check_case"](candidate)
    except CaseTimeout:
        raise
    except AssertionError:
        return _failure(case_id, "assertion_failed")
    except (SyntaxError, IndentationError):
        return _failure(case_id, "syntax_error")
    except BaseException as exc:
        return _failure(case_id, _legacy_exception_reason(exc))
    return {
        "case_id": case_id,
        "status": "success",
        "reason": "pass",
        "return_code": 0,
    }


def _failure(case_id: str, reason: str) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "status": "failure",
        "reason": reason,
        "return_code": 1,
    }


def _legacy_exception_reason(exc: BaseException) -> str:
    # PythonCaseRunner classifies stderr this way. Preserve that historical
    # behavior so the faster fork backend changes overhead, not outcomes.
    if isinstance(exc, AttributeError):
        return "missing_entrypoint"
    if isinstance(exc, NameError) and getattr(exc, "name", None) == "Solution":
        return "missing_entrypoint"
    return "runtime_error"


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: batch_worker.py PAYLOAD_JSON OUTPUT_JSON")
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    # Candidate stdout/stderr is not part of the benchmark result.  Discard it
    # in the controller so a print-heavy candidate cannot fill the parent's
    # capture pipes (and, consequently, its memory).  An uncaught controller
    # exception is still printed after these contexts unwind.
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            result = evaluate_payload(payload)
    Path(sys.argv[2]).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import ast
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from google import genai
from pydantic import BaseModel, Field


class CaseVerdict(BaseModel):
    index: int
    passed: bool
    actual_json: str = Field(
        description="Valid JSON string of the actual return value, or null on error"
    )
    is_hidden: bool


class GradeReport(BaseModel):
    results: list[CaseVerdict]


def is_local_environment() -> bool:
    if os.getenv("FORCE_REMOTE_TRACE", "").strip() == "1":
        return False
    if os.getenv("LOCAL_RUNNER", "").strip() == "1":
        return True
    if os.getenv("STREAMLIT_SERVER_HEADLESS", "").strip().lower() == "true":
        return False
    return True


def make_grade_cache_key(code: str, function_name: str, test_cases: list[dict]) -> str:
    payload = json.dumps(
        {
            "code": code,
            "function_name": function_name,
            "test_cases": [
                {
                    "args_json": c["args_json"],
                    "expected_json": c["expected_json"],
                    "is_hidden": c["is_hidden"],
                }
                for c in test_cases
            ],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def values_match(actual: Any, expected: Any, tol: float = 1e-3) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(values_match(a, e, tol=tol) for a, e in zip(actual, expected))
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(values_match(actual[k], expected[k], tol=tol) for k in expected)
    return actual == expected


def validate_problem_structure(problem) -> bool:
    try:
        ast.parse(problem.starter_code)
        ast.parse(problem.solution_code)
    except SyntaxError:
        return False
    if not problem.test_cases:
        return False
    for case in problem.test_cases:
        try:
            args = json.loads(case.args_json)
            json.loads(case.expected_json)
        except json.JSONDecodeError:
            return False
        if not isinstance(args, list):
            return False
    return True


def run_tests_local(
    code: str,
    function_name: str,
    test_cases: list[dict],
    timeout_sec: float = 2.0,
) -> tuple[bool, list[dict]]:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, [{"error": f"SyntaxError: {exc}"}]

    harness = """import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import user_sol

fn = getattr(user_sol, sys.argv[2], None)
if not callable(fn):
    print(json.dumps({"fatal": f"Function '{sys.argv[2]}' not found."}))
    sys.exit(0)

cases = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
out = []
for idx, case in enumerate(cases, start=1):
    try:
        args = json.loads(case["args_json"])
        if not isinstance(args, list):
            raise ValueError("args_json must be a JSON list")
        actual = fn(*args)
        json.dumps(actual)
        out.append({"index": idx, "ok": True, "actual": actual, "is_hidden": bool(case["is_hidden"])})
    except Exception as exc:
        out.append({"index": idx, "ok": False, "error": f"{type(exc).__name__}: {exc}", "is_hidden": bool(case["is_hidden"])})
print(json.dumps({"results": out}))
"""

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        (tmp_path / "user_sol.py").write_text(code, encoding="utf-8")
        cases_path = tmp_path / "cases.json"
        cases_path.write_text(json.dumps(test_cases), encoding="utf-8")
        harness_path = tmp_path / "harness.py"
        harness_path.write_text(harness, encoding="utf-8")

        clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONNOUSERSITE": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(harness_path), str(tmp_path), function_name, str(cases_path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=tmpdir,
                env=clean_env,
            )
        except subprocess.TimeoutExpired:
            return False, [{"error": f"Execution timed out ({timeout_sec}s limit)."}]

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "Runtime error").strip()
            return False, [{"error": err[:1000]}]

        try:
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception:
            return False, [{"error": f"Invalid runner output: {proc.stdout[:500]}"}]

        if "fatal" in payload:
            return False, [{"error": payload["fatal"]}]

        results = []
        all_passed = True
        for item, case in zip(payload["results"], test_cases):
            expected = json.loads(case["expected_json"])
            if not item["ok"]:
                all_passed = False
                results.append({
                    "passed": False,
                    "actual": item["error"],
                    "expected": expected,
                    "is_hidden": item["is_hidden"],
                })
                continue
            actual = item["actual"]
            passed = values_match(actual, expected)
            if not passed:
                all_passed = False
            results.append({
                "passed": passed,
                "actual": actual,
                "expected": expected,
                "is_hidden": item["is_hidden"],
            })
        return all_passed, results


def run_tests_trace(
    code: str,
    function_name: str,
    test_cases: list[dict],
    api_key: str,
) -> tuple[bool, list[dict]]:
    if not api_key:
        return False, [{"error": "Missing Gemini API key."}]
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, [{"error": f"SyntaxError: {exc}"}]

    client = genai.Client(api_key=api_key)
    cases_summary = [
        {
            "index": idx,
            "args_json": case["args_json"],
            "expected_json": case["expected_json"],
            "is_hidden": case["is_hidden"],
        }
        for idx, case in enumerate(test_cases, start=1)
    ]

    try:
        interaction = client.interactions.create(
            model="gemini-helium",
            system_instruction=(
                "You are a strict Python test evaluator. Trace the submitted "
                "Python function on each test case without executing external code. "
                "Compare actual return values to expected_json using tolerance 1e-3 "
                "for floats. Return JSON matching the schema."
            ),
            input=(
                f"Function name: {function_name}\n"
                f"Code:\n```python\n{code}\n```\n"
                f"Test cases:\n{json.dumps(cases_summary, ensure_ascii=False)}"
            ),
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": GradeReport.model_json_schema(),
            },
        )
        report = GradeReport.model_validate_json(interaction.output_text)
    except Exception as exc:
        return False, [{"error": f"Grading failed: {exc}"}]

    by_idx = {v.index: v for v in report.results}
    results = []
    all_passed = True
    for idx, case in enumerate(test_cases, start=1):
        expected = json.loads(case["expected_json"])
        verdict = by_idx.get(idx)
        if verdict is None:
            all_passed = False
            results.append({
                "passed": False,
                "actual": None,
                "expected": expected,
                "is_hidden": bool(case["is_hidden"]),
            })
            continue
        try:
            actual = json.loads(verdict.actual_json)
        except json.JSONDecodeError:
            actual = verdict.actual_json
        passed = bool(verdict.passed) and values_match(actual, expected)
        if not passed:
            all_passed = False
        results.append({
            "passed": passed,
            "actual": actual,
            "expected": expected,
            "is_hidden": bool(case["is_hidden"]),
        })
    return all_passed, results


def run_tests(
    code: str,
    function_name: str,
    test_cases: list[dict],
    api_key: str,
    allow_local: bool = False,
) -> tuple[bool, list[dict]]:
    if allow_local and is_local_environment():
        return run_tests_local(code, function_name, test_cases)
    return run_tests_trace(code, function_name, test_cases, api_key)
import json
import subprocess
import sys

WORKER_SCRIPT = """
import json
import sys

data = json.loads(sys.stdin.read())
namespace = {}
exec(data["code"], namespace)
fn = namespace[data["function_name"]]

results = []
for case in data["test_cases"]:
    args = json.loads(case["args_json"])
    expected = json.loads(case["expected_json"])
    actual = fn(*args)
    results.append({
        "passed": actual == expected,
        "expected": expected,
        "actual": actual,
        "is_hidden": case["is_hidden"],
    })

print(json.dumps(results))
"""


def run_tests(code: str, function_name: str, test_cases: list[dict]) -> tuple[bool, list[dict]]:
    payload = {
        "code": code,
        "function_name": function_name,
        "test_cases": test_cases,
    }

    try:
        proc = subprocess.run(
            [sys.executable, "-c", WORKER_SCRIPT],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=5,
        )
    except subprocess.TimeoutExpired:
        return False, [{"passed": False, "error": "Execution timed out"}]

    if proc.returncode != 0:
        return False, [{"passed": False, "error": proc.stderr.strip()}]

    results = json.loads(proc.stdout)
    return all(r["passed"] for r in results), results

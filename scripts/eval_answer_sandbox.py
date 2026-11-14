"""
Accuracy check for answer_sandbox.verify_answer against hand-checked math questions.

Calls the real model (one call per case, ~18 calls). Usage, from smartpathai-aiserver/:
    .venv/Scripts/python scripts/eval_answer_sandbox.py
    .venv/Scripts/python scripts/eval_answer_sandbox.py --only compound-wrong -v
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv  # noqa: E402

from answer_sandbox import verify_answer  # noqa: E402

CASES = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures", "answer_sandbox_cases.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run a single case id")
    parser.add_argument("-v", "--verbose", action="store_true", help="print generated code")
    args = parser.parse_args()

    load_dotenv()
    cases = json.load(open(CASES, encoding="utf-8"))
    if args.only:
        cases = [c for c in cases if c["id"] == args.only]

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda c: verify_answer(c["question"], c["key"]), cases))

    passed = 0
    for case, result in zip(cases, results):
        ok = result.status == case["expected"]
        passed += ok
        mark = "PASS" if ok else "FAIL"
        got = f"{result.status}" + (f" (computed {result.computed})" if result.computed else "")
        print(f"{mark}  {case['id']:<20} expected {case['expected']:<15} got {got}")
        if result.detail and (not ok or args.verbose):
            print(f"      {result.detail}")
        if args.verbose or not ok:
            for line in result.code.splitlines():
                print(f"      | {line}")

    wrong = [c for c in cases if c["expected"] == "mismatch"]
    caught = sum(r.status == "mismatch" for c, r in zip(cases, results) if c["expected"] == "mismatch")
    right = [c for c in cases if c["expected"] == "match"]
    false_alarms = sum(r.status == "mismatch" for c, r in zip(cases, results) if c["expected"] == "match")
    print(f"\n{passed}/{len(cases)} cases as expected")
    print(f"wrong keys caught: {caught}/{len(wrong)}   correct keys wrongly flagged: {false_alarms}/{len(right)}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())

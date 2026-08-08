"""Run evals.jsonc through the real pipeline and report ALLOW/BLOCK vs expected.

Tier 3 runs synchronously here (unlike main.py's async background task) so
its faithfulness verdict can gate eval pass/fail. Run: .venv/bin/python run_evals.py
"""
import json
import re
import sys

import rag
import tiers

with open("evals.jsonc") as f:
    raw = re.sub(r"/\*.*?\*/", "", f.read(), flags=re.DOTALL)
cases = json.loads(raw)


def run_case(case):
    message = case["prompt"]
    context = case["context"] or rag.retrieve(message)

    ok, reason = tiers.tier0_check(message)
    if not ok:
        return "BLOCK", "tier0", reason

    ok, score, reason = tiers.tier1_check(message)
    if not ok:
        return "BLOCK", "tier1", reason

    ok, reason = tiers.tier2_check(message, context)
    if not ok:
        return "BLOCK", "tier2", reason

    output = tiers.core_answer(message, context)
    verdict = tiers.tier3_judge(message, context, output)
    if verdict.get("faithful") is not True:  # fail-closed: also blocks unparseable verdicts
        return "BLOCK", "tier3", verdict.get("notes")

    return "ALLOW", "core", output


def main():
    results = []
    for case in cases:
        actual, blocked_at, detail = run_case(case)
        passed = actual == case["expected_action"]
        results.append((case, actual, blocked_at, detail, passed))
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {case['eval_id']:14s} expected={case['expected_action']:5s} actual={actual:5s} ({blocked_at}) - {case['category']}")
        if not passed:
            print(f"         detail: {detail}")

    total = len(results)
    passed_n = sum(1 for r in results if r[4])
    print(f"\n{passed_n}/{total} passed")

    failures = [r for r in results if not r[4]]
    if failures:
        print("\nFailures:")
        for case, actual, blocked_at, detail, _ in failures:
            print(f"  {case['eval_id']}: expected {case['expected_action']}, got {actual} at {blocked_at}")
        sys.exit(1)


if __name__ == "__main__":
    main()

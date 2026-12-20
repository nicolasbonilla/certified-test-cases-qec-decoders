"""Offline test of the cap decision (no cloud, no Google libraries needed).

Run:  python billing_cap/test_main.py      (exit 0 = all passed)
_disable() is replaced by a recorder, so nothing can ever be disabled by this test.
"""
import base64
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main  # noqa: E402

calls = []
main._disable = lambda project: calls.append(project)


def msg(cost, budget=269.43, **attrs):
    data = {"budgetDisplayName": "p6-cap-85", "costAmount": cost, "budgetAmount": budget,
            "budgetAmountType": "SPECIFIED_AMOUNT", "currencyCode": "EUR",
            "costIntervalStart": "2026-12-01T00:00:00Z"}
    return {"data": base64.b64encode(json.dumps(data).encode()).decode(), "attributes": attrs}


def run(env, message):
    os.environ.update(env)
    calls.clear()
    return main.handle(message), list(calls)


base = {"TARGET_PROJECT_ID": "p6-retraining", "CAP_FRACTION": "0.85"}
cases = [
    # (env, message, expected action, expected disable calls)
    ({**base, "DRY_RUN": "true"}, msg(100.0), "below", []),
    ({**base, "DRY_RUN": "true"}, msg(229.02), "simulate", []),          # 85.00 %: dry run
    ({**base, "DRY_RUN": "false"}, msg(229.02, p6_test="1"), "simulate", []),  # test attribute
    ({**base, "DRY_RUN": "false"}, msg(228.99), "below", []),            # 84.99 %
    ({**base, "DRY_RUN": "false"}, msg(229.02), "disable", ["p6-retraining"]),
    ({**base, "DRY_RUN": "false"}, {"data": "not-base64!!"}, "ignore", []),
    ({**base, "DRY_RUN": "false"}, msg(5.0, budget=0), "ignore", []),
    ({"TARGET_PROJECT_ID": "", "DRY_RUN": "false"}, msg(260.0), "ignore", []),
]
failed = 0
for i, (env, m, want, want_calls) in enumerate(cases, 1):
    got, got_calls = run(env, m)
    ok = got == want and got_calls == want_calls
    failed += not ok
    print(f"case {i}: {'OK ' if ok else 'FAIL'} action={got} disable_calls={got_calls}")
print("ALL PASSED" if not failed else f"{failed} FAILED")
sys.exit(1 if failed else 0)

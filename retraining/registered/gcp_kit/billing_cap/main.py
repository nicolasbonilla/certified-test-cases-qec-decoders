"""p6 billing cap -- Cloud Run function (Pub/Sub trigger) that DISABLES billing on ONE project.

Pattern: "Disable billing usage with notifications"
  https://docs.cloud.google.com/billing/docs/how-to/disable-billing-with-notifications
Message format: https://docs.cloud.google.com/billing/docs/how-to/budgets-programmatic-notifications

Differences from Google's sample (all on the safe side):
  * the target project comes from TARGET_PROJECT_ID, never from GOOGLE_CLOUD_PROJECT;
  * DRY_RUN defaults to "true": the function only LOGS what it would do until it is redeployed
    with DRY_RUN=false after the safe test;
  * a message carrying the attribute p6_test=1 is ALWAYS simulated, even with DRY_RUN=false,
    so the live function can be tested without disabling the real project;
  * the decision uses costAmount / budgetAmount (currency-free) against CAP_FRACTION, so a
    budget of EUR 269.43 and CAP_FRACTION=0.97 (study_settings.env) disables at EUR 261.35 of gross cost;
  * malformed messages are logged and ignored (no exception, so no endless retries).
Budget notifications lag real usage by hours: this is the LAST line of defence, not the first.
"""
from __future__ import annotations

import base64
import json
import logging
import os

try:  # present in the deployed runtime; absent in the offline test
    import functions_framework
    _decorator = functions_framework.cloud_event
except ImportError:  # pragma: no cover
    def _decorator(fn):
        return fn

log = logging.getLogger("p6-billing-cap")
logging.basicConfig(level=logging.INFO)


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in ("1", "true", "yes")


def decide(payload: dict, attributes: dict, cap_fraction: float, dry_run: bool) -> tuple[str, str]:
    """Pure decision. Returns (action, reason); action in {ignore, below, simulate, disable}."""
    try:
        cost = float(payload["costAmount"])
        budget = float(payload["budgetAmount"])
    except (KeyError, TypeError, ValueError):
        return "ignore", "message without numeric costAmount/budgetAmount"
    if budget <= 0:
        return "ignore", f"budgetAmount {budget} <= 0"
    ratio = cost / budget
    reason = (f"cost {cost:.2f} / budget {budget:.2f} {payload.get('currencyCode', '?')} = "
              f"{ratio:.4f} (cap {cap_fraction:.2f})")
    if ratio < cap_fraction:
        return "below", reason
    if dry_run or str(attributes.get("p6_test", "")).strip() == "1":
        return "simulate", reason
    return "disable", reason


def _billing_enabled(client, name: str) -> bool:
    return client.get_project_billing_info(name=name).billing_enabled


def _disable(project_id: str) -> None:
    from google.cloud import billing_v1  # imported lazily (offline tests do not need it)

    client = billing_v1.CloudBillingClient()
    name = f"projects/{project_id}"
    if not _billing_enabled(client, name):
        log.info("Billing already disabled on %s; nothing to do.", project_id)
        return
    client.update_project_billing_info(
        name=name, project_billing_info=billing_v1.ProjectBillingInfo(billing_account_name=""))
    log.warning("BILLING DISABLED on %s.", project_id)


def handle(message: dict) -> str:
    """Process one Pub/Sub message dict ({'data': b64, 'attributes': {...}}). Returns the action."""
    project_id = os.environ.get("TARGET_PROJECT_ID", "").strip()
    cap_fraction = float(os.environ.get("CAP_FRACTION", "0.85"))
    dry_run = _env_bool("DRY_RUN", True)
    if not project_id:
        log.error("TARGET_PROJECT_ID not set; refusing to act.")
        return "ignore"
    attributes = message.get("attributes") or {}
    try:
        payload = json.loads(base64.b64decode(message.get("data", "")).decode("utf-8"))
    except (ValueError, TypeError) as exc:
        log.error("Undecodable message ignored: %s", exc)
        return "ignore"
    action, reason = decide(payload, attributes, cap_fraction, dry_run)
    if action == "disable":
        log.warning("CAP REACHED for %s: %s -> disabling billing.", project_id, reason)
        _disable(project_id)  # an exception here makes Pub/Sub retry (deploy with --retry)
    elif action == "simulate":
        log.warning("SIMULATED (dry_run=%s, p6_test=%s): would disable billing on %s: %s",
                    dry_run, attributes.get("p6_test", ""), project_id, reason)
    else:
        log.info("%s: %s", action, reason)
    return action


@_decorator
def stop_billing(cloud_event) -> None:
    """Entry point (gcloud functions deploy --entry-point=stop_billing)."""
    handle(cloud_event.data.get("message", {}))

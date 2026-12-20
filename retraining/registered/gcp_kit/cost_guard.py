#!/usr/bin/env python3
"""cost_guard.py -- our own stop (OWN_STOP_FRACTION) for the P6 Google Cloud budget.

Before every launch it computes a HARD upper bound for the attempt (price x safety factor x
--max-run-duration, which Compute Engine enforces by deleting the VM), adds it to the spend so far
(our ledger and, if configured, the BigQuery billing export), and REFUSES (exit code 3) if the sum
would exceed OWN_STOP_FRACTION x BUDGET_EUR. Every launch, end and billed reconciliation is
appended to ledger.csv (append-only; never edit old rows, add a correcting row instead).

It never calls gcloud. The only cloud call is an optional, read-only `bq query` on the billing
export table (subcommands `check`, `status`, `reconcile` when BQ_BILLING_TABLE is set).

Subcommands
  estimate   planning estimate + hard bound for a machine/region/hours (no ledger write)
  check      the refusal test used by run_job.sh (exit 0 = allowed, 3 = refused, 2 = config error)
  launch     append a 'launch' row (called by run_job.sh right after the VM is created)
  end        append an 'end' row with measured hours and outcome
  reconcile  append 'billed' rows from the BigQuery billing export (per job label and attempt)
  manual     append a manual spend row (e.g. a cost seen in the console that the ledger misses)
  status     print spend so far, the own stop, the cap and what is left

Console messages are in Spanish (they are read by the author); code and comments in English.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent
EXIT_OK, EXIT_CONFIG, EXIT_REFUSED = 0, 2, 3

LEDGER_FIELDS = [
    "time_utc", "event", "job_id", "attempt", "vm_name", "zone", "region", "machine_type",
    "provisioning", "accelerator", "image", "est_hours", "max_run_hours", "est_cost_eur",
    "max_cost_eur", "measured_hours", "measured_cost_eur", "billed_cost_eur", "outcome",
    "prices_retrieved", "note",
]


# ----------------------------------------------------------------------------- config
def load_env(path: Path) -> dict:
    """Parse KEY="value"  # comment lines of config.env (no shell evaluation)."""
    env = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, rest = line.split("=", 1)
        rest = rest.strip()
        if rest[:1] in ("'", '"'):
            q = rest[0]
            end = rest.find(q, 1)
            value = rest[1:end] if end > 0 else rest[1:]
        else:
            value = rest.split("#", 1)[0].strip()
        env[key.strip()] = value
    return env


def die(msg: str, code: int = EXIT_CONFIG) -> None:
    print(f"[cost_guard] ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


class Cfg:
    def __init__(self, env_path: Path):
        e = load_env(env_path)
        settings = KIT / "study_settings.env"          # the study settings live here, not in config.env
        if settings.exists():
            for k, v in load_env(settings).items():
                e.setdefault(k, v)
        self.env = e
        try:
            self.project = e["PROJECT_ID"]
            self.budget = float(e["BUDGET_EUR"])
            self.budget_start = dt.date.fromisoformat(e["BUDGET_START"])
            self.budget_end = dt.date.fromisoformat(e["BUDGET_END"])
            self.last_margin = int(e.get("LAST_LAUNCH_MARGIN_DAYS", "2"))
            self.stop_fraction = float(e["OWN_STOP_FRACTION"])
            self.cap_fraction = float(e["CAP_FRACTION"])
            self.reserve = float(e.get("FIXED_RESERVE_EUR", "5"))
            self.runtime_margin = float(e.get("RUNTIME_MARGIN", "1.2"))
            self.disk_gb = float(e.get("BOOT_DISK_GB", "50"))
            self.disk_type = e.get("BOOT_DISK_TYPE", "pd-balanced")
            self.ledger = KIT / e.get("LEDGER_CSV", "ledger.csv")
            self.prices_path = KIT / e.get("PRICES_JSON", "prices.json")
            self.bq_table = e.get("BQ_BILLING_TABLE", "").strip()
            self.bq_scope = e.get("BQ_SCOPE", "account").strip()
            self.gcloud_config = e.get("GCLOUD_CONFIG", "")
        except (KeyError, ValueError) as exc:
            die(f"config.env incompleta o mal escrita: {exc}")
        if not (0 < self.stop_fraction < self.cap_fraction < 1):
            die("Debe cumplirse 0 < OWN_STOP_FRACTION < CAP_FRACTION < 1.")
        if self.bq_table and not re.fullmatch(r"[A-Za-z0-9_.:-]+", self.bq_table):
            die("BQ_BILLING_TABLE tiene caracteres no permitidos.")
        self.prices = json.loads(self.prices_path.read_text(encoding="utf-8"))

    @property
    def stop_eur(self) -> float:
        return round(self.stop_fraction * self.budget, 2)

    @property
    def cap_eur(self) -> float:
        return round(self.cap_fraction * self.budget, 2)


# ----------------------------------------------------------------------------- prices
def prices_problems(cfg: Cfg, today: dt.date) -> list[str]:
    p = cfg.prices
    probs = []
    try:
        retrieved = dt.date.fromisoformat(p["retrieved"])
    except (KeyError, ValueError):
        return ["prices.json no tiene una fecha 'retrieved' valida"]
    age = (today - retrieved).days
    if age > int(p.get("max_age_days", 14)):
        probs.append(f"los precios tienen {age} dias (maximo {p.get('max_age_days', 14)}): "
                     "actualiza prices.json desde Facturacion > Precios")
    return probs


def fx(cfg: Cfg) -> float:
    p = cfg.prices
    return 1.0 if p.get("currency_of_prices", "USD") == "EUR" else float(p.get("usd_to_eur", 1.0))


def hourly_price(cfg: Cfg, region: str, machine: str, provisioning: str,
                 accelerator: str | None, safety: bool) -> float:
    """EUR per hour for the VM (machine + extra accelerators + boot disk)."""
    p = cfg.prices
    try:
        m = p["machine_hourly"][region][machine]
    except KeyError:
        die(f"No hay precio para {machine} en {region} en prices.json: anadelo con su fuente.")
    base = m.get(provisioning)
    if base is None:
        die(f"Precio '{provisioning}' de {machine} en {region} vacio en prices.json.")
    total = float(base)
    if accelerator:
        acc_type, _, count = accelerator.partition(":")
        try:
            acc = p["accelerator_hourly"][region][acc_type][provisioning]
        except KeyError:
            acc = None
        if acc is None:
            die(f"Precio de la tarjeta {acc_type} ({provisioning}) en {region} vacio en prices.json: "
                "rellenalo desde Facturacion > Precios antes de usarla.")
        total += float(acc) * int(count or 1)
    if safety and provisioning == "spot":
        total *= float(p.get("spot_safety_factor", 1.25))
    disk_month = float(p["disk_gb_month"][cfg.disk_type])
    total += cfg.disk_gb * disk_month / 730.0
    return total * fx(cfg)


def max_run_hours(cfg: Cfg, est_hours: float) -> float:
    minutes = max(10, math.ceil(est_hours * cfg.runtime_margin * 60))
    return minutes / 60.0


def max_run_flag(hours: float) -> str:
    minutes = int(round(hours * 60))
    return f"{minutes // 60}h{minutes % 60}m"


def estimate(cfg: Cfg, region: str, machine: str, provisioning: str, accelerator: str | None,
             est_hours: float) -> dict:
    plain = hourly_price(cfg, region, machine, provisioning, accelerator, safety=False)
    bound = hourly_price(cfg, region, machine, provisioning, accelerator, safety=True)
    fixed = float(cfg.prices.get("fixed_per_attempt_usd", 0.05)) * fx(cfg)
    mrh = max_run_hours(cfg, est_hours)
    overhead = float(cfg.prices.get("preemption_overhead", 0.15))
    return {
        "hourly_eur": round(plain, 4),
        "hourly_bound_eur": round(bound, 4),
        "est_cost_eur": round(plain * est_hours * (1 + overhead) + fixed, 2),
        "max_run_hours": round(mrh, 4),
        "max_run_duration": max_run_flag(mrh),
        "max_cost_eur": round(bound * mrh + fixed, 2),
    }


# ----------------------------------------------------------------------------- ledger
def read_ledger(cfg: Cfg) -> list[dict]:
    if not cfg.ledger.exists():
        return []
    with cfg.ledger.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_row(cfg: Cfg, row: dict) -> None:
    new = not cfg.ledger.exists() or cfg.ledger.stat().st_size == 0
    full = {k: "" for k in LEDGER_FIELDS}
    full.update({k: ("" if v is None else v) for k, v in row.items()})
    full["time_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    full["prices_retrieved"] = cfg.prices.get("retrieved", "")
    with cfg.ledger.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        if new:
            w.writeheader()
        w.writerow(full)


def fnum(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def ledger_spend(cfg: Cfg) -> dict:
    """Conservative spend from the ledger.

    Per (job, attempt): ended -> max(measured, billed); billed marked final -> billed;
    not ended -> max_cost (hard bound, because the VM may still be running).
    """
    rows = read_ledger(cfg)
    attempts: dict[tuple, dict] = {}
    manual = 0.0
    for r in rows:
        ev = r.get("event")
        if ev == "manual":
            manual += fnum(r.get("measured_cost_eur"))
            continue
        key = (r.get("job_id"), r.get("attempt"))
        a = attempts.setdefault(key, {"max": 0.0, "measured": None, "billed": 0.0, "final": False,
                                      "ended": False})
        if ev == "launch":
            a["max"] = max(a["max"], fnum(r.get("max_cost_eur")))
        elif ev == "end":
            a["ended"] = True
            a["measured"] = max(a["measured"] or 0.0, fnum(r.get("measured_cost_eur")))
        elif ev == "billed":
            a["billed"] = fnum(r.get("billed_cost_eur"))  # latest reconciliation wins
            a["final"] = "final" in (r.get("note") or "")
    ended_cost = running_bound = 0.0
    running = []
    for key, a in attempts.items():
        if a["ended"]:
            ended_cost += a["billed"] if a["final"] else max(a["measured"] or 0.0, a["billed"])
        else:
            running_bound += max(a["max"], a["billed"])
            running.append(key)
    return {"ended": ended_cost, "running_bound": running_bound, "running": running,
            "manual": manual, "total": ended_cost + running_bound + manual}


# ----------------------------------------------------------------------------- BigQuery (read-only)
def bq_query(cfg: Cfg, sql: str) -> list[dict] | None:
    bq = shutil.which("bq")
    if not bq:
        print("[cost_guard] AVISO: no encuentro 'bq'; uso solo el registro propio.", file=sys.stderr)
        return None
    envv = dict(os.environ, CLOUDSDK_ACTIVE_CONFIG_NAME=cfg.gcloud_config)
    cmd = [bq, f"--project_id={cfg.project}", "query", "--nouse_legacy_sql", "--format=json",
           "--quiet", sql]
    try:
        out = subprocess.run(cmd, env=envv, capture_output=True, text=True, timeout=180, check=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        print(f"[cost_guard] AVISO: la consulta a BigQuery fallo ({exc}); uso solo el registro propio.",
              file=sys.stderr)
        return None
    try:
        return json.loads(out.stdout or "[]")
    except json.JSONDecodeError:
        return None


def bq_total(cfg: Cfg) -> dict | None:
    """Gross cost (before any discount) since BUDGET_START, whole billing account or project only."""
    if not cfg.bq_table:
        return None
    where = f"usage_start_time >= TIMESTAMP('{cfg.budget_start.isoformat()}')"
    if cfg.bq_scope == "project":
        where += f" AND project.id = '{cfg.project}'"
    sql = (f"SELECT currency, SUM(cost) AS gross, "
           f"SUM(IFNULL((SELECT SUM(c.amount) FROM UNNEST(credits) AS c), 0)) AS credits, "
           f"CAST(MAX(export_time) AS STRING) AS last_export "
           f"FROM `{cfg.bq_table}` WHERE {where} GROUP BY currency")
    rows = bq_query(cfg, sql)
    if rows is None:
        return None
    gross = 0.0
    last = ""
    for r in rows:
        cur = r.get("currency")
        val = fnum(r.get("gross"))
        if cur != "EUR":
            print(f"[cost_guard] AVISO: moneda de la exportacion = {cur}; convierto con usd_to_eur.",
                  file=sys.stderr)
            val *= float(cfg.prices.get("usd_to_eur", 1.0)) if cur == "USD" else 1.0
        gross += val
        last = max(last, r.get("last_export") or "")
    return {"gross_eur": gross, "last_export": last}


def spend_so_far(cfg: Cfg) -> dict:
    led = ledger_spend(cfg)
    bq = bq_total(cfg)
    if bq is None:
        base = led["total"]
        source = "registro propio"
    else:
        # The export lags by hours: add the bound of attempts still running on top of it.
        base = max(led["total"], bq["gross_eur"] + led["running_bound"] + led["manual"])
        source = f"max(registro, exportacion BigQuery hasta {bq['last_export']})"
    return {"ledger": led, "bq": bq, "spend": base, "spend_with_reserve": base + cfg.reserve,
            "source": source}


# ----------------------------------------------------------------------------- commands
def cmd_estimate(cfg: Cfg, a) -> int:
    est = estimate(cfg, a.region, a.machine_type, a.provisioning, a.accelerator, a.hours)
    print(json.dumps(est, indent=2))
    print(f"Estimacion de planificacion: {est['est_cost_eur']:.2f} EUR "
          f"(incluye {int(100 * float(cfg.prices.get('preemption_overhead', 0.15)))} % por interrupciones). "
          f"Tope duro de este intento: {est['max_cost_eur']:.2f} EUR en {est['max_run_duration']}.")
    return EXIT_OK


def cmd_check(cfg: Cfg, a) -> int:
    today = dt.date.today()
    reasons = prices_problems(cfg, today)
    last_day = cfg.budget_end - dt.timedelta(days=cfg.last_margin)
    est = estimate(cfg, a.region, a.machine_type, a.provisioning, a.accelerator, a.hours)
    end_by = dt.datetime.now() + dt.timedelta(hours=est["max_run_hours"])
    if today > last_day or end_by.date() > last_day:
        reasons.append(f"el periodo del presupuesto acaba el {cfg.budget_end}; no se lanza nada que pueda acabar despues "
                       f"del {last_day}")
    if a.provisioning != "spot" and not a.allow_standard:
        reasons.append("solo se permiten maquinas interrumpibles (spot)")
    s = spend_so_far(cfg)
    after = s["spend_with_reserve"] + est["max_cost_eur"]
    if after > cfg.stop_eur:
        reasons.append(f"gasto ({s['spend']:.2f}) + reserva ({cfg.reserve:.2f}) + tope de este intento "
                       f"({est['max_cost_eur']:.2f}) = {after:.2f} EUR > corte propio {cfg.stop_eur:.2f} EUR")
    print(f"[cost_guard] Trabajo {a.job_id}, intento {a.attempt}: {a.machine_type} {a.provisioning} en {a.region}")
    print(f"[cost_guard] Estimacion: {est['est_cost_eur']:.2f} EUR; tope duro del intento: "
          f"{est['max_cost_eur']:.2f} EUR (limite de tiempo {est['max_run_duration']})")
    print(f"[cost_guard] Gasto hasta hoy ({s['source']}): {s['spend']:.2f} EUR; "
          f"corte propio {cfg.stop_fraction:.0%}: {cfg.stop_eur:.2f} EUR; freno automatico {cfg.cap_fraction:.0%}: {cfg.cap_eur:.2f} EUR")
    # Machine-readable lines for run_job.sh
    print(f"GUARD_MAX_RUN_DURATION={est['max_run_duration']}")
    print(f"GUARD_MAX_RUN_HOURS={est['max_run_hours']}")
    print(f"GUARD_EST_COST_EUR={est['est_cost_eur']}")
    print(f"GUARD_MAX_COST_EUR={est['max_cost_eur']}")
    if reasons:
        print("[cost_guard] NO SE LANZA:")
        for r in reasons:
            print(f"  - {r}")
        return EXIT_REFUSED
    print(f"[cost_guard] Permitido. Despues de este intento, como mucho {after:.2f} EUR "
          f"({100 * after / cfg.budget:.1f} % del presupuesto).")
    return EXIT_OK


def cmd_launch(cfg: Cfg, a) -> int:
    est = estimate(cfg, a.region, a.machine_type, a.provisioning, a.accelerator, a.hours)
    append_row(cfg, {"event": "launch", "job_id": a.job_id, "attempt": a.attempt, "vm_name": a.vm_name,
                     "zone": a.zone, "region": a.region, "machine_type": a.machine_type,
                     "provisioning": a.provisioning, "accelerator": a.accelerator or "",
                     "image": a.image, "est_hours": a.hours, "max_run_hours": est["max_run_hours"],
                     "est_cost_eur": est["est_cost_eur"], "max_cost_eur": est["max_cost_eur"],
                     "note": a.note or ""})
    print(f"[cost_guard] Registrado el lanzamiento de {a.vm_name}.")
    return EXIT_OK


def find_launch(cfg: Cfg, job: str, attempt: str) -> dict | None:
    for r in reversed(read_ledger(cfg)):
        if r["event"] == "launch" and r["job_id"] == job and r["attempt"] == str(attempt):
            return r
    return None


def cmd_end(cfg: Cfg, a) -> int:
    l = find_launch(cfg, a.job_id, a.attempt)
    if l is None:
        die(f"No hay lanzamiento registrado para {a.job_id} intento {a.attempt}.")
    # Measured cost uses the plain (no safety factor) price; BigQuery reconciliation corrects it later.
    hourly = hourly_price(cfg, l["region"], l["machine_type"], l["provisioning"],
                          l["accelerator"] or None, safety=False)
    hours = min(a.hours, fnum(l["max_run_hours"]) + 0.1)  # a VM cannot outlive max-run-duration
    cost = hours * hourly + float(cfg.prices.get("fixed_per_attempt_usd", 0.05)) * fx(cfg)
    append_row(cfg, {"event": "end", "job_id": a.job_id, "attempt": a.attempt, "vm_name": l["vm_name"],
                     "zone": l["zone"], "region": l["region"], "machine_type": l["machine_type"],
                     "provisioning": l["provisioning"], "accelerator": l["accelerator"],
                     "measured_hours": round(hours, 4), "measured_cost_eur": round(cost, 2),
                     "outcome": a.outcome, "note": a.note or ""})
    print(f"[cost_guard] {a.job_id} intento {a.attempt}: {hours:.2f} h, unos {cost:.2f} EUR ({a.outcome}).")
    return EXIT_OK


def cmd_reconcile(cfg: Cfg, a) -> int:
    if not cfg.bq_table:
        die("BQ_BILLING_TABLE vacio en config.env: no hay exportacion de facturacion que leer.")
    sql = ("SELECT (SELECT value FROM UNNEST(labels) WHERE key = 'p6-job') AS job, "
           "(SELECT value FROM UNNEST(labels) WHERE key = 'p6-attempt') AS attempt, "
           "currency, SUM(cost) AS gross, CAST(MAX(usage_end_time) AS STRING) AS last_usage "
           f"FROM `{cfg.bq_table}` "
           f"WHERE usage_start_time >= TIMESTAMP('{cfg.budget_start.isoformat()}') "
           f"AND project.id = '{cfg.project}' "
           "GROUP BY job, attempt, currency HAVING job IS NOT NULL")
    rows = bq_query(cfg, sql)
    if rows is None:
        return EXIT_CONFIG
    now = dt.datetime.now(dt.timezone.utc)
    ended = {(r["job_id"], r["attempt"]): r["time_utc"] for r in read_ledger(cfg) if r["event"] == "end"}
    for r in rows:
        key = (r["job"], r.get("attempt") or "")
        gross = fnum(r.get("gross"))
        if r.get("currency") == "USD":
            gross *= float(cfg.prices.get("usd_to_eur", 1.0))
        final = ""
        if key in ended:
            t_end = dt.datetime.strptime(ended[key], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
            if now - t_end > dt.timedelta(hours=48):
                final = "final (>48 h after end)"
        append_row(cfg, {"event": "billed", "job_id": key[0], "attempt": key[1],
                         "billed_cost_eur": round(gross, 4), "note": final})
        print(f"[cost_guard] {key[0]} intento {key[1]}: facturado {gross:.2f} EUR {final}")
    return EXIT_OK


def cmd_manual(cfg: Cfg, a) -> int:
    append_row(cfg, {"event": "manual", "measured_cost_eur": a.eur, "note": a.note})
    print(f"[cost_guard] Anotado gasto manual de {a.eur:.2f} EUR: {a.note}")
    return EXIT_OK


def cmd_status(cfg: Cfg, a) -> int:
    s = spend_so_far(cfg)
    led = s["ledger"]
    left_stop = cfg.stop_eur - s["spend_with_reserve"]
    print(f"Presupuesto: {cfg.budget:.2f} EUR, hasta el {cfg.budget_end}.")
    print(f"Gasto contado ({s['source']}): {s['spend']:.2f} EUR "
          f"= terminados {led['ended']:.2f} + en marcha (tope) {led['running_bound']:.2f} "
          f"+ manual {led['manual']:.2f}")
    if s["bq"] is not None:
        print(f"Exportacion BigQuery (coste bruto): {s['bq']['gross_eur']:.2f} EUR "
              f"(ultimo dato {s['bq']['last_export']}; llega con horas de retraso)")
    print(f"Reserva fija: {cfg.reserve:.2f} EUR")
    print(f"Corte propio {cfg.stop_fraction:.0%}: {cfg.stop_eur:.2f} EUR -> queda {left_stop:.2f} EUR para tarjetas")
    print(f"Freno automatico {cfg.cap_fraction:.0%}: {cfg.cap_eur:.2f} EUR (desactiva la facturacion del proyecto)")
    if led["running"]:
        print("Intentos sin cierre en el registro (cuentan con su tope): "
              + ", ".join(f"{j}#{t}" for j, t in led["running"]))
    for p in prices_problems(cfg, dt.date.today()):
        print(f"AVISO: {p}")
    return EXIT_OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(KIT / "config.env"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    def machine_args(p):
        p.add_argument("--region", required=True)
        p.add_argument("--machine-type", required=True)
        p.add_argument("--provisioning", choices=["spot", "standard"], default="spot")
        p.add_argument("--accelerator", default=None, help="extra GPUs for N1, e.g. nvidia-tesla-t4:2")
        p.add_argument("--hours", type=float, required=True, help="estimated run time of this attempt")

    p = sub.add_parser("estimate"); machine_args(p)
    p = sub.add_parser("check"); machine_args(p)
    p.add_argument("--job-id", required=True); p.add_argument("--attempt", default="1")
    p.add_argument("--allow-standard", action="store_true")
    p = sub.add_parser("launch"); machine_args(p)
    for k in ("--job-id", "--attempt", "--vm-name", "--zone", "--image"):
        p.add_argument(k, required=True)
    p.add_argument("--note", default="")
    p = sub.add_parser("end")
    p.add_argument("--job-id", required=True); p.add_argument("--attempt", required=True)
    p.add_argument("--hours", type=float, required=True)
    p.add_argument("--outcome", required=True,
                   choices=["done", "failed", "preempted", "timeout", "deleted", "unknown"])
    p.add_argument("--note", default="")
    sub.add_parser("reconcile")
    p = sub.add_parser("manual")
    p.add_argument("--eur", type=float, required=True); p.add_argument("--note", required=True)
    sub.add_parser("status")

    a = ap.parse_args(argv)
    cfg = Cfg(Path(a.config))
    return {"estimate": cmd_estimate, "check": cmd_check, "launch": cmd_launch, "end": cmd_end,
            "reconcile": cmd_reconcile, "manual": cmd_manual, "status": cmd_status}[a.cmd](cfg, a)


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""
more_zones.py -- lets the registered gcp_kit/run_job.sh try more Google Cloud zones when the registered zones
(europe-west4-a/b/c) have no free NVIDIA L4.  Deviation logged in osf_registration/DEVIATIONS_LOG.md (2026-12-09).

Mechanism (no registered file is changed): gcp_kit/common.sh sources the file named by the environment variable
P6_SETTINGS instead of gcp_kit/study_settings.env.  orchestrator/tools/study_settings_more_zones.env is a copy of the
registered file whose ONLY difference is the value of the ZONES line: the registered zones first, in the registered
order, then the zones listed in orchestrator/tools/more_zones.json (other European and, since 2026-12-17, North American regions with the same
machine type, g2-standard-8 with one NVIDIA L4).  Image, code package, settings, service account and network are the
registered ones; a subnet with the registered name (and Private Google Access) exists in every extra region.  A
process started with P6_SETTINGS in its environment (the registered queue, and through it run_job.sh) uses the longer
zone list.  launch_check.py keeps checking the registered files, which stay as registered; the copy that is sourced
instead of study_settings.env is checked here (one differing line, exact ZONES value) and, like more_zones.json, is
pinned by SHA-256 below.

Money: cost_guard.py prices every attempt at the registered region (run_job.sh passes --region REGION), the extra
regions cost more per hour, and a VM there moves about 5 GB between regions.  So for every attempt whose zone lies
outside the region written in its ledger row, two 'manual' rows are booked in gcp_kit/ledger.csv (cost_guard.py
manual), which the kit adds to its spend figure:
  bound   as soon as the launch row exists: the price difference for max_run_hours (Spot: times the Spot safety
          factor) plus the data-transfer figure -- the worst case of that attempt;
  settle  as soon as the end row exists: the same for the measured hours, minus the bound (zero or negative).
The kit's figure is therefore never below what such an attempt can cost while it runs, and equals the measured
difference afterwards.  The longer zone list is used only while nothing is waiting to be booked and the headroom
under the 95 % stop is at least min_headroom_eur (more_zones.json).

Off switch: the file orchestrator/MORE_ZONES_OFF.txt (any content) -> registered zones only.

    python -B orchestrator/tools/more_zones.py status       what would be used now, and why
    python -B orchestrator/tools/more_zones.py surcharge    book whatever is waiting to be booked
    python -B orchestrator/tools/more_zones.py make         (re)write the settings copies; prints the SHA-256 to pin
"""
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KIT = os.path.join(ROOT, "gcp_kit")
TOOLS = os.path.join(ROOT, "orchestrator", "tools")
REGISTERED = os.path.join(KIT, "study_settings.env")
OVERRIDE = os.path.join(TOOLS, "study_settings_more_zones.env")
SMOKE_COPY = os.path.join(TOOLS, "study_settings_smoke_extra_zones.env")    # extra zones ONLY: for the smoke run
CONF = os.path.join(TOOLS, "more_zones.json")
OFF = os.path.join(ROOT, "orchestrator", "MORE_ZONES_OFF.txt")
LEDGER = os.path.join(KIT, "ledger.csv")
PRICES = os.path.join(KIT, "prices.json")
BOUND, SETTLE = "more-zones bound", "more-zones settle"
NOTE_RE = re.compile(r"^(more-zones (?:bound|settle)) job=(\S+) attempt=(\S+) ")

# Pinned: the list of allowed zones and prices, and the settings copy the launcher sources (see `make`).
CONF_SHA256 = "bb498c4733552262805b6a2ca008f47db4b004309da48dfa4d377e5f0a8d3988"
OVERRIDE_SHA256 = "bd4ba04adef9ff7630c71465a602a6152083978fa041bed629c2fa15ca543efa"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def conf(path=CONF):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def extra_zones(c):
    return [z for e in c["extra"] for z in e["zones"]]


def all_zones(c):
    return list(c["registered_zones"]) + extra_zones(c)


def _lines(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read().split("\n")


def _zones_value(line):
    """The value of a ZONES="..." line (None if the line is not one)."""
    if not line.startswith('ZONES="'):
        return None
    end = line.find('"', 7)
    return line[7:end] if end > 0 else None


def _write_copy(registered, dest, zones, c):
    """The registered file with only the value inside ZONES="..." replaced."""
    out, n = [], 0
    for line in _lines(registered):
        v = _zones_value(line)
        if v is not None:
            if v != " ".join(c["registered_zones"]):
                raise SystemExit("the registered ZONES line is not the one more_zones.json expects: %r" % v)
            line = 'ZONES="%s"%s' % (" ".join(zones), line[7 + len(v) + 1:])
            n += 1
        out.append(line)
    if n != 1:
        raise SystemExit("expected exactly one ZONES line in %s, found %d" % (registered, n))
    with open(dest, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(out))
    return dest


def make_override(registered=REGISTERED, override=OVERRIDE, c=None):
    c = c or conf()
    return _write_copy(registered, override, all_zones(c), c)


def make_smoke_copy(registered=REGISTERED, dest=SMOKE_COPY, c=None):
    c = c or conf()
    return _write_copy(registered, dest, extra_zones(c), c)


def copy_problems(registered, copy, want_zones, c):
    """Empty only if `copy` differs from the registered file in the ZONES value alone and that value is exactly
    `want_zones` joined by single spaces (the string bash will split)."""
    if not os.path.exists(copy):
        return ["%s is missing (run: more_zones.py make)" % os.path.basename(copy)]
    a, b = _lines(registered), _lines(copy)
    if len(a) != len(b):
        return ["the settings copy has %d lines, the registered file %d" % (len(b), len(a))]
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    if len(diff) != 1:
        return ["the settings copy differs from the registered file in %d lines (must be exactly 1: ZONES)" % len(diff)]
    x, y = diff[0]
    vx, vy = _zones_value(x), _zones_value(y)
    if vx is None or vy is None:
        return ["the differing line is not the ZONES line"]
    if x[7 + len(vx):] != y[7 + len(vy):]:
        return ["the ZONES line differs outside its value"]
    if vx != " ".join(c["registered_zones"]):
        return ["the registered ZONES value is not the one in more_zones.json"]
    if vy != " ".join(want_zones):
        return ["the ZONES value of the copy is not exactly the expected zone list"]
    if not re.fullmatch(r"[a-z0-9-]+( [a-z0-9-]+)*", vy):
        return ["the ZONES value of the copy holds characters other than zone names and single spaces"]
    return []


def conf_problems(c, today=None):
    today = today or dt.date.today()
    regions = [c["registered_region"]] + [e["region"] for e in c["extra"]]
    if len(set(regions)) != len(regions):
        return ["a region is listed twice in more_zones.json"]
    for e in c["extra"]:
        if not e["zones"] or any(not z.startswith(e["region"] + "-") for z in e["zones"]):
            return ["an extra zone is listed under the wrong region in more_zones.json"]
        if not (float(e["standard"]) > 0 and float(e["spot"]) > 0):
            return ["a price is missing in more_zones.json for %s" % e["region"]]
    if any(not z.startswith(c["registered_region"] + "-") for z in c["registered_zones"]):
        return ["a registered zone lies outside the registered region in more_zones.json"]
    try:
        age = (today - dt.date.fromisoformat(c["prices_read"])).days
    except Exception:  # noqa: BLE001
        return ["prices_read is missing or not a date in more_zones.json"]
    if age < 0 or age > int(c["max_age_days"]):
        return ["the extra-region prices are %d days old (limit %d): read them again" % (age, int(c["max_age_days"]))]
    if not (float(c["transfer_eur_per_attempt"]) >= 0 and float(c["min_headroom_eur"]) > 0):
        return ["transfer_eur_per_attempt or min_headroom_eur is not usable in more_zones.json"]
    return []


def override_problems(registered=REGISTERED, override=OVERRIDE, c=None, pinned=None, today=None):
    """Empty only if more_zones.json and the settings copy are the pinned ones (default paths), the prices are fresh,
    and the copy differs from the registered file in the ZONES value alone: the registered zones (same order)
    followed by exactly the extra zones of more_zones.json."""
    pinned = (c is None and override == OVERRIDE) if pinned is None else pinned
    try:
        if pinned:
            if sha256_file(CONF) != CONF_SHA256:
                return ["more_zones.json is not the pinned file"]
            if not os.path.exists(override) or sha256_file(override) != OVERRIDE_SHA256:
                return ["the settings copy is missing or not the pinned file"]
        c = c or conf()
        return conf_problems(c, today) or copy_problems(registered, override, all_zones(c), c)
    except Exception as e:  # noqa: BLE001
        return ["could not check the settings copy: %r" % (e,)]


def headroom_eur():
    """Headroom under the 95 % stop by the kit's own figure (cost_guard.spend_so_far), reserve included."""
    sys.path.insert(0, KIT)
    try:
        import cost_guard as cg  # noqa: E402
    finally:
        sys.path.pop(0)
    from pathlib import Path
    cfg = cg.Cfg(Path(KIT) / "config.env")
    return cfg.stop_eur - cg.spend_so_far(cfg)["spend_with_reserve"]


def _registered_price(c, prov):
    with open(PRICES, encoding="utf-8") as f:
        p = json.load(f)
    return float(p["machine_hourly"][c["registered_region"]][c["machine"]][prov])


def _cent_up(x):
    return math.ceil(x * 100 - 1e-9) / 100.0 if x > 0 else 0.0


def price_part(c, region, prov, hours, machine, cost, reg_price=None):
    """Price difference of `hours` in `region` against the registered region, never negative, rounded up to a cent;
    Spot: times the Spot safety factor.  Unknown region: the dearest known extra region.  Another machine type: the
    same ratio applied to `cost` (the kit's own figure for those hours)."""
    extras = {e["region"]: e for e in c["extra"]}
    e = extras.get(region) or max(c["extra"], key=lambda x: float(x["standard"]))
    prov = prov if prov in ("standard", "spot") else "standard"
    reg = _registered_price(c, prov) if reg_price is None else float(reg_price[prov])
    d = max(0.0, float(e[prov]) - reg)
    if prov == "spot":
        d *= float(c.get("spot_safety_factor", 1.25))
    return _cent_up(d * hours if machine == c["machine"] else (d / reg) * cost)


def _zone_region(zone):
    zone = (zone or "").strip()
    return zone.rsplit("-", 1)[0] if zone.count("-") >= 2 else ""


def pending_bookings(ledger=LEDGER, c=None, reg_price=None):
    """(items, problems).  items: (eur, note) rows still to book, bounds before settles.  problems: attempts in an
    extra region whose row cannot be priced (left unbooked: the extra zones stay off until a person looks)."""
    c = c or conf()
    with open(ledger, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    booked, launches, ends = {}, {}, {}
    for r in rows:
        ev = r.get("event")
        key = (r.get("job_id"), str(r.get("attempt")))
        if ev == "manual":
            m = NOTE_RE.match(r.get("note") or "")
            if m:
                try:
                    booked[(m.group(1), m.group(2), m.group(3))] = float(r.get("measured_cost_eur") or 0)
                except ValueError:
                    booked[(m.group(1), m.group(2), m.group(3))] = 0.0
        elif ev == "launch":
            launches.setdefault(key, r)
        elif ev == "end":
            ends.setdefault(key, []).append(r)
    transfer = float(c["transfer_eur_per_attempt"])
    items, problems, bound_of = [], [], {}
    for (job, att), r in launches.items():
        zr = _zone_region(r.get("zone"))
        if not zr or zr == (r.get("region") or "").strip():
            continue
        if (BOUND, job, att) in booked:
            bound_of[(job, att)] = booked[(BOUND, job, att)]
            continue
        prov = (r.get("provisioning") or "standard").strip()
        try:
            maxh, maxc = float(r.get("max_run_hours")), float(r.get("max_cost_eur") or 0)
        except (TypeError, ValueError):
            problems.append("launch row of %s attempt %s has no usable max_run_hours" % (job, att))
            continue
        eur = round(price_part(c, zr, prov, maxh, (r.get("machine_type") or "").strip(), maxc, reg_price) + transfer, 2)
        bound_of[(job, att)] = eur
        items.append((eur, "%s job=%s attempt=%s zone=%s provisioning=%s max_run_hours=%s: worst-case price difference "
                           "to %s plus data transfer %.2f (more_zones.json)"
                      % (BOUND, job, att, r.get("zone"), prov, r.get("max_run_hours"), c["registered_region"], transfer)))
    for (job, att), rs in ends.items():
        r = rs[0]
        zr = _zone_region(r.get("zone"))
        if not zr or zr == (r.get("region") or "").strip() or (SETTLE, job, att) in booked:
            continue
        prov = (r.get("provisioning") or "standard").strip()
        try:
            hours = max(float(x.get("measured_hours")) for x in rs)         # a doubled end row counts once
            cost = max(float(x.get("measured_cost_eur") or 0) for x in rs)
        except (TypeError, ValueError):
            problems.append("end row of %s attempt %s has no usable measured_hours" % (job, att))
            continue
        measured = price_part(c, zr, prov, hours, (r.get("machine_type") or "").strip(), cost, reg_price) + transfer
        bound = bound_of.get((job, att), 0.0)
        items.append((round(measured - bound, 2),
                      "%s job=%s attempt=%s zone=%s provisioning=%s hours=%.4f: measured price difference plus data "
                      "transfer = %.2f; minus the bound %.2f" % (SETTLE, job, att, r.get("zone"), prov, hours,
                                                                measured, bound)))
    return items, problems


BOOK_LOCK = os.path.join(ROOT, "orchestrator", "logs", "more_zones_booking.lock")
BOOK_LOCK_STALE_S = 1800


def _take_book_lock(log):
    """True: this program holds the booking lock.  False: another program is booking right now.  None: the lock file
    could not be used at all (then booking goes on without it, as before the lock existed: a row not booked would
    make the money count too low, which is the worse error).  A lock untouched for 30 minutes was left by a program
    that died and is taken over."""
    for _ in (0, 1):
        try:
            fd = os.open(BOOK_LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(BOOK_LOCK) < BOOK_LOCK_STALE_S:
                    return False
                os.remove(BOOK_LOCK)
            except OSError:
                return False
            continue
        except OSError as e:
            log("more_zones: booking lock not usable (%r): booking without it" % (e,))
            return None
        try:
            os.write(fd, ("pid %d " % os.getpid()).encode("ascii"))
        finally:
            os.close(fd)
        return True
    return False


def book_surcharges(log=print):
    """Books what is waiting, in order (a bound before its settle); stops at the first row that cannot be written.
    Returns (rows booked, True if nothing is left waiting and nothing was unreadable).  One program at a time: several
    programs call this (the training wrapper, the watchdog, eval_runner.py, eval_loop.py), and two of them reading
    the money ledger in the same seconds would each book the same row.  When another program is booking, nothing is
    done here ([], False): the next call sees what that program wrote."""
    held = _take_book_lock(log)
    if held is False:
        return [], False
    try:
        items, problems = pending_bookings()
        for p in problems:
            log("more_zones: NOT BOOKED, a person must look: %s" % p)
        done = []
        for eur, note in items:
            if held:
                try:
                    os.utime(BOOK_LOCK, None)
                except OSError:
                    pass
            p = subprocess.run([sys.executable, "-B", os.path.join(KIT, "cost_guard.py"), "manual",
                                "--eur=%.2f" % eur, "--note", note], cwd=KIT, capture_output=True, text=True,
                               timeout=300)
            if p.returncode != 0:
                log("more_zones: could not book %r: %s" % (note, (p.stdout + p.stderr)[-200:]))
                break
            done.append((eur, note))
            log("more_zones: booked %.2f EUR (%s)" % (eur, note))
        return done, (len(done) == len(items) and not problems)
    finally:
        if held:
            try:
                os.remove(BOOK_LOCK)
            except OSError:
                pass


def decide(headroom=None, c=None, ledger=LEDGER):
    """(use_override, reason).  Fails closed: any doubt -> registered zones only."""
    if os.path.exists(OFF):
        return False, "off switch orchestrator/MORE_ZONES_OFF.txt present"
    probs = override_problems(c=c, pinned=True if c is None else False)
    if probs:
        return False, "settings copy refused: " + "; ".join(probs)
    c = c or conf()
    try:
        items, problems = pending_bookings(ledger, c)
    except Exception as e:  # noqa: BLE001
        return False, "the money ledger could not be read (%r)" % (e,)
    if items or problems:
        return False, "%d surcharge row(s) not booked yet, %d attempt(s) not priceable" % (len(items), len(problems))
    try:
        h = headroom_eur() if headroom is None else headroom
    except (Exception, SystemExit) as e:  # noqa: BLE001  cost_guard may sys.exit on a bad config
        return False, "headroom could not be computed (%r)" % (e,)
    if h < float(c["min_headroom_eur"]):
        return False, "headroom under the 95 %% stop is %.2f EUR, below %.2f EUR" % (h, float(c["min_headroom_eur"]))
    return True, "extra zones allowed (headroom %.2f EUR)" % h


def apply_env(environ=None, headroom=None):
    """Sets or removes P6_SETTINGS in the given environment (default: this process, inherited by the queue)."""
    environ = os.environ if environ is None else environ
    try:
        use, why = decide(headroom=headroom)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        use, why = False, "decision failed (%r)" % (e,)
    if use:
        environ["P6_SETTINGS"] = OVERRIDE.replace("\\", "/")      # Git bash sources it: forward slashes
    else:
        environ.pop("P6_SETTINGS", None)
    return use, why


def main(argv=None):
    cmd = (argv or sys.argv[1:] or ["status"])[0]
    if cmd == "make":
        c = conf()
        print("written:", make_override(c=c))
        print("written:", make_smoke_copy(c=c))
        print('CONF_SHA256 = "%s"' % sha256_file(CONF))
        print('OVERRIDE_SHA256 = "%s"' % sha256_file(OVERRIDE))
        print("copy check:", copy_problems(REGISTERED, OVERRIDE, all_zones(c), c) or "ok",
              "| smoke copy check:", copy_problems(REGISTERED, SMOKE_COPY, extra_zones(c), c) or "ok",
              "| pinned:", "ok" if (sha256_file(CONF), sha256_file(OVERRIDE)) == (CONF_SHA256, OVERRIDE_SHA256)
              else "UPDATE THE TWO CONSTANTS IN more_zones.py")
        return 0
    if cmd == "surcharge":
        done, clean = book_surcharges()
        print("booked %d row(s); %s" % (len(done), "nothing left waiting" if clean else "SOMETHING IS STILL WAITING"))
        return 0 if clean else 1
    if cmd == "smoke-copy-ok":           # for the smoke run: exit 0 only if the extra-zones-only copy is exact
        c = conf()
        probs = conf_problems(c) or copy_problems(REGISTERED, SMOKE_COPY, extra_zones(c), c)
        print("smoke copy:", probs or "ok")
        return 1 if probs else 0
    if cmd == "status":
        use, why = decide()
        c = conf()
        print("extra zones in use: %s -- %s" % ("YES" if use else "no", why))
        print("zones tried, in order:", " ".join(all_zones(c) if use else c["registered_zones"]))
        items, problems = pending_bookings()
        print("surcharge rows not booked yet: %d; attempts not priceable: %d" % (len(items), len(problems)))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())

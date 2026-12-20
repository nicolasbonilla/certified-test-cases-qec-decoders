#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rules_gate.py -- the session refuses to start until the author's yes is written in the rules.

REGLAS_DE_PARADA.md, block "Segundo cambio" (the final text of stop rule 1), says:
    "ES UNA PROPUESTA: vale solo cuando el autor diga que si, y hasta entonces no se ejecuta
     nada.  El programa de la sesion se niega a arrancar si no encuentra, al final de este
     recuadro, la linea <<ACEPTADO por el autor>> con su fecha."
This script is that refusal.  ONE RULE (the same rule is stated in tests/test_rules_gate.py, in
kaggle/PASOS_KAGGLE.md and in reports/03_implementation_notes.md, section 12.5):

    The last line of the "Segundo cambio" block says whether the author has accepted it.
    While the acceptance is pending, that line is
        > **Aceptación:** pendiente del sí del autor.
    THE AUTHOR'S YES REPLACES THAT LINE BY
        > **Aceptación:** ACEPTADO por el autor el DD-MM-AAAA
    where DD-MM-AAAA is the date of the day the author said yes (two digits, hyphen, two
    digits, hyphen, four digits), not before 16-11-2026.  Nothing follows the date: no full
    stop, no remark, no condition.  No other line of the block changes.

It reads the copy of REGLAS_DE_PARADA.md that travels with the code and accepts it only if ALL
of these hold:
  1. the file has exactly one block-quote paragraph whose first line starts with
     "Segundo cambio" (Markdown emphasis marks in front are ignored); the block is that line and
     the block-quote lines (lines starting with ">") that follow it without interruption;
  2. the LAST non-empty line of that block is, after its ">" marker, EXACTLY
         **Aceptación:** ACEPTADO por el autor el DD-MM-AAAA
     with the digits 0-9 in the place of DD, MM and AAAA.  Blanks before the ">" marker, right
     after it and at the end of the line do not count; everything else does (the asterisks,
     the colon, the accent, the single spaces, the hyphens, and that nothing follows the date);
  3. DD-MM-AAAA is a real calendar date, not before 16-11-2026 (the day the last precisions
     were written into the block: an earlier date would accept a text that did not exist yet)
     and not after tomorrow (UTC clock of the machine);
  4. the text of the block WITHOUT that last line is the text this code was written against:
     its SHA-256 (what exactly is hashed: block_text_sha256 below) must be the value pinned in
     PINNED_BLOCK_SHA256.  It is the same value before and after the yes, because the yes
     replaces the last line.  The yes is thereby tied to the wording of the rule: a block that
     was edited, shortened or extended is refused even when it carries the line, and so is a
     yes ADDED below the "pendiente" line instead of replacing it;
  5. the line right after the block is absent, blank, or starts a new list item or a heading,
     and no other block-quote paragraph follows the block after blank lines (Markdown would
     show such text as part of, or as a sequel to, the accepted block).
There is no environment variable and no command-line switch that replaces the line or the
pinned text.  Every refusal says what was EXPECTED and what was FOUND.

IF THE BLOCK IS CHANGED BEFORE THE AUTHOR'S YES (the coordinator edits REGLAS_DE_PARADA.md), the
pinned value must be refreshed, and the code re-read against the new wording, before anything
runs.  This script prints the present value on every call ("text of the 'Segundo cambio'
block ... SHA-256"), also while the acceptance is pending.

The SHA-256 of the file is printed and written to --out together with the line found, so
that the session summary records which text of the rules the run was started under.

Standard library only (it must run before any package is installed).
Exit codes: 0 = accepted; 20 = not accepted (the reason is printed); 2 = usage or file error.

    python rules_gate.py --rules REGLAS_DE_PARADA.md [--out rules_gate.json]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import unicodedata

EXIT_ACCEPTED, EXIT_USAGE, EXIT_REFUSED = 0, 2, 20
BLOCK_TITLE = "Segundo cambio"
PHRASE = "ACEPTADO por el autor"                 # the words REGLAS_DE_PARADA.md asks for
# How the last line of the block starts, pending or accepted.  The two accented letters are built
# from their code points (o with an acute accent is U+00F3, i with an acute accent is U+00ED), so
# that the encoding of this file cannot change what is compared; the lines of the rules file are
# brought to the same composed form (NFC) before they are compared.
ACCEPT_LABEL = "**Aceptaci" + chr(0xF3) + "n:**"
PENDING_LINE = ACCEPT_LABEL + " pendiente del s" + chr(0xED) + " del autor."     # the line that the yes replaces
ACCEPT_PREFIX = ACCEPT_LABEL + " " + PHRASE + " el "             # the yes: these words, the date, nothing more
ACCEPT_FORM = ACCEPT_PREFIX + "DD-MM-AAAA"                       # the one accepted form, as the messages show it
# The earliest date the yes may carry: the day the last precisions were written into the block
# (REGLAS_DE_PARADA.md: "precisiones del 16-11-2026").  An earlier date would accept a text that
# did not exist yet.
EARLIEST_DATE = datetime.date(2026, 11, 16)
# SHA-256 of the text of the "Segundo cambio" block of REGLAS_DE_PARADA.md WITHOUT its last line
# (what exactly is hashed: block_text_sha256 below).  Computed on 2026-11-16 from the rules file as
# the coordinator left it that day, with the precisions of 16-11-2026 in the block: the block is
# lines 37-111 of that file, its last line (111) is the line "Aceptacion: pendiente del si del
# autor.", line 110 is an empty block-quote line, and the hashed text is lines 37-109.  If the
# block changes before the author's yes, this value must be refreshed and the code re-read against
# the new wording.
PINNED_BLOCK_SHA256 = "96c26cf374ba10be7185d2afcdb3269677dbc507d8935fb4303a639c78e2411d"
_EMPHASIS = "*_ \t"
_DATE = r"([0-9]{2})-([0-9]{2})-([0-9]{4})"                      # DD-MM-AAAA, ASCII digits only
_ACCEPT_LINE = re.compile(re.escape(ACCEPT_PREFIX) + _DATE)      # used with fullmatch: nothing after the date
_DATE_AT_START = re.compile(_DATE)
_NEW_BLOCK_AFTER = re.compile(r"\s*(?:\d+[.)]\s|[-*+]\s|#)")     # a list item or a heading starts here


def _quote_content(line):
    """None when the line is not a block-quote line; otherwise its text without the '>' markers."""
    s = line.strip()
    if not s.startswith(">"):
        return None
    while s.startswith(">"):
        s = s[1:].lstrip()
    return s


def block_text_sha256(block_lines):
    """SHA-256 that ties the author's yes to the wording of the rule.  Hashed: the given lines
    of REGLAS_DE_PARADA.md (the "Segundo cambio" block without its last line), each one
    without its line end and without blanks at its end, Unicode-normalised (NFC), joined with
    a line feed and encoded as UTF-8; empty block-quote lines at the end are left out.  So the
    value does not depend on Windows or Unix line ends nor on blanks at the end of a line; any
    other change of the text changes it."""
    rows = [unicodedata.normalize("NFC", line.rstrip()) for line in block_lines]
    while rows and not (_quote_content(rows[-1]) or "").strip():
        rows.pop()
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def _content(line):
    """The text of a block-quote line as it is compared: without the '>' marker, without blanks
    at either end, in composed Unicode form (NFC)."""
    return unicodedata.normalize("NFC", _quote_content(line).strip())


def _dmy(date):
    """A date written as the acceptance line writes it: DD-MM-AAAA."""
    return "%02d-%02d-%04d" % (date.day, date.month, date.year)


def parse_acceptance(content):
    """content = the last line of the block as _content() gives it.  Returns (date, None) when it
    is exactly ACCEPT_FORM with a real date in the place of DD-MM-AAAA, otherwise (None, reason);
    the reason says what was expected and what was found."""
    if not content.startswith(ACCEPT_PREFIX):
        return None, ("it is not the author's acceptance.  EXPECTED (after the '>' marker, exactly): %s  -- with "
                      "the date of the day the author said yes in the place of DD-MM-AAAA and nothing after it.  "
                      "FOUND: %r" % (ACCEPT_FORM, content[:120]))
    rest = content[len(ACCEPT_PREFIX):]
    m = _ACCEPT_LINE.fullmatch(content)
    if m is None:
        d = _DATE_AT_START.match(rest)
        if d is None:
            return None, ("the words %r are not followed by a date written as DD-MM-AAAA (two digits, hyphen, two "
                          "digits, hyphen, four digits).  EXPECTED: %s.  FOUND after those words: %r"
                          % (ACCEPT_PREFIX.rstrip(), ACCEPT_FORM, rest[:80]))
        return None, ("text follows the date.  EXPECTED: nothing after the date %s (no full stop, no remark, no "
                      "condition).  FOUND after the date: %r" % (d.group(0), rest[d.end():][:80]))
    day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        return datetime.date(year, month, day), None
    except ValueError:
        return None, ("%s is not a calendar date.  EXPECTED: a real date written as DD-MM-AAAA (day, month, "
                      "year).  FOUND: %r" % (rest, rest))


def evaluate(text, today=None, pinned_block_sha256=None):
    """Decide whether the rules text carries the author's acceptance of the text this code was
    written against.  Returns a dict with 'accepted' (bool), 'reason' (str: what was expected and
    what was found) and what was found.  today: datetime.date (default: the UTC date of the
    machine).  pinned_block_sha256: the expected block_text_sha256 of the block without its last
    line (default: PINNED_BLOCK_SHA256; the self-checks pin the value of their own synthetic text)."""
    if today is None:
        today = datetime.datetime.now(datetime.timezone.utc).date()
    if pinned_block_sha256 is None:
        pinned_block_sha256 = PINNED_BLOCK_SHA256
    lines = text.splitlines()
    out = {"accepted": False, "reason": "", "block_first_line": None, "block_last_line": None,
           "acceptance_line_number": None, "acceptance_line": None, "acceptance_date": None,
           "block_text_first_line": None, "block_text_last_line": None, "block_text_sha256": None,
           "pinned_block_sha256": pinned_block_sha256, "block_text_is_the_pinned_text": None,
           "accepted_form": ACCEPT_FORM, "earliest_date": EARLIEST_DATE.isoformat(),
           "checked_against_utc_date": today.isoformat()}
    starts = []
    for i, line in enumerate(lines):
        content = _quote_content(line)
        if content is not None and content.lstrip(_EMPHASIS).startswith(BLOCK_TITLE):
            starts.append(i)
    if len(starts) != 1:
        out["reason"] = ("EXPECTED: exactly one block-quote line starting with %r.  FOUND: %d such lines"
                         % (BLOCK_TITLE, len(starts)))
        return out
    start = starts[0]
    end = start
    while end < len(lines) and _quote_content(lines[end]) is not None:
        end += 1
    out["block_first_line"] = start + 1
    out["block_last_line"] = end
    last = start
    for i in range(start, end):
        if _quote_content(lines[i]).strip():
            last = i
    # The text of the proposal: the block WITHOUT its last non-empty line (the line that says
    # whether the author has accepted), hashed as block_text_sha256 describes.  The yes replaces
    # that last line, so this text and its SHA-256 are the same before and after the yes.
    text_end = last                                                # exclusive
    while text_end > start and not _quote_content(lines[text_end - 1]).strip():
        text_end -= 1
    out["block_text_first_line"] = start + 1
    out["block_text_last_line"] = text_end
    out["block_text_sha256"] = block_text_sha256(lines[start:last])
    out["block_text_is_the_pinned_text"] = bool(out["block_text_sha256"] == pinned_block_sha256)
    closing = _content(lines[last])
    where = "line %d, the last line of the %r block (lines %d-%d)" % (last + 1, BLOCK_TITLE, start + 1, end)
    if closing.startswith(ACCEPT_PREFIX):
        out["acceptance_line_number"] = last + 1
        out["acceptance_line"] = lines[last].strip()
    date, why = parse_acceptance(closing)
    if date is None:
        out["reason"] = "%s: %s" % (where, why)
        others = [i + 1 for i in range(start, last) if _content(lines[i]).startswith(ACCEPT_PREFIX)]
        if others:
            out["reason"] += ("  (A line starting with %r exists at line %s, but it is not the last line of the "
                              "block; the acceptance must be the LAST line)" % (ACCEPT_PREFIX.rstrip(), others))
        return out
    out["acceptance_date"] = date.isoformat()
    if date < EARLIEST_DATE:
        out["reason"] = ("%s: the date is too early.  EXPECTED: a date from %s on (the day the last precisions were "
                         "written into the block; an earlier yes would accept a text that did not exist yet).  "
                         "FOUND: %s" % (where, _dmy(EARLIEST_DATE), _dmy(date)))
        return out
    latest = today + datetime.timedelta(days=1)
    if date > latest:
        out["reason"] = ("%s: the date is in the future.  EXPECTED: a date not after %s (tomorrow on this machine's "
                         "UTC clock; today is %s there).  FOUND: %s" % (where, _dmy(latest), _dmy(today), _dmy(date)))
        return out
    if not re.fullmatch(r"[0-9a-f]{64}", str(pinned_block_sha256)):
        out["reason"] = ("no valid SHA-256 of the rule text is pinned in rules_gate.py (%r), so the acceptance "
                         "cannot be tied to the text" % (pinned_block_sha256,))
        return out
    if not out["block_text_is_the_pinned_text"]:
        out["reason"] = ("the text of the %r block without its last line (lines %d-%d) is not the text this code "
                         "was written against.  EXPECTED SHA-256 (pinned in rules_gate.py): %s.  FOUND: %s.  The "
                         "acceptance line must REPLACE the line %r, and no other line of the block may change"
                         % (BLOCK_TITLE, start + 1, text_end, pinned_block_sha256, out["block_text_sha256"],
                            PENDING_LINE))
        still = [i + 1 for i in range(start, last) if _content(lines[i]).startswith(ACCEPT_LABEL)]
        if still:
            out["reason"] += ("; line %s still starts with %r: the acceptance was ADDED below that line instead of "
                              "replacing it" % (still, ACCEPT_LABEL))
        out["reason"] += ("; if the rule was reworded on purpose, the code must be re-read against it and "
                          "PINNED_BLOCK_SHA256 refreshed")
        return out
    if end < len(lines) and lines[end].strip() and not _NEW_BLOCK_AFTER.match(lines[end]):
        out["reason"] = ("line %d, right after the block, is neither blank nor the start of a list item or of a "
                         "heading (%r): Markdown shows it as a continuation of the accepted block.  The acceptance "
                         "line must be the last text of the block" % (end + 1, lines[end].strip()[:80]))
        return out
    nxt = end
    while nxt < len(lines) and not lines[nxt].strip():
        nxt += 1
    if end < nxt < len(lines) and _quote_content(lines[nxt]) is not None:
        out["reason"] = ("another block-quote paragraph follows the %r block at line %d (%r): nothing may be "
                         "appended to the accepted text" % (BLOCK_TITLE, nxt + 1, lines[nxt].strip()[:80]))
        return out
    out["accepted"] = True
    out["reason"] = ("line %d of the rules file is the last line of the %r block and reads %r; the text of the "
                     "block without that line is the pinned text (SHA-256 %s)"
                     % (last + 1, BLOCK_TITLE, lines[last].strip(), out["block_text_sha256"]))
    return out


def check_file(path, today=None, pinned_block_sha256=None):
    """evaluate() on a file, plus its SHA-256 and size.  Raises OSError if it cannot be read."""
    with open(path, "rb") as f:
        raw = f.read()
    result = {"rules_file": os.path.abspath(path), "rules_sha256": hashlib.sha256(raw).hexdigest(),
              "rules_bytes": len(raw)}
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        result.update({"accepted": False, "reason": "the rules file is not UTF-8 text: %s" % (exc,)})
        return result
    result.update(evaluate(text, today=today, pinned_block_sha256=pinned_block_sha256))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="Refuse to start unless the author's acceptance is written in the rules.")
    ap.add_argument("--rules", required=True, help="REGLAS_DE_PARADA.md (the copy shipped with the code)")
    ap.add_argument("--out", default=None, help="JSON file for the result (SHA-256 of the rules, line found)")
    args = ap.parse_args(argv)
    try:                                           # the lines printed below quote Spanish text
        sys.stdout.reconfigure(errors="backslashreplace")
    except Exception:
        pass
    try:
        result = check_file(args.rules)
    except OSError as exc:
        print("RULES GATE: ERROR: cannot read %s: %s" % (args.rules, exc))
        return EXIT_USAGE
    result["checked_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if args.out:
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, sort_keys=True, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, args.out)
    print("RULES GATE: file %s" % (result["rules_file"],))
    print("RULES GATE: SHA-256 %s (%d bytes)" % (result["rules_sha256"], result["rules_bytes"]))
    if result.get("block_text_sha256"):
        print("RULES GATE: text of the %r block without its last line (lines %s-%s): SHA-256 %s; pinned in "
              "rules_gate.py: %s; identical: %s"
              % (BLOCK_TITLE, result.get("block_text_first_line"), result.get("block_text_last_line"),
                 result["block_text_sha256"], result.get("pinned_block_sha256"),
                 "yes" if result.get("block_text_is_the_pinned_text") else "NO"))
    if result["accepted"]:
        print("RULES GATE: ACCEPTED: %s (date %s)" % (result["reason"], result["acceptance_date"]))
        return EXIT_ACCEPTED
    print("RULES GATE: NOT ACCEPTED: %s" % (result["reason"],))
    print("RULES GATE: the session does not start.  The final text of stop rule 1 is a proposal until the author "
          "says yes.  The yes is recorded by REPLACING the last line of the %r block of REGLAS_DE_PARADA.md, "
          "which reads   > %s   while the acceptance is pending, by   > %s   with the date of the day the author "
          "said yes in the place of DD-MM-AAAA (not before %s), nothing after the date, and no other line of the "
          "block changed" % (BLOCK_TITLE, PENDING_LINE, ACCEPT_FORM, _dmy(EARLIEST_DATE)))
    return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())

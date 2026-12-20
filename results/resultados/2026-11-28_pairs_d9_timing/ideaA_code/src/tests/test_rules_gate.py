# -*- coding: utf-8 -*-
"""Self-checks of rules_gate.py on synthetic rule texts.  The one rule they check (the same rule
is stated in rules_gate.py, in kaggle/PASOS_KAGGLE.md and in the notes, section 12.5): the
session starts only when the LAST line of the "Segundo cambio" block is, after its ">" marker,
exactly
    **Aceptación:** ACEPTADO por el autor el DD-MM-AAAA
where DD-MM-AAAA is the date of the day the author said yes, not before 16-11-2026 and not
after tomorrow, with nothing after the date; that line REPLACES the line
    **Aceptación:** pendiente del sí del autor.
and the text of the block without its last line is the pinned text."""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import io
import os
import tempfile

import rules_gate

TODAY = datetime.date(2026, 11, 20)

HEAD = [
    "# Reglas",
    "",
    "1. **Copia exacta.** Mi copia debe dar lo mismo.",
    "",
    "   > **Primer cambio del 14-11-2026 (SUSTITUIDO por el segundo, más abajo).** Texto antiguo.",
    "",
]
# the "Segundo cambio" block without its last line: lines 7-11 of _text()
RULE = [
    "   > **Segundo cambio del 14-11-2026, antes de ejecutar nada. ES UNA PROPUESTA.** El programa se niega a",
    "   > arrancar si no encuentra, al final de este recuadro, la línea «ACEPTADO por el autor» con su fecha.",
    "   >",
    "   > - **1a. Copia exacta, sin margen.** Texto.",
    "   >",
]
# the last line of the block (line 12 of _text()): while the acceptance is pending, and as the yes leaves it
PENDING = "   > **Aceptación:** pendiente del sí del autor."
YES = "   > **Aceptación:** ACEPTADO por el autor el 17-11-2026"
TAIL = ["2. **Cordura.** Texto.", "", "- Decir sí o no al segundo cambio de la regla 1."]
# The value pinned in rules_gate.py belongs to the real REGLAS_DE_PARADA.md.  These self-checks
# work on a synthetic block, so they pin the text of that block instead: the block without its
# last line (lines 7-10 of _text(); the empty block-quote line 11 is left out by the hash).
REAL_PIN = rules_gate.PINNED_BLOCK_SHA256
SYN = rules_gate.block_text_sha256(RULE)
rules_gate.PINNED_BLOCK_SHA256 = SYN


def _text(closing=PENDING, extra=(), newline="\n", tail=TAIL, rule=RULE):
    """A synthetic rules file: lines 1-6 the head, lines 7-11 the rule, line 12 the last line of
    the block (closing), then any extra lines and the tail."""
    return newline.join(HEAD + list(rule) + [closing] + list(extra) + list(tail)) + newline


def _yes(date_text):
    """The acceptance line with the given text in the place of the date."""
    return "   > **Aceptación:** ACEPTADO por el autor el " + date_text


def test_the_one_accepted_form_is_spelled_the_same_everywhere():
    # rules_gate.py builds the two accented letters from their code points; this file, the guide
    # and the notes write them out.  They must be the same characters.
    assert rules_gate.ACCEPT_FORM == "**Aceptación:** ACEPTADO por el autor el DD-MM-AAAA"
    assert rules_gate.PENDING_LINE == "**Aceptación:** pendiente del sí del autor."
    assert rules_gate.EARLIEST_DATE == datetime.date(2026, 11, 16)
    assert PENDING.strip() == "> " + rules_gate.PENDING_LINE
    assert YES.strip() == "> " + rules_gate.ACCEPT_PREFIX + "17-11-2026"
    assert _yes("DD-MM-AAAA").strip() == "> " + rules_gate.ACCEPT_FORM
    # the value pinned for the real rules file is a SHA-256: 64 hexadecimal digits
    assert len(REAL_PIN) == 64 and not REAL_PIN.strip("0123456789abcdef")


def test_pending_proposal_is_refused():
    r = rules_gate.evaluate(_text(), today=TODAY)
    assert r["accepted"] is False and "is not the author's acceptance" in r["reason"]
    # the refusal says what was expected and what was found
    assert "EXPECTED" in r["reason"] and "FOUND" in r["reason"]
    assert rules_gate.ACCEPT_FORM in r["reason"] and rules_gate.PENDING_LINE in r["reason"]
    assert r["block_first_line"] == 7 and r["block_last_line"] == 12
    # neither the pending line nor the sentence of the block that only QUOTES the words is an acceptance
    assert r["acceptance_line"] is None and r["acceptance_date"] is None


def test_the_yes_replaces_the_pending_line_and_is_accepted():
    r = rules_gate.evaluate(_text(YES), today=TODAY)
    assert r["accepted"] is True, r["reason"]
    assert r["acceptance_line_number"] == 12 and r["acceptance_date"] == "2026-11-17"
    assert r["block_first_line"] == 7 and r["block_last_line"] == 12
    assert r["acceptance_line"] == YES.strip()
    # Windows line ends; other blanks before the ">" marker, right after it and at the end of the line
    assert rules_gate.evaluate(_text(YES, newline="\r\n"), today=TODAY)["accepted"] is True
    for line in (">**Aceptación:** ACEPTADO por el autor el 17-11-2026",
                 "      >   **Aceptación:** ACEPTADO por el autor el 17-11-2026   ",
                 "   > **Aceptación:** ACEPTADO por el autor el 17-11-2026\t"):
        r = rules_gate.evaluate(_text(line), today=TODAY)
        assert r["accepted"] is True and r["acceptance_date"] == "2026-11-17", (line, r["reason"])
    # the first accepted date is 16-11-2026; tomorrow on the machine's clock is still accepted
    # (the author may be one time zone ahead)
    assert rules_gate.evaluate(_text(_yes("16-11-2026")), today=TODAY)["accepted"] is True
    assert rules_gate.evaluate(_text(_yes("21-11-2026")), today=TODAY)["accepted"] is True
    # the accented letter written as two characters (o + combining accent) is the same text
    decomposed = YES.replace(chr(0xF3), "o" + chr(0x301))
    assert decomposed != YES and rules_gate.evaluate(_text(decomposed), today=TODAY)["accepted"] is True


def test_misplaced_acceptance_is_refused():
    # ADDED below the pending line instead of replacing it: the pending line is then part of the hashed text
    r = rules_gate.evaluate(_text(PENDING, [YES]), today=TODAY)
    assert r["accepted"] is False and "not the text this code was written against" in r["reason"]
    assert "ADDED below" in r["reason"] and r["acceptance_line_number"] == 13
    # followed by another line of the block: not the last line of the block
    r = rules_gate.evaluate(_text(YES, ["   > Nota posterior."]), today=TODAY)
    assert r["accepted"] is False and "not the last line of the block" in r["reason"]
    # after a blank line the block-quote has ended: the line is outside the block
    r = rules_gate.evaluate(_text(PENDING, ["", YES]), today=TODAY)
    assert r["accepted"] is False and "is not the author's acceptance" in r["reason"]
    # after the next rule: outside the block
    r = rules_gate.evaluate(_text(tail=TAIL + [YES]), today=TODAY)
    assert r["accepted"] is False
    # not a block-quote line at all, below the pending line or in its place
    r = rules_gate.evaluate(_text(PENDING, [YES.replace(">", " ")]), today=TODAY)
    assert r["accepted"] is False
    r = rules_gate.evaluate(_text(YES.replace(">", " ")), today=TODAY)
    assert r["accepted"] is False
    # two blocks with the title: ambiguous
    r = rules_gate.evaluate(_text(YES, tail=TAIL + ["   > **Segundo cambio** otra vez", YES]), today=TODAY)
    assert r["accepted"] is False and "exactly one" in r["reason"]


def test_malformed_acceptance_is_refused():
    for line, word in (
            # not the one form: the form of the earlier rounds, other letters, other marks, other spaces
            ("   > ACEPTADO por el autor el 17-11-2026", "is not the author's acceptance"),
            ("   > **Aceptación:** aceptado por el autor el 17-11-2026", "is not the author's acceptance"),
            ("   > Aceptación: ACEPTADO por el autor el 17-11-2026", "is not the author's acceptance"),
            ("   > **Aceptacion:** ACEPTADO por el autor el 17-11-2026", "is not the author's acceptance"),
            ("   > **Aceptación:**  ACEPTADO por el autor el 17-11-2026", "is not the author's acceptance"),
            ("   > **Aceptación:** ACEPTADO por el autor el", "is not the author's acceptance"),
            # the words are right, the date is not written as DD-MM-AAAA
            (_yes("pendiente, 17-11-2026"), "not followed by a date written as DD-MM-AAAA"),
            (_yes("2026-11-17"), "not followed by a date written as DD-MM-AAAA"),
            (_yes("17/11/2026"), "not followed by a date written as DD-MM-AAAA"),
            (_yes("17.11.2026"), "not followed by a date written as DD-MM-AAAA"),
            (_yes("17 de noviembre de 2026"), "not followed by a date written as DD-MM-AAAA"),
            (_yes("7-11-2026"), "not followed by a date written as DD-MM-AAAA"),
            (_yes("17-11-26"), "not followed by a date written as DD-MM-AAAA"),
            (_yes(" 17-11-2026"), "not followed by a date written as DD-MM-AAAA"),
            # written as DD-MM-AAAA, but not a date, or before the last precisions of the block, or too late
            (_yes("31-11-2026"), "is not a calendar date"),
            (_yes("15-11-2026"), "the date is too early"),
            (_yes("14-11-2026"), "the date is too early"),
            (_yes("25-11-2026"), "the date is in the future")):
        r = rules_gate.evaluate(_text(line), today=TODAY)
        assert r["accepted"] is False and word in r["reason"], (line, r["reason"])
        assert "EXPECTED" in r["reason"] and "FOUND" in r["reason"], (line, r["reason"])


def test_file_hash_and_exit_codes():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "REGLAS_DE_PARADA.md")
        raw = b"\xef\xbb\xbf" + _text(YES).encode("utf-8")
        with open(path, "wb") as f:
            f.write(raw)
        r = rules_gate.check_file(path, today=TODAY)
        assert r["accepted"] is True and r["rules_sha256"] == hashlib.sha256(raw).hexdigest()
        assert r["rules_bytes"] == len(raw)
        # the command line: a pending proposal gives exit code 20 and writes the result; a missing file gives 2
        pending = os.path.join(tmp, "pending.md")
        with open(pending, "wb") as f:
            f.write(_text().encode("utf-8"))
        out = os.path.join(tmp, "gate.json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = rules_gate.main(["--rules", pending, "--out", out])
            missing = rules_gate.main(["--rules", os.path.join(tmp, "no_such_file.md")])
        assert code == 20 and missing == 2 and os.path.isfile(out)
        # what is printed says what was expected, what was found, and how the yes is written
        printed = buf.getvalue()
        assert "RULES GATE: NOT ACCEPTED" in printed and "EXPECTED" in printed and "FOUND" in printed
        assert rules_gate.ACCEPT_FORM in printed and rules_gate.PENDING_LINE in printed
        assert "REPLACING the last line" in printed


def test_the_yes_is_tied_to_the_text_of_the_block():
    # the last line of the block is not part of the hashed text; everything before it is
    r = rules_gate.evaluate(_text(YES), today=TODAY)
    assert r["accepted"] is True and r["block_text_sha256"] == SYN and r["block_text_is_the_pinned_text"] is True
    assert r["block_text_first_line"] == 7 and r["block_text_last_line"] == 10
    # while the acceptance is pending the same text gives the same value (it can be checked before the yes)
    r = rules_gate.evaluate(_text(), today=TODAY)
    assert r["accepted"] is False and r["block_text_sha256"] == SYN and r["block_text_is_the_pinned_text"] is True
    assert r["block_text_first_line"] == 7 and r["block_text_last_line"] == 10
    # Windows line ends, blanks at the end of a line, one more or one fewer empty quote line before
    # the last line: the same text
    assert rules_gate.evaluate(_text(YES, newline="\r\n"), today=TODAY)["block_text_sha256"] == SYN
    padded = "\n".join(HEAD + [ln + "  " for ln in RULE] + ["   >", YES] + TAIL) + "\n"
    r = rules_gate.evaluate(padded, today=TODAY)
    assert r["accepted"] is True and r["block_text_sha256"] == SYN, r["reason"]
    tight = "\n".join(HEAD + RULE[:-1] + [YES] + TAIL) + "\n"
    r = rules_gate.evaluate(tight, today=TODAY)
    assert r["accepted"] is True and r["block_text_sha256"] == SYN, r["reason"]
    # one word of the rule changed, or a sentence added before the last line: refused, and the
    # refusal gives the expected and the found SHA-256
    changed = _text(YES).replace("sin margen", "con margen")
    r = rules_gate.evaluate(changed, today=TODAY)
    assert r["accepted"] is False and "not the text this code was written against" in r["reason"]
    assert r["block_text_sha256"] != SYN and r["acceptance_date"] == "2026-11-17"
    assert "EXPECTED SHA-256" in r["reason"] and SYN in r["reason"] and r["block_text_sha256"] in r["reason"]
    added = _text(YES, rule=RULE + ["   > Y solo para el modelo de distancia 9."])
    r = rules_gate.evaluate(added, today=TODAY)
    assert r["accepted"] is False and "not the text this code was written against" in r["reason"]
    assert "ADDED below" not in r["reason"]
    # the value pinned in rules_gate.py belongs to the real rules file, not to this synthetic text
    r = rules_gate.evaluate(_text(YES), today=TODAY, pinned_block_sha256=REAL_PIN)
    assert r["accepted"] is False and r["pinned_block_sha256"] == REAL_PIN
    # without a valid pinned value nothing is accepted
    r = rules_gate.evaluate(_text(YES), today=TODAY, pinned_block_sha256="not-a-hash")
    assert r["accepted"] is False and "no valid SHA-256" in r["reason"]


def test_words_after_the_date_and_text_after_the_block_are_refused():
    # nothing may follow the date: not a full stop, not closing emphasis marks, not a remark
    for line, found in ((_yes("17-11-2026."), "'.'"),
                        (_yes("17-11-2026**"), "'**'"),
                        (_yes("17-11-2026, salvo para el modelo preciso."), "', salvo para el modelo preciso.'"),
                        (_yes("17-11-2026 (provisional)"), "' (provisional)'"),
                        (_yes("17-11-2026 y 18-11-2026"), "' y 18-11-2026'")):
        r = rules_gate.evaluate(_text(line), today=TODAY)
        assert r["accepted"] is False and "text follows the date" in r["reason"], (line, r["reason"])
        assert "EXPECTED: nothing after the date 17-11-2026" in r["reason"], (line, r["reason"])
        assert ("FOUND after the date: " + found) in r["reason"], (line, r["reason"])
    # a line right after the block that Markdown would show inside it
    r = rules_gate.evaluate(_text(YES, ["   solo si el margen sale por debajo de 0,1"]), today=TODAY)
    assert r["accepted"] is False and "right after the block" in r["reason"]
    # another block-quote paragraph after a blank line
    r = rules_gate.evaluate(_text(YES, ["", "   > Nota: vale solo para el modelo de distancia 9."]), today=TODAY)
    assert r["accepted"] is False and "another block-quote paragraph" in r["reason"]
    # the end of the file, a blank line or the next list item after the block are fine
    assert rules_gate.evaluate(_text(YES, tail=[]), today=TODAY)["accepted"] is True
    assert rules_gate.evaluate(_text(YES, [""]), today=TODAY)["accepted"] is True

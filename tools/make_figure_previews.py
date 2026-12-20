#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_figure_previews.py -- writes the PNG previews of the figures of the main text that README.md shows
(docs/img/fig1.png ...), by cutting each figure out of the compiled PDF of the paper.

    pip install pymupdf
    python -B tools/make_figure_previews.py paper/main.pdf docs/img [--dpi 300]

A figure is found by its caption (a text block that starts with "FIG. n."): the preview is the smallest rectangle
that holds everything drawn and written between the top of the page and that caption, within the caption's width.
Nothing is redrawn and no number is typed here: the previews are pictures of the figures as the paper prints them
(their sources are paper/figs/*.tex; docs/FIGURE_PROVENANCE.md says where each plotted value comes from).
"""
import argparse
import os
import re
import sys


def figure_boxes(page, fitz):
    """[(number, Rect)] for the figures of one page."""
    out = []
    blocks = page.get_text("blocks")
    for b in blocks:
        m = re.match(r"FIG\. (\d+)\.", b[4].strip())
        if not m:
            continue
        x0, x1, y1 = b[0] - 3.0, b[2] + 3.0, b[1] - 1.0
        tops = [c[3] for c in blocks if c[3] < b[1] - 1.0 and c[4].strip().startswith(("FIG.", "TABLE"))]
        y0 = max(tops) if tops else 0.0                      # a caption higher on the page ends the area above it
        box = None
        written = [c for c in blocks if not re.fullmatch(r"\d+", c[4].strip())]        # not the page number
        for r in [fitz.Rect(d["rect"]) for d in page.get_drawings()] + [fitz.Rect(c[:4]) for c in written]:
            if r.is_empty and r.width == 0 and r.height == 0:
                continue
            if r.x0 >= x0 and r.x1 <= x1 and r.y0 >= y0 and r.y1 <= y1:
                box = fitz.Rect(r) if box is None else box | r
        if box is None:
            raise SystemExit("figure %s: nothing found above its caption" % m.group(1))
        out.append((int(m.group(1)), box + (-4, -4, 4, 4)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("out")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    try:
        import fitz                                          # PyMuPDF
    except ImportError:
        sys.exit("PyMuPDF is needed: pip install pymupdf")
    os.makedirs(a.out, exist_ok=True)
    doc = fitz.open(a.pdf)
    n = 0
    for page in doc:
        for number, box in figure_boxes(page, fitz):
            pix = page.get_pixmap(matrix=fitz.Matrix(a.dpi / 72.0, a.dpi / 72.0), clip=box, alpha=False)
            name = os.path.join(a.out, "fig%d.png" % number)
            pix.save(name)
            n += 1
            print("%s: page %d, %d x %d pixels" % (name, page.number + 1, pix.width, pix.height))
    if not n:
        sys.exit("no caption 'FIG. n.' found in %s" % a.pdf)


if __name__ == "__main__":
    main()

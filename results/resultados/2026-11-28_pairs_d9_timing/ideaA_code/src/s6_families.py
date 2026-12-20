#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s6_families.py -- how the candidates of session 6 are PRODUCED (PLAN_SESION_6.md section 1, second text of
2026-11-22, written before anything of it ran).  Pure functions: the standard library only (numpy is imported inside
draw_sample alone), so that every rule here can be checked anywhere in seconds (src/tests/test_session6.py --pure).

This file and src/search6.py are the two NEW files that "produce and evaluate candidates": together with the files of
earlier sessions that they use, they are what the fingerprint of a resumed search covers (plan section 7 a,
search6.code_fp6).  Nothing of the reports, of the checks after the search or of rule 4 is here.

  the list of the plan      subset_table(path, k): every subset of k mechanisms of path 1 in the order of
                            itertools.combinations over the path's mechanisms in PATH ORDER (the order of the stored
                            list, which is the order of the walk and is not increasing), indexed from 0
  A5, A6                    stream_all(path, k): that list, in its order
  A7, A8                    draw_sample(C(17, k), n, seed): numpy.random.default_rng(seed).choice(C(17, k), size=n,
                            replace=False, shuffle=True); stream_sample(path, k, indices): the subsets with those
                            indices, in the order in which choice returned them
  R7                        stream_children(path, hits): for each hit of A8 in evaluation order, its subsets with one
                            mechanism fewer, in the order of itertools.combinations over the hit's mechanisms in path
                            order
  a candidate               canonical(members): the increasing list of its indices (the key under which it is stored
                            and deduplicated)
  positions_at / index_of_positions   the same index <-> subset map written WITHOUT itertools (lexicographic rank and
                            unrank), used to store every candidate's index and compared with the list in the
                            self-checks

Every stream yields (candidate in canonical form, (index of its subset in the list of its size, position in the
sample or -1, record of the A8 hit it comes from or -1, the mechanism removed from that hit or -1)).
"""
from __future__ import annotations

import itertools
import math


def comb(n, k):
    """C(n, k); 0 outside 0 <= k <= n."""
    n, k = int(n), int(k)
    if k < 0 or n < 0 or k > n:
        return 0
    return math.comb(n, k)


def check_path(path):
    """The path as a tuple of distinct mechanism indices, in path order.  Raises ValueError."""
    p = tuple(int(m) for m in path)
    if not p or len(set(p)) != len(p) or min(p) < 0:
        raise ValueError("a path must list distinct mechanisms (indices >= 0); got %r" % (path,))
    return p


def canonical(members):
    """The canonical form of a candidate: the increasing tuple of its mechanism indices.  Raises ValueError when a
    mechanism is repeated."""
    t = tuple(sorted(int(m) for m in members))
    if len(set(t)) != len(t):
        raise ValueError("candidate %r has a repeated mechanism" % (members,))
    return t


def subset_table(path, k):
    """THE list of PLAN_SESION_6.md section 1: all subsets of size k of the path, in the order of
    itertools.combinations over the path's mechanisms in path order; entry i is the subset of index i, its members in
    path order."""
    return list(itertools.combinations(check_path(path), int(k)))


def positions_at(n, k, index):
    """The positions (increasing, in 0..n-1) of the subset of index `index` in the order of itertools.combinations of
    n items taken k at a time: the lexicographic unrank, written without itertools.  Raises IndexError."""
    n, k, index = int(n), int(k), int(index)
    if not (0 <= index < comb(n, k)):
        raise IndexError("index %d is outside 0..%d (C(%d, %d) subsets)" % (index, comb(n, k) - 1, n, k))
    out = []
    x = 0
    r = index
    for j in range(k):
        while True:
            c = comb(n - x - 1, k - j - 1)          # subsets whose j-th position is x (the earlier ones fixed)
            if r < c:
                break
            r -= c
            x += 1
        out.append(x)
        x += 1
    return tuple(out)


def index_of_positions(n, positions):
    """The inverse of positions_at: the index of the subset with these increasing positions.  Raises ValueError."""
    n = int(n)
    pos = [int(p) for p in positions]
    k = len(pos)
    if any(p < 0 or p >= n for p in pos) or any(b <= a for a, b in zip(pos, pos[1:])):
        raise ValueError("positions must be strictly increasing inside 0..%d; got %r" % (n - 1, positions))
    r = 0
    prev = -1
    for j, p in enumerate(pos):
        for x in range(prev + 1, p):
            r += comb(n - x - 1, k - j - 1)
        prev = p
    return r


def positions_of(path, members):
    """The increasing positions on the path of the members of a set.  Raises ValueError when a member is not on the
    path or is repeated."""
    where = dict((int(m), i) for i, m in enumerate(path))
    try:
        pos = sorted(where[int(m)] for m in members)
    except KeyError as exc:
        raise ValueError("mechanism %s of %r is not on the path" % (exc, tuple(members)))
    if len(set(pos)) != len(pos):
        raise ValueError("set %r has a repeated mechanism" % (tuple(members),))
    return tuple(pos)


def in_path_order(path, members):
    """The members of a subset of the path, in path order."""
    return tuple(int(path[i]) for i in positions_of(path, members))


def subset_index(path, members):
    """The index of a subset of the path in the list of its size (subset_table), computed by rank."""
    return index_of_positions(len(path), positions_of(path, members))


def children(path, members):
    """PLAN_SESION_6.md section 1, family R7: the subsets obtained by removing ONE mechanism from a set of the path,
    in the order of itertools.combinations over the set's mechanisms in path order.  Returns [(child, members in path
    order; the mechanism removed)]: the first child lacks the LAST mechanism of the set along the path, the last
    child lacks the first."""
    seq = in_path_order(path, members)
    out = []
    for combo in itertools.combinations(seq, len(seq) - 1):
        gone = [m for m in seq if m not in combo]
        if len(gone) != 1:
            raise AssertionError("a child of %r lacks %d mechanisms" % (seq, len(gone)))
        out.append((combo, gone[0]))
    return out


def stream_all(path, k):
    """Families A5 and A6: ALL subsets of size k, in the order of the list."""
    for i, combo in enumerate(itertools.combinations(check_path(path), int(k))):
        yield canonical(combo), (i, -1, -1, -1)


def stream_sample(path, k, indices):
    """Families A7 and A8: the subsets whose indices were drawn, in the order in which they were drawn."""
    table = subset_table(path, k)
    for j, i in enumerate(indices):
        i = int(i)
        if not (0 <= i < len(table)):
            raise IndexError("drawn index %d is outside the %d subsets of size %d" % (i, len(table), int(k)))
        yield canonical(table[i]), (i, j, -1, -1)


def stream_children(path, hits):
    """Family R7: hits = [(record, members)] of the hits of A8 of one basis in evaluation order; for each, its
    children (children()), each with the index of its own subset in the list of its size."""
    path = check_path(path)
    for record, members in hits:
        for combo, gone in children(path, members):
            yield canonical(combo), (subset_index(path, combo), -1, int(record), int(gone))


def draw_sample(population, n, seed):
    """PLAN_SESION_6.md section 1, "The samples A7 and A8":
    numpy.random.default_rng(seed).choice(C(17, k), size=n, replace=False, shuffle=True), as a list of Python
    integers in the order in which choice returns them.  The stream of Generator.choice is not promised across numpy
    versions: the caller stores what was drawn (and the numpy version)."""
    import numpy as np
    population, n = int(population), int(n)
    if not (0 <= n <= population):
        raise ValueError("a sample of %d cannot be drawn without replacement from %d subsets" % (n, population))
    idx = np.random.default_rng(int(seed)).choice(population, size=n, replace=False, shuffle=True)
    out = [int(i) for i in idx]
    if len(set(out)) != len(out) or any(not (0 <= i < population) for i in out):
        raise AssertionError("numpy's choice returned a repeated or an out-of-range index")
    return out

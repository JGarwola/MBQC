"""Extract CLEAN logical-image operators for the healed dislocation H.

Take the output-supported stabilizer groups for X-input and Z-input,
compute their intersection (the input-independent code stabilizers) via
Zassenhaus, pick an image row (in one group, not the other's span) and
greedily minimize its weight over the intersection — the minimal-weight
representative is the microscopic fused logical operator.
"""
# --- repo path setup -----------------------------------------------------
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(REPO_ROOT, "visualization"),
           _os.path.join(REPO_ROOT, "sweeps"),
           _os.path.join(REPO_ROOT, "diagnostics"),
           _os.path.join(REPO_ROOT, "verification"),
           REPO_ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --------------------------------------------------------------------------

import sys, types
fake = types.ModuleType("quimb"); fake.measure = lambda *a, **k: None
sys.modules.setdefault("quimb", fake)
import numpy as np
from test_dislocation_h import build, run_sim
from _dbg_dislocation_group import output_group, rank_gf2, in_span, pretty

CORE_MODE = "nn-patch"
Y_D = 3


def rref(A):
    A = A.copy() % 2
    r = 0
    pivots = []
    for c in range(A.shape[1]):
        piv = None
        for rr in range(r, A.shape[0]):
            if A[rr, c]:
                piv = rr
                break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for rr in range(A.shape[0]):
            if rr != r and A[rr, c]:
                A[rr] ^= A[r]
        pivots.append(c)
        r += 1
    return A[:r], pivots


def intersection(A, B):
    """Zassenhaus: basis of rowspace(A) ∩ rowspace(B)."""
    n = A.shape[1]
    top = np.concatenate([A, A], axis=1)
    bot = np.concatenate([B, np.zeros_like(B)], axis=1)
    M = np.vstack([top, bot]) % 2
    R, _ = rref(M)
    inter = []
    for row in R:
        if not row[:n].any() and row[n:].any():
            inter.append(row[n:])
    return np.array(inter, dtype=np.uint8) if inter else \
        np.zeros((0, n), dtype=np.uint8)


def greedy_min_weight(v, basis, iters=200):
    v = v.copy()
    for _ in range(iters):
        w = v.sum()
        best = None
        for row in basis:
            nw = (v ^ row).sum()
            if nw < w:
                w = nw
                best = row
        if best is None:
            return v
        v = v ^ best
    return v


if __name__ == "__main__":
    main_run = True
else:
    main_run = False

if main_run:
    G, meta, pos, outputs = build(Y_D, core_mode=CORE_MODE)
    out_set = set(outputs)
    n_q = max(G.nodes()) + 1
    groups = {}
    for inb in ("X", "Z"):
        sim, _ = run_sim(G, pos, outputs, inb, 1234)
        sub, outs = output_group(sim, n_q, out_set)
        groups[inb] = sub
    subX, subZ = groups["X"], groups["Z"]
    inter = intersection(subX, subZ)
    print(f"group sizes: X {rank_gf2(subX)}, Z {rank_gf2(subZ)}, "
          f"intersection {rank_gf2(inter) if len(inter) else 0}")

    outs = sorted(out_set)
    for a, b, tag in ((subX, subZ, "Xbar_in image (clean)"),
                      (subZ, subX, "Zbar_in image (clean)")):
        for row in a:
            if not in_span(b, row):
                clean = greedy_min_weight(row, inter)
                print(f"{tag}: weight {int(clean.sum())}")
                print("   " + pretty(clean, outs, pos))
                break

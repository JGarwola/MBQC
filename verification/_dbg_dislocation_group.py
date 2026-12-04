"""Dislocation-H forensics: is the target's logical coherent, and what is
the exact output operator?

Method: run the stim simulation of the test_dislocation_h harness, take
canonical_stabilizers() of the post-bulk-measurement state, and Gaussian-
eliminate away all support on measured qubits (their +-Z's are in the
group, so only X-support on measured qubits needs elimination). What is
left generates the stabilizer subgroup supported on the OUTPUT qubits.

  rank == n_out     -> output state is a product/stabilizer state: NO
                       coherent logical survives (measure-reprep).
  rank == n_out - 1 -> exactly one encoded qubit's coherence survives.

If coherent: the output-supported group for an X-input state = S(code) +
<image of Xbar_in>; for Z-input = S + <image of Zbar_in>. A generator in
one group but not the other IS the logical image — print its support to
learn the microscopically correct fused (wall-crossing) operator.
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

Y_D = 3
if "--nocross" in sys.argv:
    Y_D = 5
for a in sys.argv[1:]:
    if a.startswith("--yd="):
        Y_D = int(a.split("=")[1])


def analyze(G, pos, outputs, run_sim_fn, label="", n_show=3):
    """Rank + logical-image extraction for an arbitrary lattice/run."""
    out_set = set(outputs)
    n_q = max(G.nodes()) + 1
    print(f"[{label}] {len(outputs)} output qubits")
    # NOTE: the post-measurement output state is ALWAYS a pure stabilizer
    # state (full-rank group). The coherence criterion is INPUT-DEPENDENCE:
    # a measure-reprep channel gives sign-random but GF(2)-identical groups
    # for X- and Z-input; a coherent channel transports the input logical,
    # so each group contains an image operator absent from the other.
    groups = {}
    for inb in ("X", "Z"):
        sim = run_sim_fn(inb)
        sub, outs = output_group(sim, n_q, out_set)
        groups[inb] = (sub, outs)
    subX, outs = groups["X"]
    subZ, _ = groups["Z"]
    images = {}
    for a, b, tag in ((subX, subZ, "Xbar_in image"),
                      (subZ, subX, "Zbar_in image")):
        images[tag] = []
        for row in a:
            if not in_span(b, row):
                s = pretty(row, outs, pos)
                images[tag].append(s)
                print(f"[{label}] {tag}: {s}")
                if len(images[tag]) >= n_show:
                    break
        if not images[tag]:
            print(f"[{label}] {tag}: none (groups identical)")
    verdict = ("COHERENT (input-dependent output group)"
               if images.get("Xbar_in image") and images.get("Zbar_in image")
               else "DECOHERED (input-independent: measure-reprep class)")
    print(f"[{label}] => {verdict}")
    return groups, images


def output_group(sim, n_q, out_set):
    """Binary symplectic matrix [X|Z] of the stabilizer subgroup supported
    on out_set, via GF(2) elimination of measured-qubit support."""
    gens = sim.canonical_stabilizers()
    meas = [i for i in range(n_q) if i not in out_set]
    outs = sorted(out_set)
    Xb = np.zeros((len(gens), n_q), dtype=np.uint8)
    Zb = np.zeros((len(gens), n_q), dtype=np.uint8)
    for r, g in enumerate(gens):
        xs, zs = g.to_numpy()
        Xb[r], Zb[r] = xs.astype(np.uint8), zs.astype(np.uint8)
    # SANITY GUARD. Every non-output qubit is measured (or is a
    # never-touched |0> pad qubit), so it is Z-collapsed. No stabilizer of
    # the state can carry X-support there, since it would anticommute with
    # that qubit's +-Z stabilizer. Some stim builds (seen with stim 1.11)
    # violate this at RHG-lattice scale. canonical_stabilizers() then
    # returns an invalid generating set while peek_z still reports those
    # qubits deterministic. That silently decoheres every image and makes
    # the whole verification suite report false FAILs, so fail loudly.
    bad = Xb[:, meas].any(axis=1)
    if bad.any():
        import stim as _stim
        raise RuntimeError(
            f"canonical_stabilizers() returned {int(bad.sum())}/{len(gens)} "
            f"generators with X-support on measured (Z-collapsed) qubits — "
            f"an invalid (non-abelian) stabilizer group. Known cause: the "
            f"stim {_stim.__version__} wheelhouse build is broken at this "
            f"scale; fix with:\n  pip install --user --index-url "
            f"https://pypi.org/simple/ --upgrade 'stim>=1.13'")
    # 1. eliminate Z-support on measured qubits: multiply by the +-Z_i
    #    generators — equivalently just ZERO those columns (Z_i in group).
    Zb[:, meas] = 0
    # 2. eliminate X-support on measured qubits by row reduction over the
    #    measured columns.
    M = np.concatenate([Xb[:, meas], Xb[:, outs], Zb[:, outs]], axis=1)
    nm = len(meas)
    r = 0
    for c in range(nm):
        piv = None
        for rr in range(r, M.shape[0]):
            if M[rr, c]:
                piv = rr
                break
        if piv is None:
            continue
        M[[r, piv]] = M[[piv, r]]
        for rr in range(M.shape[0]):
            if rr != r and M[rr, c]:
                M[rr] ^= M[r]
        r += 1
    # rows r.. have zero X-support on measured qubits -> supported on outputs
    sub = M[r:, nm:]
    # drop zero rows, then independent count
    sub = sub[np.any(sub, axis=1)]
    return sub, outs  # rows = [X_out | Z_out]


def rank_gf2(A):
    A = A.copy()
    r = 0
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
        r += 1
    return r


def in_span(A, v):
    return rank_gf2(np.vstack([A, v])) == rank_gf2(A)


def pretty(row, outs, pos):
    n = len(outs)
    terms = []
    for i, q in enumerate(outs):
        x, z = row[i], row[n + i]
        if x or z:
            p = "Y" if (x and z) else ("X" if x else "Z")
            terms.append(f"{p}{tuple(pos[q])}")
    return " ".join(terms)


if __name__ == "__main__":
    G, meta, pos, outputs = build(Y_D)
    analyze(G, pos, outputs,
            lambda inb: run_sim(G, pos, outputs, inb, 1234)[0],
            label=f"y_d={Y_D}")

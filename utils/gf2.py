"""GF(2) linear algebra for correlation-surface solving.

Gaussian elimination over GF(2) (`solve_gf2`) plus the guarded minimum-weight
coset solver (`solve_gf2_coset_min_weight`) used to pick gauge-representative
correlation surfaces. Pure numpy; no lattice knowledge.

Both solvers are pure functions of their inputs, so their results are cached
on disk (``$MBQC_GF2_CACHE``, default ``~/.cache/mbqc_gf2``; ``off`` disables
it), keyed by a hash of the exact arrays they eliminate. The correlation
surfaces depend on the geometry and the bases but not on sigma_0, so every
chunk of a sweep after the first reuses them. The eliminations apply each
pivot to all rows at once, with the same pivot choice and row operations as
a row-by-row Gaussian elimination, so the results are identical to it.
"""

import hashlib
import os

import numpy as np


def _cache_path(tag, arrays):
    root = os.environ.get("MBQC_GF2_CACHE",
                          os.path.join(os.path.expanduser("~"), ".cache", "mbqc_gf2"))
    if root == "off":
        return None
    h = hashlib.blake2b(tag.encode(), digest_size=20)
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.shape}{a.dtype}".encode())
        h.update(a.data)
    return os.path.join(root, h.hexdigest() + ".npz")


def _load(path):
    if path is None:
        return None
    try:
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    except (OSError, ValueError, EOFError):
        return None


def _save(path, **arrays):
    if path is None:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    except OSError:
        pass


def _eliminate(M, ncols, is_one, add):
    """Row-reduce the first ``ncols`` columns of M in place. For each column
    the pivot is the first row at or below the current one where
    ``is_one`` holds; every other row where it holds gets ``add``-ed the
    pivot row. Returns the pivot columns."""
    rows = M.shape[0]
    r = 0
    piv_cols = []
    for c in range(ncols):
        if r == rows:
            break
        nz = np.flatnonzero(is_one(M[r:, c]))
        if nz.size == 0:
            continue
        p = r + nz[0]
        if p != r:
            M[[r, p]] = M[[p, r]]
        hit = np.flatnonzero(is_one(M[:, c]))
        hit = hit[hit != r]
        for k in range(0, hit.size, 2048):      # bounded temporaries
            h = hit[k:k + 2048]
            M[h] = add(M[h], M[r])
        piv_cols.append(c)
        r += 1
    return piv_cols


def solve_gf2(A, b):
    """Solve Ax = b mod 2 using Gaussian elimination. Returns x or None if no solution."""
    rows, cols = A.shape
    M = np.hstack([A, b.reshape(-1, 1)]).astype(np.uint8)
    path = _cache_path("solve_gf2", [M])
    hit = _load(path)
    if hit is not None:
        return hit["x"] if hit["ok"] else None
    piv_cols = _eliminate(M, cols, lambda v: v == 1, lambda a, p: (a + p) % 2)
    row_idx = len(piv_cols)
    if np.any(M[row_idx:, -1] == 1):
        _save(path, ok=np.array(False), x=np.zeros(0, dtype=np.uint8))
        return None
    x = np.zeros(cols, dtype=np.uint8)
    for i in range(row_idx):
        col = np.argmax(M[i, :-1])
        x[col] = M[i, -1]
    _save(path, ok=np.array(True), x=x)
    return x

def solve_gf2_coset_min_weight(A_kc, U_kc, t_kc, U_full, target_full):
    """Solve [A|U][x;c] = t over GF(2), then greedily minimise the weight
    of the readout representative ``target_full + U_full @ c`` over the
    valid-c coset (the freedom = null vectors supported on free U columns).

    A heavy representative is logically valid but each extra output cell
    is an uncorrected readout noise site, so weight matters at p>0: the
    first solution Gaussian elimination happens to return can carry tens
    of extra cells and swamp the readout with O(w·p) error.

    Returns (x, rep_full) or (None, None) when the system is insoluble.
    """
    rows, na = A_kc.shape
    nu = U_kc.shape[1]
    M = np.hstack([A_kc, U_kc, t_kc.reshape(-1, 1)]).astype(np.uint8)
    path = _cache_path("solve_gf2_coset_min_weight",
                       [M, np.asarray(U_full), np.asarray(target_full), np.array([na, nu])])
    hit = _load(path)
    if hit is not None:
        if not hit["ok"]:
            return None, None
        return (hit["x"] if hit["x_ok"] else None), hit["rep"]
    piv_cols = _eliminate(M, na + nu, lambda v: v != 0, lambda a, p: a ^ p)
    r = len(piv_cols)
    if np.any(M[r:, -1] != 0):
        _save(path, ok=np.array(False), x=np.zeros(0), rep=np.zeros(0))
        return None, None
    sol = np.zeros(na + nu, dtype=np.uint8)
    for k, cidx in enumerate(piv_cols):
        sol[cidx] = M[k, -1]
    c_vec = sol[na:]
    # Null-space directions that move c (free U columns; free A columns
    # leave c unchanged and cannot alter the representative).
    piv_set = set(piv_cols)
    null_cs = []
    for f in range(na, na + nu):
        if f in piv_set:
            continue
        nc = np.zeros(nu, dtype=np.uint8)
        nc[f - na] = 1
        for k, cidx in enumerate(piv_cols):
            if cidx >= na and M[k, f]:
                nc[cidx - na] ^= 1
        null_cs.append(nc)
    rep = (target_full + U_full @ c_vec) % 2
    improved = True
    while improved:
        improved = False
        for nc in null_cs:
            cand = (rep + U_full @ nc) % 2
            if cand.sum() < rep.sum():
                rep, c_vec = cand, (c_vec + nc) % 2
                improved = True
    # Re-solve x for the final representative (guaranteed consistent).
    x = solve_gf2(A_kc, (t_kc + U_kc @ c_vec) % 2)
    _save(path, ok=np.array(True), x_ok=np.array(x is not None),
          x=x if x is not None else np.zeros(0), rep=rep)
    return x, rep

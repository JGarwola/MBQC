"""15-to-1 magic state distillation ([[15,1,3]] quantum Reed-Muller,
Bravyi-Kitaev) — exact analysis for the injected-|A> pipeline.

Model: each injected |A_i> (magic_injection.py) is Pauli-TWIRLED to a
perfect |A> with an independent Z error at rate p (twirling makes the
injection error exactly this classical channel). The protocol consumes
15 of them via transversal-T on the [[15,1,3]] code; the 4 X-type
stabilizer measurements detect Z errors; postselect on trivial syndrome;
an accepted output carries a logical error iff the Z-error pattern lies
in the nontrivial logical coset.

This is EXACT (enumeration over all 2^15 patterns), not Monte Carlo:
    p_out = P[pattern accepted & logical] / P[accepted]
with the leading order the textbook 35 p^3.

Code construction (coordinates = nonzero v in F_2^4):
    X-stabilizers  (4): indicator vectors {v : v_i = 1}
    Z-stabilizers (10): the EVEN-WEIGHT subspace of ker(H_X) — this is
        the standard [[15,1,3]] Z-stabilizer group (computed by linear
        algebra rather than hand-picked monomials)
    logical Z: all-ones (odd weight; min-weight representative 3)
So among accepted patterns (trivial X-syndrome): harmless <=> even
parity, logical error <=> odd parity.
Self-checks: stabilizer commutation, ranks (k=1), all-even HZ + odd LZ,
and the weight-3 logical count = 35.
"""
import itertools
import numpy as np

# ── build the [[15,1,3]] code ────────────────────────────────────────────────
pts = [v for v in itertools.product((0, 1), repeat=4) if any(v)]   # 15
n = len(pts)

HX = np.array([[v[i] for v in pts] for i in range(4)], dtype=np.uint8)
LZ = np.ones(n, dtype=np.uint8)                                     # logical Z


def rank_gf2(A):
    A = A.copy() % 2
    r = 0
    for c in range(A.shape[1]):
        piv = next((i for i in range(r, A.shape[0]) if A[i, c]), None)
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(A.shape[0]):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r


def kernel_gf2(A):
    """Basis of {v : A v = 0} over GF(2)."""
    A = A.copy() % 2
    m, nn = A.shape
    aug = np.vstack([A, np.eye(nn, dtype=np.uint8)])
    # column-reduce: operate on columns of A while tracking with identity
    r = 0
    for row in range(m):
        piv = next((c for c in range(r, nn) if aug[row, c]), None)
        if piv is None:
            continue
        aug[:, [r, piv]] = aug[:, [piv, r]]
        for c in range(nn):
            if c != r and aug[row, c]:
                aug[:, c] ^= aug[:, r]
        r += 1
    return [aug[m:, c] for c in range(r, nn)]


ker = kernel_gf2(HX)                                    # 11-dim
assert len(ker) == n - rank_gf2(HX) == 11
# HZ = even-weight subspace of ker(HX): pick an odd-weight kernel vector
# (exists: LZ) and add it to every other odd-weight basis vector.
odd = [v for v in ker if v.sum() % 2 == 1]
even = [v for v in ker if v.sum() % 2 == 0]
assert odd, "parity functional must be nonzero on ker(HX)"
HZ = np.array(even + [v ^ odd[0] for v in odd[1:]], dtype=np.uint8)

# self-checks
assert HZ.shape[0] == 10 and rank_gf2(HZ) == 10
assert not ((HX @ HZ.T) % 2).any(), "X and Z stabilizers must commute"
assert not (HZ.sum(axis=1) % 2).any(), "Z stabilizers all even weight"
assert not (HX @ LZ % 2).any(), "logical Z commutes with X stabilizers"
assert LZ.sum() % 2 == 1, "logical Z odd weight"
assert rank_gf2(np.vstack([HZ, LZ])) == 11, \
    "logical Z independent of Z stabilizers"
assert rank_gf2(HX) + rank_gf2(HZ) == n - 1, "k = 1"

# ── exact distillation map ───────────────────────────────────────────────────
# enumerate all 2^15 Z-error patterns once; classify:
#   accepted    <=> HX @ e == 0
#   logical err <=> accepted and e not in rowspan(HZ)
#                (equivalently: parity(e) == 1 among accepted, since
#                 rowspan(HZ) + LZ partitions ker(HX) and all HZ rows
#                 have even weight while LZ has odd weight)
E = np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.uint8)
w = E.sum(axis=1).astype(np.int64)
accept = ~((E @ HX.T) % 2).any(axis=1)
logical = accept & (w % 2 == 1)

n_acc_w = np.bincount(w[accept], minlength=n + 1).astype(float)
n_log_w = np.bincount(w[logical], minlength=n + 1).astype(float)
assert n_log_w[3] == 35, "textbook count: 35 weight-3 undetected logicals"
print("self-checks OK: [[15,1,3]] structure, 35 weight-3 logicals\n")


def distill(p):
    """(p_accept, p_out) for iid input Z-error rate p — exact."""
    pw = np.array([p ** k * (1 - p) ** (n - k) for k in range(n + 1)])
    p_acc = float(n_acc_w @ pw)
    p_log = float(n_log_w @ pw)
    return p_acc, p_log / p_acc


if __name__ == "__main__":
    print(f"{'p_in':>8} | {'p_accept':>9} | {'p_out (exact)':>13} | "
          f"{'35 p^3':>9} | ratio")
    for p in (0.20, 0.10, 0.05, 0.02, 0.01, 0.005, 0.001):
        p_acc, p_out = distill(p)
        approx = 35 * p ** 3
        print(f"{p:8.3f} | {p_acc:9.4f} | {p_out:13.3e} | "
              f"{approx:9.3e} | {p_out / approx:5.3f}")

    # iterated rounds from a realistic injected-|A> error rate
    print("\nIterated distillation (p_in = 5% injected magic state):")
    p = 0.05
    for rnd in range(1, 4):
        p_acc, p = distill(p)
        print(f"  round {rnd}: p_accept = {p_acc:.4f},  "
              f"p_out = {p:.3e}  (15^{rnd} = {15 ** rnd} raw states/output)")
    print("\nBelow-threshold suppression is cubic per round: "
          "p -> 35 p^3 (threshold p* = 1/sqrt(35) ~ 0.169).")

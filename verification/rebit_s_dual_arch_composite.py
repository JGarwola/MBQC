"""Dualized rebit S composite, arch-closure variant (stim, p=0).

The computational rebit j is PRIMAL and the I/R rebit is DUAL. The
F-target dislocation-H applies the half-cell shift to BOTH I/R dual
tubes and closes the two converted primal lines into each other with the
bulk arch (pair annihilation). This is the rebit-S analog of
`Hadamard_dislocation_bothstrands(closure="arch")`.

The F-target arch H on its own is checked by `_dbg_hbs_arch_ftarget.py`
(d∈{6,9}). It walks back to the HOME columns, which the single-strand
F-H cannot do. In the arch geometry no I/O-terminated converted partner
exists for the X-type chain to condense on.

Differences from the displaced-fresh-pair form of the dualized
composite (single-strand F-H, fresh pair left displaced):
  - dual cut y_L = yhi'+1 = 4.5 (beyond BOTH I/R holes), z_c = 3.5;
  - H template: both F tubes (2.5,1.5),(2.5,3.5) convert; primal legs
    (3,2)/(3,4) closed by the bridge row at z_c+2.5; fresh F pair
    X-separated at ymid'=2.5 ((2.5,2.5)/(3.5,2.5)), creation bridge
    (3,2.5) piercing the loop; two-stage walk-back at z_move = z_c+3
    returns the I/R rebit to BOTH home columns -- NO anchor move;
  - braid#2' is therefore the exact N/S mirror of braid#1', winding the
    SAME home hole (2.5,1.5) above the H (out west at y=2, rise at
    (2,2), south step, back east at y=1, climb home).

Expected det patterns: identical in structure to the displaced-fresh
composite (the gate core is the same braid--F-H--braid), with the
a-side payload now living on the HOME posts (2,1),(2,3) of the
displaced readout plane:
  img(Za) = Xbar_j(ring@A) (x) Xbar_a(home chain) : det {ZX,ZZ}
      (the S-coupling ZZ det, the dual CZ-fingerprint);
  img(Xa) = Xbar_j (x) Zbar_a(home ring)          : det {XX,XZ};
  Xbar_j -> Xbar_j (J_Xring@B det {XX,ZX});
  Zbar_j -> YY-class (J_Zchain must NOT det as the control's {XZ,ZZ}).
Controls "nobraid"/"unlinked": exact F-H_a (x) Id_j patterns.

Run:  python3 verification/rebit_s_dual_arch_composite.py [nobraid unlinked s]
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
import stim
from utils.dislocation_lattice import build_dislocation_lattice_hcut
from _dbg_dislocation_group import output_group, in_span, pretty
from _dbg_extract_image import intersection, greedy_min_weight

S1, S2, ZT = 12, 6, 12
Y_L, Z_C, W = 4.5, 3.5, 1               # cut beyond BOTH I/R holes
X_SLAB = (0.5, 5.5)
X_SPLIT = 6.25          # input-plane ownership: q_a west, q_j east
Z_MOVE = Z_C + 3        # 6.5: two-stage walk-back layer

# ── q_a: the I/R rebit (F) + the BOTH-STRANDS ARCH F-H (pre coords) ─────────
# (the _dbg_hbs_arch_ftarget dual template at z_c=3.5: converting pair,
# primal legs, closing bridge, X-separated fresh pair + piercing creation
# bridge, slides, home columns)
H_TUBES = [
    (2.5, 1.5, 0, Z_C), (2.5, 3.5, 0, Z_C),          # BOTH F tubes convert
    (2.5, 1.5, Z_MOVE, ZT), (2.5, 3.5, Z_MOVE, ZT),  # home columns
    (3, 2, Z_C + 1, Z_C + 2),                        # primal leg (lower)
    (3, 4, Z_C + 1, Z_C + 2),                        # primal leg (upper)
    (3, 2.5, Z_C + 2.5, Z_C + 2.5),                  # closing bridge
    (3, 3.5, Z_C + 2.5, Z_C + 2.5),                  #   (pair annihilation)
    (2.5, 2.5, Z_C + 1, Z_MOVE),                     # fresh A (west)
    (3.5, 2.5, Z_C + 1, Z_MOVE),                     # fresh B (east)
    (3, 2.5, Z_C + 1, Z_C + 1),                      # creation bridge
                                                     #   (pierces the loop)
    (2.5, 2, Z_MOVE, Z_MOVE),                        # slide A south
    (3.5, 3, Z_MOVE, Z_MOVE),                        # slide B north
    (3, 3.5, Z_MOVE, Z_MOVE),                        # slide B west
]

# ── q_j: the computational rebit (V), STANDARD positions (9,2),(9,4) ────────
QJ_B = [(9, 4, 0, ZT)]

# braid#1' (below cut, winds q_a's lower hole (2.5,1.5)): south step,
# out west at y=1, rise at (2,1), step north, back east at y=2.
BRAID1 = [
    (9, 2, 0, 0.5),
    (9, 1.5, 1, 1),
    (8.5, 1, 1, 1), (7.5, 1, 1, 1), (6.5, 1, 1, 1), (5.5, 1, 1, 1),
    (4.5, 1, 1, 1), (3.5, 1, 1, 1), (2.5, 1, 1, 1),
    (2, 1, 1.5, 2.5),
    (2, 1.5, 3, 3),
    (2.5, 2, 3, 3), (3.5, 2, 3, 3), (4.5, 2, 3, 3),
    (5.5, 2, 3, 3), (6.5, 2, 3, 3), (7.5, 2, 3, 3), (8.5, 2, 3, 3),
]
QJ_MID = [(9, 2, 3.5, 6.5)]
# braid#2' (above the walk-back, winds the SAME home hole (2.5,1.5)):
# the exact N/S mirror of braid#1' -- out west at y=2, rise at (2,2),
# step south, back east at y=1, climb home to (9,2).
BRAID2 = [
    (8.5, 2, 7, 7), (7.5, 2, 7, 7), (6.5, 2, 7, 7), (5.5, 2, 7, 7),
    (4.5, 2, 7, 7), (3.5, 2, 7, 7), (2.5, 2, 7, 7),
    (2, 2, 7.5, 8.5),
    (2, 1.5, 9, 9),
    (2.5, 1, 9, 9), (3.5, 1, 9, 9), (4.5, 1, 9, 9), (5.5, 1, 9, 9),
    (6.5, 1, 9, 9), (7.5, 1, 9, 9), (8.5, 1, 9, 9),
    (9, 1, 9.5, 9.5),
    (9, 1.5, 10, 10),
]
QJ_TOP = [(9, 2, 10.5, ZT)]

# unlinked variants: same shapes with the return runs shifted south to
# wind nothing (identical to the displaced-fresh composite's controls)
BRAID1_UNL = [
    (9, 2, 0, 0.5),
    (9, 1.5, 1, 1),
    (8.5, 1, 1, 1), (7.5, 1, 1, 1), (6.5, 1, 1, 1), (5.5, 1, 1, 1),
    (4.5, 1, 1, 1), (3.5, 1, 1, 1), (2.5, 1, 1, 1),
    (2, 1, 1.5, 2.5),
    (2, 0.5, 3, 3),
    (2.5, 0, 3, 3), (3.5, 0, 3, 3), (4.5, 0, 3, 3),
    (5.5, 0, 3, 3), (6.5, 0, 3, 3), (7.5, 0, 3, 3), (8.5, 0, 3, 3),
]
QJ_MID_UNL = [(9, 0, 3.5, 6.5)]
BRAID2_UNL = [
    (8.5, 0, 7, 7), (7.5, 0, 7, 7), (6.5, 0, 7, 7), (5.5, 0, 7, 7),
    (4.5, 0, 7, 7), (3.5, 0, 7, 7),
    (3, 0, 7.5, 8.5),
    (3, 0.5, 9, 9),
    (3.5, 1, 9, 9), (4.5, 1, 9, 9), (5.5, 1, 9, 9),
    (6.5, 1, 9, 9), (7.5, 1, 9, 9), (8.5, 1, 9, 9),
    (9, 1, 9.5, 9.5),
    (9, 1.5, 10, 10),
]

GEOMS = {
    "s": H_TUBES + QJ_B + BRAID1 + QJ_MID + BRAID2 + QJ_TOP,
    "unlinked": H_TUBES + QJ_B + BRAID1_UNL + QJ_MID_UNL + BRAID2_UNL
                + QJ_TOP,
    "nobraid": H_TUBES + QJ_B + [(9, 2, 0, ZT)],
}

# ── membership truth table ──────────────────────────────────────────────
# a-side: HOME posts (2,1),(2,3) on the displaced plane z=11.5 (post =
# pre - (1/2,1/2) for f>0); j-side: undisplaced z=12.
ZA, ZJ = 11.5, 12.0
CANDS = {
    "A_Xff (chain)":  [((2, 1.5, ZA), "X"), ((2, 2, ZA), "X"),
                       ((2, 2.5, ZA), "X")],
    "A_Zff ring@lo":  [((2, 0.5, ZA), "Z"), ((2, 1.5, ZA), "Z"),
                       ((1.5, 1, ZA), "Z"), ((2.5, 1, ZA), "Z")],
    "A_Zff ring@hi":  [((2, 2.5, ZA), "Z"), ((2, 3.5, ZA), "Z"),
                       ((1.5, 3, ZA), "Z"), ((2.5, 3, ZA), "Z")],
    "J_Xring@B":      [((9, 3.5, ZJ), "X"), ((9, 4.5, ZJ), "X"),
                       ((8.5, 4, ZJ), "X"), ((9.5, 4, ZJ), "X")],
    "J_Xring@A":      [((9, 1.5, ZJ), "X"), ((9, 2.5, ZJ), "X"),
                       ((8.5, 2, ZJ), "X"), ((9.5, 2, ZJ), "X")],
    "J_Zchain":       [((9, 2.5, ZJ), "Z"), ((9, 3.5, ZJ), "Z")],
}
CANDS["img(Za)@B"] = CANDS["J_Xring@B"] + CANDS["A_Xff (chain)"]
CANDS["img(Za)@A"] = CANDS["J_Xring@A"] + CANDS["A_Xff (chain)"]
CANDS["img(Xa)@lo"] = CANDS["J_Xring@B"] + CANDS["A_Zff ring@lo"]
CANDS["img(Xa)@hi"] = CANDS["J_Xring@B"] + CANDS["A_Zff ring@hi"]
RING_PAIRS = [("A_Zff ring@lo", "img(Xa)@lo"),
              ("A_Zff ring@hi", "img(Xa)@hi")]
ZA_VARIANTS = ["img(Za)@A", "img(Za)@B"]

_CTRL = {
    "A_Xff (chain)":    {("Z", "X"), ("Z", "Z")},
    "A_Zff":            {("X", "X"), ("X", "Z")},  # ring variant pair
    "J_Xring@B":    {("X", "X"), ("Z", "X")},
    "J_Zchain":         {("X", "Z"), ("Z", "Z")},
    "img(Za)":          {("Z", "X")},              # needs BOTH prepared
    "img(Xa)":          {("X", "X")},              # ring variant pair
}
_S = {
    # ARCH difference vs the displaced composite. braid#2' is the N/S
    # MIRROR of braid#1' (opposite winding sense, which is irrelevant for
    # the Z2 braid CNOT). With it ring@A ~ ring@B for q_j, so BOTH
    # img(Za) variants match. The bare a-side chain is then the product
    # img(Za) * J_ring@A and must det in exactly
    # {ZX,ZZ} ∩ {XX,ZX} = {(Z,X)}.
    "A_Xff (chain)":    {("Z", "X")},
    "A_Zff":            {("X", "X")},
    "J_Xring@B":    {("X", "X"), ("Z", "X")},
    "J_Zchain":         None,                      # any pattern EXCEPT the
                                                   # control's {XZ,ZZ}
    "img(Za)":          {("Z", "X"), ("Z", "Z")},  # <- the S coupling: the
    "img(Xa)":          {("X", "X"), ("X", "Z")},  #    ZZ/XZ dets are not
                                                   #    in the controls
}
EXPECT_PATS = {"s": _S, "unlinked": _CTRL, "nobraid": _CTRL}


def run_sim(G, pos, outputs, b_a, b_j, seed):
    out_set = set(outputs)
    n_q = max(G.nodes()) + 1
    sim = stim.TableauSimulator(seed=seed)
    sim.h(*range(n_q))
    for u, v in G.edges():
        sim.cz(u, v)
    order = sorted((n for n in G.nodes() if n not in out_set),
                   key=lambda n: (pos[n][2],
                                  0 if G.nodes[n]["kind"] == "dual" else 1))
    for node in order:
        if np.isclose(pos[node][2], 0):
            basis = b_a if pos[node][0] <= X_SPLIT else b_j
        else:
            basis = "X"
        if basis == "X":
            sim.h(node)
        sim.measure(node)
    return sim


def groups_for(geom, seed=1234):
    G, meta = build_dislocation_lattice_hcut(
        S1, S2, ZT, y_L=Y_L, z_c=Z_C, w=W, tube_columns=GEOMS[geom],
        core_mode="keep-stretched", x_slab=X_SLAB, return_meta=True)
    pre = {n: d["pre"] for n, d in G.nodes(data=True)}
    pos = {n: d["pos"] for n, d in G.nodes(data=True)}
    outputs = [n for n in G.nodes() if np.isclose(pre[n][2], ZT)]
    out_set = set(outputs)
    n_q = max(G.nodes()) + 1
    grp = {}
    for b_a in ("X", "Z"):
        for b_j in ("X", "Z"):
            sub, _ = output_group(
                run_sim(G, pos, outputs, b_a, b_j, seed), n_q, out_set)
            grp[(b_a, b_j)] = sub
    return G, pos, sorted(out_set), grp


def classify(g, outs, pos):
    n = len(outs)
    nx_, nz = int(g[:n].sum()), int(g[n:].sum())
    typ = "X" if nz == 0 else "Z" if nx_ == 0 else "M"
    xs = [pos[o][0] for k, o in enumerate(outs) if g[k] or g[n + k]]
    west = any(x < 6 for x in xs)
    east = any(x >= 6 for x in xs)
    supp = "joint" if (west and east) else ("a" if west else "j")
    return typ, supp


def _vec(outs, pos, spec):
    pos2id = {tuple(round(float(c), 4) for c in p): n for n, p in pos.items()}
    idx = {q: i for i, q in enumerate(outs)}
    n_out = len(outs)
    v = np.zeros(2 * n_out, dtype=np.uint8)
    for xyz, pauli in spec:
        n = pos2id.get(tuple(round(float(c), 4) for c in xyz))
        if n is None or n not in idx:
            return None
        if pauli in ("X", "Y"):
            v[idx[n]] ^= 1
        if pauli in ("Z", "Y"):
            v[n_out + idx[n]] ^= 1
    return v


def extract_scan(grp_a, grp_b, outs, pos, tag, nmax=2):
    inter = intersection(grp_a, grp_b)
    seen = grp_b
    shown = 0
    for row in grp_a:
        if in_span(seen, row):
            continue
        g = greedy_min_weight(row, inter)
        typ, supp = classify(g, outs, pos)
        print(f"  {tag} image (w{int(g.sum())}, {typ}/{supp}): "
              f"{pretty(g, outs, pos)}")
        seen = np.vstack([seen, row])
        shown += 1
        if shown >= nmax:
            break
    if shown == 0:
        print(f"  {tag} image: NONE")


def main(picks):
    all_ok = True
    for geom in picks:
        print(f"\n======== geometry: {geom} ========", flush=True)
        G, pos, outs, grp = groups_for(geom)
        print(f"{G.number_of_nodes()} nodes, {len(outs)} outputs")
        exp = EXPECT_PATS[geom]
        ok = True
        ctrl_zj = _CTRL["J_Zchain"]
        pats = {}
        for cname, spec in CANDS.items():
            v = _vec(outs, pos, spec)
            pats[cname] = None if v is None else \
                {cfg for cfg, sub in grp.items() if in_span(sub, v)}
        for cname in ("A_Xff (chain)", "J_Xring@B", "J_Zchain"):
            pat = pats[cname]
            want = exp[cname]
            if pat is None:
                print(f"  cand {cname:18s} SKIP (support missing)")
                ok = False
                continue
            if want is None:
                good = pat != ctrl_zj
                verdict = ("ok (Zj rotated away from Z)" if good
                           else "FAIL (Zj -> Zj: no S action)")
            else:
                good = pat == want
                verdict = "match" if good else f"MISMATCH (expect " \
                    f"{sorted(want)})"
            ok &= good
            print(f"  cand {cname:18s} det in {sorted(pat)}  -> {verdict}")
        za_ok = False
        for cname in ZA_VARIANTS:
            pat = pats[cname]
            hit = pat == exp["img(Za)"]
            za_ok |= hit
            print(f"  cand {cname:18s} det in "
                  f"{sorted(pat) if pat is not None else 'SKIP'}"
                  f"{'  -> variant match' if hit else ''}")
        if not za_ok:
            print(f"  img(Za): NO variant matches (expect "
                  f"{sorted(exp['img(Za)'])})")
        ok &= za_ok
        pair_ok = False
        for ring, joint in RING_PAIRS:
            pr, pj = pats[ring], pats[joint]
            hit = (pr == exp["A_Zff"] and pj == exp["img(Xa)"])
            pair_ok |= hit
            print(f"  cand {ring:18s} det in "
                  f"{sorted(pr) if pr is not None else 'SKIP'};"
                  f"  {joint} det in "
                  f"{sorted(pj) if pj is not None else 'SKIP'}"
                  f"{'  -> variant match' if hit else ''}")
        if not pair_ok:
            print(f"  A_Zff/img(Xa): NO ring variant matches "
                  f"(expect ring {sorted(exp['A_Zff'])}, "
                  f"joint {sorted(exp['img(Xa)'])})")
        ok &= pair_ok
        extract_scan(grp[("X", "X")], grp[("X", "Z")], outs, pos, "Xbar_j")
        extract_scan(grp[("X", "Z")], grp[("X", "X")], outs, pos, "Zbar_j")
        print(f"  => geometry '{geom}': {'PASS' if ok else 'FAIL'}")
        all_ok &= ok
    print("\nALL PASS" if all_ok else "\nFAILURES PRESENT")
    return all_ok


if __name__ == "__main__":
    main(sys.argv[1:] or ["nobraid", "unlinked", "s"])

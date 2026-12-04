"""Membership truth table of the dual rebit S (arch closure), driven by the emitter.

Same test as rebit_s_dual_arch_composite.py, which hardcodes the verified
(12, 6) tube list: the input plane is measured in (b_a, b_j) in {X, Z}^2,
every other qubit in X except the output plane, and we ask which candidate
output operators the resulting output state fixes in each input
configuration. Here the lattice is the pipeline's own graph of the model
(`S_rebit_dual(closure="arch")`, any settings), the candidates are written
in pre (material) coordinates from the model's hole positions, so they hold
for any dy and padding, and the simulation keeps only a sliding window of
layers plus the output plane (diagnostics/ft/choi.py), so it scales to
d = 12.

Expected patterns (as in rebit_s_dual_arch_composite.py):
  img(Za) = Xbar_j(ring@A or @B) (x) Xbar_a(home chain) : det {ZX, ZZ}
  img(Xa) = Xbar_j (x) Zbar_a(home ring)               : det {XX, XZ}
  Xbar_j -> Xbar_j (ring@B det {XX, ZX}); Zbar_j -> YY class (its chain
  must NOT det as the control's {XZ, ZZ}).
  The no-braid control (j straight) shows the F-target H (x) Id_j patterns.

Usage: python verification/rebit_s_ft_composite.py [--template] [--d 6 9 12] [--geom s nobraid]
"""
import argparse
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "diagnostics" / "ft"))
sys.modules.setdefault("quimb", types.ModuleType("quimb"))

import numpy as np  # noqa: E402
import stim  # noqa: E402

from s_clearance import check, ft_model, template_model  # noqa: E402
from utils.build_3d_circuit import generate_RHG_graph_with_MBQC_circuit  # noqa: E402

CTRL = {"A_Xff (chain)": {("Z", "X"), ("Z", "Z")},
        "A_Zff": {("X", "X"), ("X", "Z")},
        "J_Xring@B": {("X", "X"), ("Z", "X")},
        "J_Zchain": {("X", "Z"), ("Z", "Z")},
        "img(Za)": {("Z", "X")},
        "img(Xa)": {("X", "X")}}
S = {"A_Xff (chain)": {("Z", "X")},          # = img(Za) * J_ring@A
     "A_Zff": {("X", "X")},
     "J_Xring@B": {("X", "X"), ("Z", "X")},
     "J_Zchain": None,                       # anything but the control's
     "img(Za)": {("Z", "X"), ("Z", "Z")},    # the S coupling
     "img(Xa)": {("X", "X"), ("X", "Z")}}
EXPECT = {"s": S, "nobraid": CTRL}


def candidates(sr):
    xa, xj, ylo, yhi = sr["x_a"], sr["x_j"], sr["ylo"], sr["yhi"]
    fa = xa - 0.5                                   # I/R home F column
    ring = lambda x, y, p: [((x, y - 0.5), p), ((x, y + 0.5), p), ((x - 0.5, y), p), ((x + 0.5, y), p)]
    C = {"A_Xff (chain)": [((fa, ylo + 0.5 * k), "X") for k in range(int(2 * (yhi - ylo)) - 1)],
         "A_Zff ring@lo": ring(fa, ylo - 0.5, "Z"),
         "A_Zff ring@hi": ring(fa, yhi - 0.5, "Z"),
         "J_Xring@B": ring(xj, yhi, "X"),
         "J_Xring@A": ring(xj, ylo, "X"),
         "J_Zchain": [((xj, y + 0.5), "Z") for y in range(int(ylo), int(yhi))]}
    C["img(Za)@B"] = C["J_Xring@B"] + C["A_Xff (chain)"]
    C["img(Za)@A"] = C["J_Xring@A"] + C["A_Xff (chain)"]
    C["img(Xa)@lo"] = C["J_Xring@B"] + C["A_Zff ring@lo"]
    C["img(Xa)@hi"] = C["J_Xring@B"] + C["A_Zff ring@hi"]
    return C


def simulate(G, outs, b_a, b_j, split, seed=1):
    """Sliding-window Stim run: inputs measured in (b_a, b_j) west/east of
    split, the bulk in X, the outputs left open. Returns the simulator and
    the node -> qubit map of the outputs."""
    pos = {n: d["pos"] for n, d in G.nodes(data=True)}
    keep = set(outs)
    sim = stim.TableauSimulator(seed=seed)
    slot, free, n_slots, created = {}, [], 0, set()
    by_z = {}
    for n, p in pos.items():
        by_z.setdefault(p[2], []).append(n)
    pending = []
    for z in sorted(by_z):
        for n in by_z[z]:
            if free:
                q = free.pop()
            else:
                q, n_slots = n_slots, n_slots + 1
            slot[n] = q
            sim.h(q)
            for u in G.neighbors(n):
                if u in created:
                    sim.cz(slot[u], q)
            created.add(n)
        pending += [n for n in by_z[z] if n not in keep]
        ready = [n for n in pending if all(u in created for u in G.neighbors(n))]
        rs = set(ready)
        pending = [n for n in pending if n not in rs]
        for v in ready:
            q = slot[v]
            b = (b_a if pos[v][0] <= split else b_j) if abs(pos[v][2]) < 1e-9 else "X"
            if b == "X":
                sim.h(q)
            sim.measure(q)
            sim.reset(q)
            free.append(q)
    assert not pending
    return sim, n_slots, {n: slot[n] for n in outs}


def run(m, geom):
    sr = m._s_rebit
    s1, s2, s3 = m.s1, m.s2, m.layer
    G = generate_RHG_graph_with_MBQC_circuit(s1, s2, m.N, m)
    outs = [n for n, d in G.nodes(data=True) if abs(d["pre"][2] - s3) < 1e-9]
    pre2n = {(round(G.nodes[n]["pre"][0], 4), round(G.nodes[n]["pre"][1], 4)): n for n in outs}
    C = candidates(sr)
    split = (sr["x_a"] + sr["x_j"]) / 2
    pats = {k: set() for k in C}
    missing = [k for k, spec in C.items() if any((round(x, 4), round(y, 4)) not in pre2n
                                                  for (x, y), _ in spec)]
    for b_a in "XZ":
        for b_j in "XZ":
            sim, n_q, q_of = simulate(G, outs, b_a, b_j, split)
            for k, spec in C.items():
                if k in missing:
                    continue
                P = stim.PauliString(n_q)
                for (x, y), p in spec:
                    q = q_of[pre2n[(round(x, 4), round(y, 4))]]
                    assert not P[q], "candidate supports overlap"
                    P[q] = p
                if abs(sim.peek_observable_expectation(P)) == 1:
                    pats[k].add((b_a, b_j))
    exp = EXPECT[geom]
    ok = not missing
    lines = [f"  {G.number_of_nodes()} nodes, {len(outs)} outputs"
             + (f", MISSING supports {missing}" if missing else "")]
    for k in ("A_Xff (chain)", "J_Xring@B", "J_Zchain"):
        want = exp[k]
        good = pats[k] != CTRL["J_Zchain"] if want is None else pats[k] == want
        ok &= good
        lines.append(f"  {k:16s} det in {sorted(pats[k])} -> {'ok' if good else 'MISMATCH, want ' + str(sorted(want or []))}")
    za = [k for k in ("img(Za)@A", "img(Za)@B") if pats[k] == exp["img(Za)"]]
    xa = [r for r in ("lo", "hi") if pats[f"A_Zff ring@{r}"] == exp["A_Zff"] and pats[f"img(Xa)@{r}"] == exp["img(Xa)"]]
    ok &= bool(za) and bool(xa)
    lines.append(f"  img(Za): @A {sorted(pats['img(Za)@A'])} @B {sorted(pats['img(Za)@B'])} -> {'ok ' + str(za) if za else 'MISMATCH'}")
    lines.append(f"  img(Xa): ring@lo {sorted(pats['A_Zff ring@lo'])}/{sorted(pats['img(Xa)@lo'])} "
                 f"ring@hi {sorted(pats['A_Zff ring@hi'])}/{sorted(pats['img(Xa)@hi'])} -> {'ok ' + str(xa) if xa else 'MISMATCH'}")
    return ok, lines


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", action="store_true", help="the (12, 6) template (sanity check)")
    ap.add_argument("--d", type=int, nargs="+", default=[6])
    ap.add_argument("--geom", nargs="+", default=["s", "nobraid"], choices=["s", "nobraid"])
    ap.add_argument("--allow-bad-geometry", action="store_true")
    a = ap.parse_args()
    all_ok = True
    for d in ([None] if a.template else a.d):
        for geom in a.geom:
            m = template_model(geom == "s") if d is None else ft_model(d, braids=geom == "s")
            if d is not None and geom == "s" and not a.allow_bad_geometry:
                fails = check(m)[1]
                if fails:
                    sys.exit(f"d={d}: geometry fails s_clearance.py, not running: {fails}")
            ok, lines = run(m, geom)
            all_ok &= ok
            print(f"{'template' if d is None else f'd={d}'} {geom} ({m.s1}x{m.s2}x{m.layer}): "
                  f"{'PASS' if ok else 'FAIL'}", flush=True)
            print("\n".join(lines), flush=True)
    print("ALL PASS" if all_ok else "FAILURES PRESENT")
    sys.exit(0 if all_ok else 1)

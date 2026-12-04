"""State injection into a logical defect qubit (paper App. A.1, Fig. 12).

Mechanism: the defect pair's Z-measurement lines are shrunk on the
initial plane to a single PUNCTUAL qubit q* — a U-shaped defect (the two
tube columns joined by a bottom connector at z=0) with a one-qubit gap.
Before q* is measured the state is a BELL PAIR between q* and the
encoded logical:  X_{q*} (x) Xbar  and  Z_{q*} (x) Zbar  are stabilizers.
Measuring q* in basis B teleports the COMPLEX CONJUGATE of the outcome
eigenstate into the logical (Bell algebra of the XX/ZZ pair: Y_{q*}Ybar
= -1, folded as a fixed frame Zbar on the Ybar readout in pipeline.py):
    X -> |+/->,   Y -> |Y> up to the fixed sign (Eq.-32 S-gate resource),
    Z -> |0/1>,   (X-Y)/sqrt2 -> |A> (the magic state: the +1 eigenstate
                   is |A*>, whose conjugate teleports in; non-Clifford, so
                   not stim-checkable — implied by channel linearity once
                   the Pauli group checks pass).
The injection is NOT topologically protected (the punctual qubit is a
single physical qubit) — that is what distillation is for
(distill_15to1.py).

Geometry (V-encoded qubit, plain lattice): pair (3,2),(3,4) full height;
bottom connector = primal y-links (3,2.5,0) [removed = Z-measured] and
q* = (3,3.5,0) [kept; measured in the injection basis, or left
unmeasured for the Bell test]. Whole z=0 plane measured in X (vacuum
creation — no input-plane logical preparation).

Cases:
  bell     q* unmeasured: expect X_{q*}Xbar and Z_{q*}Zbar in the group,
           no bare logical deterministic.
  injX/Y/Z q* measured in X/Y/Z: expect exactly Xbar / Ybar / Zbar
           deterministic on the output plane.
  fullU    control, q* also removed (complete U): pair created from
           vacuum -> Zbar deterministic (|0>).
  nogap    control, no connector at all (plain pair, z=0 all-X):
           the standard X-basis input -> Xbar deterministic (|+>).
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
from utils.dislocation_lattice import build_dislocation_lattice
from _dbg_dislocation_group import output_group, in_span

S1, S2, ZT = 6, 6, 4
PAIR = [(3, 2), (3, 4)]
CONNECTOR = [(3, 2.5, 0, 0)]           # removed y-link of the U bend
PUNCTUAL = (3.0, 3.5, 0.0)             # q*: the one-qubit gap

# output-plane logical candidates
XBAR_LOOP = [((2.5, 2, ZT), "X"), ((3.5, 2, ZT), "X"),
             ((3, 1.5, ZT), "X"), ((3, 2.5, ZT), "X")]
ZBAR_CHAIN = [((3, 2.5, ZT), "Z"), ((3, 3.5, ZT), "Z")]
YBAR = XBAR_LOOP + ZBAR_CHAIN          # vector XOR handles the overlap


def build(case):
    tubes = list(PAIR)
    if case != "nogap":
        tubes += CONNECTOR
    if case == "fullU":
        tubes += [(3, 3.5, 0, 0)]      # remove q* too: complete U
    G = build_dislocation_lattice(S1, S2, ZT, y_d=None, tube_columns=tubes)
    pos = {n: d["pos"] for n, d in G.nodes(data=True)}
    outputs = [n for n, p in pos.items() if np.isclose(p[2], ZT)]
    qstar = None
    for n, p in pos.items():
        if all(np.isclose(p[i], PUNCTUAL[i]) for i in range(3)):
            qstar = n
    return G, pos, outputs, qstar


def run_sim(G, pos, keep, qstar, qstar_basis, seed):
    keep_set = set(keep)
    n_q = max(G.nodes()) + 1
    sim = stim.TableauSimulator(seed=seed)
    sim.h(*range(n_q))
    for u, v in G.edges():
        sim.cz(u, v)
    order = sorted((n for n in G.nodes() if n not in keep_set),
                   key=lambda n: (pos[n][2],
                                  0 if G.nodes[n]["kind"] == "dual" else 1))
    for node in order:
        if node == qstar:
            if qstar_basis == "X":
                sim.h(node)
            elif qstar_basis == "Y":
                sim.s_dag(node); sim.h(node)
            # Z: measure directly
        else:
            sim.h(node)                # bulk AND the whole z=0 plane: X
        sim.measure(node)
    return sim


def vec(spec, outs, pos):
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


def logicals_det(sub, outs, pos):
    out = {}
    for name, spec in (("Xbar", XBAR_LOOP), ("Zbar", ZBAR_CHAIN),
                       ("Ybar", YBAR)):
        v = vec(spec, outs, pos)
        out[name] = bool(in_span(sub, v)) if v is not None else None
    return out


def case_bell(seeds=(11, 12)):
    G, pos, outputs, qstar = build("bell")
    keep = outputs + [qstar]
    ok = True
    for seed in seeds:
        sim = run_sim(G, pos, keep, qstar, None, seed)
        sub, _ = output_group(sim, max(G.nodes()) + 1, set(keep))
        outs = sorted(set(keep))
        bx = vec([((*PUNCTUAL[:2], 0.0), "X")] + XBAR_LOOP, outs, pos)
        bz = vec([((*PUNCTUAL[:2], 0.0), "Z")] + ZBAR_CHAIN, outs, pos)
        got = {
            "Xq*·Xbar": bool(in_span(sub, bx)),
            "Zq*·Zbar": bool(in_span(sub, bz)),
            "bare Xbar": bool(in_span(sub, vec(XBAR_LOOP, outs, pos))),
            "bare Zbar": bool(in_span(sub, vec(ZBAR_CHAIN, outs, pos))),
        }
        want = {"Xq*·Xbar": True, "Zq*·Zbar": True,
                "bare Xbar": False, "bare Zbar": False}
        ok &= got == want
        print(f"[bell seed {seed}] {got}")
    verdict = ("PASS: q* <-> logical BELL PAIR (identity channel; "
               "ANY state injects)") if ok else "FAIL"
    print(f"[bell] => {verdict}")
    return ok


def case_inject(basis, expect, seeds=(21, 22)):
    G, pos, outputs, qstar = build("inj")
    ok = True
    for seed in seeds:
        sim = run_sim(G, pos, outputs, qstar, basis, seed)
        sub, _ = output_group(sim, max(G.nodes()) + 1, set(outputs))
        det = logicals_det(sub, sorted(set(outputs)), pos)
        ok &= all(det[k] == (k == expect) for k in det)
        print(f"[inject {basis} seed {seed}] det: {det}")
    print(f"[inject {basis}] => "
          f"{'PASS: ' + expect + ' eigenstate injected' if ok else 'FAIL'}")
    return ok


def case_control(case, expect, seeds=(31,)):
    G, pos, outputs, qstar = build(case)
    ok = True
    for seed in seeds:
        sim = run_sim(G, pos, outputs, None, None, seed)
        sub, _ = output_group(sim, max(G.nodes()) + 1, set(outputs))
        det = logicals_det(sub, sorted(set(outputs)), pos)
        ok &= all(det[k] == (k == expect) for k in det)
        print(f"[{case} seed {seed}] det: {det}")
    print(f"[{case}] => {'PASS: ' + expect + ' (control)' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    ok = True
    ok &= case_bell()
    ok &= case_inject("X", "Xbar")
    ok &= case_inject("Y", "Ybar")      # the |Y> injection (Eq. 32)
    ok &= case_inject("Z", "Zbar")
    ok &= case_control("fullU", "Zbar")
    ok &= case_control("nogap", "Xbar")
    print("ALL PASS" if ok else "FAILURES PRESENT")

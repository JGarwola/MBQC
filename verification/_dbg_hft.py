"""Arch both-strands Hadamard with a separated fresh pair (fresh_sep = g).

1. Stim coherence (the _dbg_hbothstrands_walkback test, unchanged, with the
   emitter's fresh_sep set to g): HADAMARD at d = 6, 9, and the
   no-closing-bridge control DECOHERED.
2. Exact distance (verification/test_cube_checks machinery) in both readout
   directions at d = 6, 9, 12, next to the volume-matched memory controls.

Run:  python verification/_dbg_hft.py [--no-stim] [--hh] [--core-gap k] [--clear c] [--pre k]
      [--post k] [--gap k] [--only-hh] [--allow-bad-geometry] [--d 6 9 12]

A single-gate geometry that fails diagnostics/ft/h_clearance.py is skipped.
"""
import sys
from functools import partialmethod
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "verification"))
sys.path.insert(0, str(REPO / "diagnostics" / "ft"))

from utils.cluster_model import MBQC_3D_cluster_state
import _dbg_hbothstrands_walkback as wb
import _dbg_hbothstrands_stack as st
from cnot_diag import describe, distance
from test_cube_checks import Id, capture, seq
import h_clearance

ORIG = MBQC_3D_cluster_state.Hadamard_dislocation_bothstrands
def opt(name, default, cast=int):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


CORE_GAP = opt("--core-gap", 1)
CLEAR = opt("--clear", 0.5, float)
PRE = opt("--pre", 2)
POST = opt("--post", 1)
GAP = opt("--gap", 0)


def sep(d):
    return min(d // 3, 4)


def with_sep(g):
    MBQC_3D_cluster_state.Hadamard_dislocation_bothstrands = partialmethod(ORIG, fresh_sep=g,
                                                                         core_gap=CORE_GAP,
                                                                         clear=CLEAR)


def stim_checks():
    ok = True
    for d in STIM_D:
        with_sep(sep(d))
        ok &= wb.run_case(f"d={d} arch, fresh_sep={sep(d)}", 6, d, "HADAMARD", closure="arch")
        ok &= wb.run_case(f"d={d} arch, fresh_sep={sep(d)}, no closing bridge", 6, d,
                          "DECOHERED", closure="arch", cap_arc=True)
    MBQC_3D_cluster_state.Hadamard_dislocation_bothstrands = ORIG
    return ok


def stim_stack():
    ok = True
    for d in STIM_D:
        with_sep(sep(d))
        ok &= st.run_case(f"d={d} H.Id^{GAP}.H arch, fresh_sep={sep(d)}", 6, d, "IDENTITY",
                          closure="arch", gap=GAP)
        ok &= st.run_case(f"d={d} H.Id^{GAP}.H arch, gate 2 capped", 6, d, "DECOHERED",
                          closure="arch", gap=GAP, cap_gate2=True)
    MBQC_3D_cluster_state.Hadamard_dislocation_bothstrands = ORIG
    return ok


def distances(ds, n_gates=1):
    hh = n_gates == 2
    for d in ds:
        g = sep(d)
        gate = lambda m: m.Hadamard_dislocation_bothstrands(0, closure="arch", fresh_sep=g,
                                                           core_gap=CORE_GAP, clear=CLEAR)
        h = seq(Id(PRE), gate, Id(GAP), gate, Id(POST)) if hh else seq(Id(PRE), gate, Id(POST))
        m = MBQC_3D_cluster_state(d, d, 1)
        h(m)
        L = m.layer
        info, fails = h_clearance.check(m)
        print(f"clearance d={d}{' H.Id^%d.H' % GAP if hh else ''}: "
              f"{'PASS' if not fails else 'FAIL ' + '; '.join(fails)}", flush=True)
        if fails and "--allow-bad-geometry" not in sys.argv:
            continue
        cases = (("X", "X"), ("Z", "Z")) if hh else (("X", "Z"), ("Z", "X"))
        for inb, outb in cases:
            D = capture(d, d, 1, h, inb, outb)
            n, nodes = distance(D, (0,))
            dc, _ = distance(capture(d, d, 1, Id(L), outb, outb), (0,))
            print(f"{'H.Id^%d.H' % GAP if hh else 'H'} d={d} g={g} core_gap={CORE_GAP} clear={CLEAR} pre={PRE} {inb}->{outb}: distance {n} "
                  f"(memory Id x{L} {outb}->{outb}: {dc}); minimal error {describe(D, nodes)}",
                  flush=True)


if __name__ == "__main__":
    ds = [int(a) for a in sys.argv[sys.argv.index("--d") + 1:]] if "--d" in sys.argv else [6, 9, 12]
    STIM_D = [d for d in ds if d <= 12]
    if "--only-hh" not in sys.argv:
        if "--no-stim" not in sys.argv:
            print("STIM", "ALL PASS" if stim_checks() else "FAILURES", flush=True)
        distances(ds)
    if "--hh" in sys.argv:
        if "--no-stim" not in sys.argv:
            print("STIM STACK", "ALL PASS" if stim_stack() else "FAILURES", flush=True)
        distances(ds, 2)

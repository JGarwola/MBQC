"""PIPELINE REGRESSION (p = 0) of the fault-tolerant arch Hadamard settings.

The geometries whose exact distance equals the memory's (_dbg_hft.py):
  d = 6   fresh_sep 2, clear 1/2, core_gap 1, 2 Id before
  d = 9   fresh_sep 3, clear 1/2, core_gap 1, 2 Id before
  d = 12  fresh_sep 4, clear 3/2, core_gap 2, 3 Id before
Same criteria as _dbg_hbothstrands_pipeline.py:
  H     X->Z, Z->X det0; non-terminal (3 Id after) det0; X->X, Z->Z coin;
        closing bridge capped: Z->X must not be det0
  H.H   with the gap h_clearance.py asks for (0, 1, 2 Id layers):
        X->X, Z->Z det0; X->Z coin
sigma_0 = 1e-12 takes the Stim path; the decoder is off below 1e-9.

Run:  python verification/_dbg_hft_pipeline.py [--d 6 9 12]
"""
import contextlib
import io
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "diagnostics" / "ft"))
sys.modules.setdefault("quimb", types.ModuleType("quimb"))

import numpy as np
from utils.cluster_model import MBQC_3D_cluster_state
from utils.pipeline import run_error_corrected
import h_clearance

FT = {6: dict(fresh_sep=2, clear=0.5, core_gap=1, pre=2, gap=0),
      9: dict(fresh_sep=3, clear=0.5, core_gap=1, pre=2, gap=1),
      12: dict(fresh_sep=4, clear=1.5, core_gap=2, pre=3, gap=2)}


def build(d, n_gates=1, post=1, cap=False):
    p = FT[d]
    m = MBQC_3D_cluster_state(d, d, 1)
    for _ in range(p["pre"]):
        m.Id(0)
    for k in range(n_gates):
        for _ in range(p["gap"] if k else 0):
            m.Id(0)
        m.Hadamard_dislocation_bothstrands(0, closure="arch", fresh_sep=p["fresh_sep"],
                                           core_gap=p["core_gap"], clear=p["clear"])
    for _ in range(post):
        m.Id(0)
    fails = h_clearance.check(m)[1]
    assert not fails, f"geometry fails h_clearance: {fails}"
    if cap:   # drop the (last) closing bridge: the converted lines end rough in the bulk
        zc = m._dislocation["stack2_yz"][1] if n_gates == 2 else m._dislocation["z_c"]
        m._dislocation["tubes"] = [t for t in m._dislocation["tubes"]
                                   if not (np.isclose(t[2], zc + 2.5) and np.isclose(t[3], zc + 2.5))]
    return m


def run(m, inb, outb, shots):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = run_error_corrected(s1=m.s1, s2=m.s2, N=1, MBQC_model=m, noise_variance=1e-12,
                                  noise_type="physical", shots=shots, input_logical_basis=inb,
                                  output_logical_basis=outb, verbose=False)
    return [r["logical_outcomes"][0]["error"] for r in res], buf.getvalue().count("could not be closed")


def check(label, m, inb, outb, expect, shots):
    col, warns = run(m, inb, outb, shots)
    n1, n = sum(col), len(col)
    ok = n1 == 0 if expect == "det0" else 0 < n1 < n
    msg = ("det0" if n1 == 0 else f"NOT det0 ({n1}/{n})") if expect == "det0" else \
          (f"coin {n1}/{n}" if 0 < n1 < n else f"DETERMINISTIC {n1}/{n}")
    print(f"  {label:40s} {col} warn={warns} -> {'PASS' if ok else 'FAIL'} ({msg})", flush=True)
    return ok


if __name__ == "__main__":
    ds = [int(a) for a in sys.argv[sys.argv.index("--d") + 1:]] if "--d" in sys.argv else [6, 9, 12]
    ok = True
    for d in ds:
        n = 10 if d < 12 else 8
        print(f"d = {d}: {FT[d]}", flush=True)
        ok &= check("H X->Z", build(d), "X", "Z", "det0", n)
        ok &= check("H Z->X", build(d), "Z", "X", "det0", n)
        ok &= check("H non-terminal (3 Id after) X->Z", build(d, post=3), "X", "Z", "det0", n)
        ok &= check("H non-terminal (3 Id after) Z->X", build(d, post=3), "Z", "X", "det0", n)
        ok &= check("H X->X honesty", build(d), "X", "X", "coin", n)
        ok &= check("H Z->Z honesty", build(d), "Z", "Z", "coin", n)
        ok &= check("H capped bridge: Z->X must not be det0", build(d, cap=True), "Z", "X", "coin", n)
        ok &= check(f"H.Id^{FT[d]['gap']}.H X->X", build(d, 2), "X", "X", "det0", n)
        ok &= check(f"H.Id^{FT[d]['gap']}.H Z->Z", build(d, 2), "Z", "Z", "det0", n)
        ok &= check(f"H.Id^{FT[d]['gap']}.H X->Z honesty", build(d, 2), "X", "Z", "coin", n)
    print("OVERALL:", "ALL PASS" if ok else "FAILURES PRESENT")

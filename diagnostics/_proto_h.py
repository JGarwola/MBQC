"""Milestone-1 (p=0) prototyping harness for the twisted-coordinate V->F
Hadamard. Builds a CLEAN V->F stack (straight V-tube + a half-cell lattice
twist above a z-cut), scores the output-X correlation-surface footprint
against the calibrated X-anchor (=> identity) vs Z-anchor (=> real Hadamard).

The twist is applied via the gated `_twist_fn` hook in build_3d_circuit; the
output plane is moved to s3+0.5 via the gated `_output_z` hook. Both default
off, so all other gates are unaffected.

Run:  python3 _proto_h.py [z_cut] [dz]
"""
# --- repo path setup (2026-07 reorganization) ----------------------------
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
from scipy.spatial import cKDTree
import utils.build_3d_circuit as bd
import utils.MBQC_model_with_decoding as mbqc

D = 6


def make_twist(z_cut, shift=(-0.5, -0.5, 0.5), x_lo=None, x_hi=None,
               y_lo=None, y_hi=None, preserve_seam=False):
    """Return a twist_fn(G, model): displace every node strictly above z_cut
    (optionally restricted to a slit window in x,y) by `shift`, then recompute
    nearest-neighbour edges (<=0.51) over the whole graph.

    preserve_seam: if True, the cross-cut edges that existed BEFORE the shift
    (between a to-be-shifted node and a staying node) are re-added afterwards,
    so the +0.5 z-shift doesn't sever the lattice. This fuses primal-below to
    dual-above along the original adjacency (the paper's half-cell extension)."""
    dx, dy, dz = shift

    def _shifted(x, y, z):
        if z <= z_cut + 1e-9:
            return False
        if x_lo is not None and not (x_lo <= x <= x_hi and y_lo <= y <= y_hi):
            return False
        return True

    def twist(G, model):
        moved = {}
        for n, d in G.nodes(data=True):
            x, y, z = d["pos"]
            moved[n] = _shifted(x, y, z)
        seam_edges = []
        if preserve_seam:
            for u, v in G.edges():
                if moved[u] != moved[v]:        # edge crosses the cut
                    seam_edges.append((u, v))
        for n, d in G.nodes(data=True):
            if moved[n]:
                x, y, z = d["pos"]
                d["pos"] = (x + dx, y + dy, z + dz)
        # recompute edges from displaced positions
        G.clear_edges()
        nodes = list(G.nodes())
        pts = np.array([G.nodes[n]["pos"] for n in nodes])
        tree = cKDTree(pts)
        for i, j in tree.query_pairs(0.51):
            G.add_edge(nodes[i], nodes[j])
        if preserve_seam:
            G.add_edges_from(seam_edges)

    return twist


def build_straight_tube(height_layers):
    """MBQC model with a straight V-tube via repeated Id, reaching m.layer ~ target."""
    m = mbqc.MBQC_3D_cluster_state(D, D, 1)
    while m.layer < height_layers:
        m.Id(0)
    return m


def capture(m):
    m._capture_surfaces = True
    bd.run_error_corrected(
        s1=m.s1, s2=m.s2, N=m.N, MBQC_model=m, noise_variance=0.0,
        noise_type="physical", shots=2, input_logical_basis="X",
        output_logical_basis="X", verbose=False)
    cap = getattr(m, "_captured", None)
    if cap is None:
        return None
    closed = bool(cap["surfaces"][0])
    z0 = set((round(p[0], 3), round(p[1], 3))
             for p in cap["surfaces"][0] if abs(p[2]) < 1e-6) if closed else set()
    return {"closed": closed, "z0": z0, "inX": cap["inX"][0], "inZ": cap["inZ"][0],
            "n_surf": len(cap["surfaces"][0]),
            "surf": cap["surfaces"][0]}


def centroid(s):
    if not s:
        return (float("nan"), float("nan"))
    return (sum(p[0] for p in s) / len(s), sum(p[1] for p in s) / len(s))


def calibrate(height):
    """Clean V->V identity stack -> X-anchor + Z-anchor (x,y), height-independent."""
    m = build_straight_tube(height)
    r = capture(m)
    assert r and r["closed"], "identity calibration failed to close"
    cx_s, cy_s = centroid(r["z0"]); cx_x, cy_x = centroid(r["inX"])
    off = (round(cx_s - cx_x, 3), round(cy_s - cy_x, 3))
    Xanchor = r["z0"]
    Zanchor = set((round(p[0] + off[0], 3), round(p[1] + off[1], 3)) for p in r["inZ"])
    return off, Xanchor, Zanchor, m.layer


def score_twist(z_cut, shift=(-0.5, -0.5, 0.5), height=8, preserve_seam=False, **slit):
    off, Xanchor, Zanchor, H = calibrate(height)
    print(f"calibration: offset={off}  H={H}")
    print(f"  X-anchor: {sorted(Xanchor)}")
    print(f"  Z-anchor: {sorted(Zanchor)}")

    m = build_straight_tube(height)
    H = m.layer
    # Mark the qubit F-encoded above z_cut so the surface solver reads an
    # F output (effective_X = logical_Z, dual-shifted) and the per-layer
    # constraint loop uses F above the cut.
    m.qubit_basis = ["F"]
    m._encoding_transitions = {0: [(int(np.ceil(z_cut)), "F")]}
    m._twist_fn = make_twist(z_cut, shift=shift, preserve_seam=preserve_seam, **slit)
    m._output_z = H + shift[2]
    r = capture(m)
    print(f"\nTWIST z_cut={z_cut} shift={shift} preserve_seam={preserve_seam} slit={slit or 'none'}  output_z={m._output_z}")
    if not r or not r["closed"]:
        print("  => SURFACE EMPTY / could not close")
        return {"closed": False}
    z0 = r["z0"]
    ox = len(z0 & Xanchor); oz = len(z0 & Zanchor)
    verdict = ("HADAMARD (X->Z)!" if oz > ox else
               "IDENTITY (X->X)" if ox > oz else "ambiguous")
    print(f"  closed: n_surf={r['n_surf']}  z0({len(z0)})={sorted(z0)}")
    print(f"  overlap X-anchor: {ox}/{len(Xanchor)}   overlap Z-anchor: {oz}/{len(Zanchor)}")
    print(f"  => {verdict}")
    return {"closed": True, "z0": z0, "overlap_X": ox, "overlap_Z": oz, "verdict": verdict}


if __name__ == "__main__":
    z_cut = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
    dz = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    score_twist(z_cut, shift=(-0.5, -0.5, dz), height=8)

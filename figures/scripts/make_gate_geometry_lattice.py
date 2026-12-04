"""Fig. 2 of the paper (gate_geometry): every panel drawn from the code.

Each panel shows the defect edges of the model the pipeline simulates, at
their lattice positions, so the geometry is rectangular. The drawing
helpers come from make_gate_geometry.py, whose smoothed hand-drawn sketch
version now goes to figures/gate_geometry_sketch.pdf. Black: primal (V)
defect edges; green: dual (F) defect edges. Writes paper/figures/
gate_geometry.pdf (MBQC_PAPER_FIG redirects it).

  (a) encoded qubit: N = 2 memory at d = 9; qubit 0 primal, qubit 1 drawn
      dual (the -(1/2, 1/2) shift of the F encoding); Xbar star and Zbar
      string of qubit 0
  (b) braided CNOT: CNOT_ft at d = 9 (diagnostics/ft/cnot_ft.py); the
      control's close and reopen bridges in orange
  (c) mixed-sublattice braid: verification/mixed_cnot_pipeline.py
  (d) arch Hadamard at d = 9 (diagnostics/ft/h_clearance.H_FT)
  (e) rebit S at d = 9 (diagnostics/ft/s_clearance.S_FT)
  (f) state injection at d = 9: the removed U-bend connector at z = 0 and
      the punctual qubit q* in its gap
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, REPO, os.path.join(REPO, "diagnostics", "ft"), os.path.join(REPO, "verification")):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.modules.setdefault("quimb", types.ModuleType("quimb"))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import make_gate_geometry as g
from make_gate_geometry import (DUAL, GOLD, GRAY, ORANGE, PRIMAL, PURPLE, RED, BLUE,
                                hplane, note, ring_xy, seg_draw, setup)
from clean_util import finalize, strip_text

D = 9
LW_P, LW_D = 3.8, 3.4


def primal_ends(e):
    """Primal defect edge given by its midpoint -> its two vertices."""
    i = [k for k, c in enumerate(e) if float(c) % 1 != 0]
    v0, v1 = list(map(float, e)), list(map(float, e))
    v0[i[0]] -= 0.5
    v1[i[0]] += 0.5
    return tuple(v0), tuple(v1)


def model_edges(m):
    """(primal, dual) edge lists of a model's per-layer defect tubes."""
    from clearance import ends
    P = [primal_ends(e) for E in m.get_defect_tubes_primal().values() for e in E]
    F = [ends(e) for E in m.get_defect_tubes_dual().values() for e in E]
    return P, F


def tube_edges(tubes, s3):
    """(primal, dual) edge lists of a tube list (s_clearance.elements)."""
    from s_clearance import elements
    G = elements([t if len(t) == 4 else (t[0], t[1], 0, None) for t in tubes], s3)
    return list(G["P"].edges()), list(G["D"].edges())


def frame(ax, P, F, title, margin=1.0):
    """Box around the edges (z from 0 to the top of the defects, the
    readout plane), height scaled like the sketches."""
    pts = np.array([v for e in P + F for v in e], float)
    zr = (0.0, pts[:, 2].max())
    xr = (pts[:, 0].min() - margin, pts[:, 0].max() + margin)
    yr = (pts[:, 1].min() - margin, pts[:, 1].max() + margin)
    zscale = 1.5 * max(xr[1] - xr[0], yr[1] - yr[0]) / (zr[1] - zr[0])
    setup(ax, xr, yr, zr, title, zscale=zscale)
    return xr, yr


def draw(ax, P, F, primal_color=None):
    for u, v in F:
        seg_draw(ax, np.array([u, v], float), DUAL, LW_D)
    for u, v in P:
        c = primal_color(u, v) if primal_color else PRIMAL
        seg_draw(ax, np.array([u, v], float), c, LW_P)


def panel_encoding(ax):
    from utils.cluster_model import MBQC_3D_cluster_state
    m = MBQC_3D_cluster_state(D, D, 2)
    for _ in range(4):
        m.Id(0)
    P, _ = model_edges(m)
    holes = {}
    for q, (x, y) in m.qubits_index_coordinates:
        holes.setdefault(q, []).append((x, y))
    # qubit 0 primal; qubit 1 drawn with the F encoding's -(1/2, 1/2) shift
    x1 = holes[1][0][0]
    P0 = [e for e in P if e[0][0] != x1]
    top = max(v[2] for e in P0 for v in e)
    F1 = [((x - 0.5, y - 0.5, 0.0), (x - 0.5, y - 0.5, top)) for x, y in holes[1]]
    frame(ax, P0, F1, "(a)  Encoded qubit: defect-tube pair")
    draw(ax, P0, F1)
    (x, ylo), (_, yhi) = sorted(holes[0], key=lambda h: h[1])
    zx, zz = top, top / 2
    star = [(x + 0.5, ylo, zx), (x, ylo + 0.5, zx), (x - 0.5, ylo, zx), (x, ylo - 0.5, zx)]
    ax.plot(*np.array(star + star[:1]).T, color=RED, lw=1.6, zorder=g.Z_ANNOT + 2)
    ax.scatter(*np.array(star).T, color=RED, s=14, zorder=g.Z_ANNOT + 3)
    string = [(x, y + 0.5, zz) for y in range(int(ylo), int(yhi))]
    ax.plot([x, x], [ylo, yhi], [zz, zz], color=BLUE, lw=1.6, zorder=g.Z_ANNOT + 2)
    ax.scatter(*np.array(string).T, color=BLUE, s=14, zorder=g.Z_ANNOT + 3)


def panel_cnot(ax):
    import cnot_ft
    m = cnot_ft.ft_model(D, "cnot")
    P, F = model_edges(m)
    frame(ax, P, F, "(b)  Braided CNOT (both sectors)")
    # the control's close and reopen bridges are the only non-vertical primal edges
    draw(ax, P, F, lambda u, v: ORANGE if u[2] == v[2] else PRIMAL)


def panel_mixed(ax):
    from mixed_cnot_pipeline import MixedCNOTModel
    mc = MixedCNOTModel()
    P, F = tube_edges(mc._mixed_cnot["tubes"], mc.layer)
    frame(ax, P, F, "(c)  Mixed-sublattice\nbraid (both sectors)")
    draw(ax, P, F)
    # the dual control's lower strand winds the target's lower hole once
    xt, yt = sorted(mc._mixed_cnot["tubes"][:2])[0]
    ring_xy(ax, xt, yt, mc.layer / 2 + 0.5, 0.5)


def panel_hadamard(ax):
    import h_clearance
    m = h_clearance.ft_model(D)
    dl = m._dislocation
    P, F = tube_edges(dl["tubes"], m.layer)
    xr, yr = frame(ax, P, F, "(d)  Dislocation Hadamard")
    hplane(ax, xr, (yr[0], dl["y_L"]), dl["z_c"], ORANGE, 0.13)
    ax.plot(xr, [dl["y_L"]] * 2, [dl["z_c"]] * 2, color=PURPLE, lw=2.2, ls=(0, (3, 1.6)),
            zorder=ax._zord((sum(xr) / 2, dl["y_L"], dl["z_c"])))
    draw(ax, P, F)
    # the fresh pair's creation bridge pierces the dual arch once
    arch_x = F[0][0][0]
    fresh = [t for t in dl["tubes"] if t[2] != t[3] and t[2] > 0 and t[3] is not None
             and float(t[0]) % 1 == 0 and float(t[1]) % 1 == 0]
    if fresh:
        ring_xy(ax, arch_x, fresh[0][1], fresh[0][2], 0.3)


def panel_rebit_s(ax):
    from s_clearance import ft_model
    m = ft_model(D)
    sr = m._s_rebit
    P, F = tube_edges(sr["tubes"], m.layer)
    x_lo, x_hi = sr["x_slab"]
    z_c, y_L = sr["z_c"], sr["y_L"]
    xr, yr = frame(ax, P, F, "(e)  Rebit phase gate")
    hplane(ax, (x_lo, x_hi), (yr[0], y_L), z_c, ORANGE, 0.13)
    ax.plot([x_lo, x_hi], [y_L, y_L], [z_c, z_c], color=PURPLE, lw=2.2, ls=(0, (3, 1.6)),
            zorder=ax._zord(((x_lo + x_hi) / 2, y_L, z_c)))
    draw(ax, P, F)
    # braid links: j's loop winds the lower I/R hole below and above the H,
    # at the mid-height of the loop's western rise
    hole = (sr["x_a"] - 0.5, sr["ylo"] - 0.5)
    x_r = min(v[0] for e in P for v in e)
    rise = [v[2] for e in P for v in e if v[0] == x_r]
    for zs in ([z for z in rise if z < z_c], [z for z in rise if z > z_c]):
        ring_xy(ax, hole[0], hole[1], (min(zs) + max(zs)) / 2, 0.55)
    ring_xy(ax, sr["x_a"], sr["ylo"] + 0.5, z_c + 1.0, 0.3)


def panel_injection(ax):
    from utils.cluster_model import MBQC_3D_cluster_state
    m = MBQC_3D_cluster_state(D, D, 1)
    m.inject_state(0, "X")
    for _ in range(4):
        m.Id(0)
    P, _ = model_edges(m)
    inj = m._injections[0]
    # the U-bend connector: primal edges at z = 0 between the two columns
    P += [primal_ends(c) for c in inj["connector"]]
    xr, yr = frame(ax, P, [], "(f)  $\\bar{T}$ by magic-state injection")
    hplane(ax, xr, yr, 0.0, GRAY, 0.25)
    draw(ax, P, [])
    qx, qy, qz = inj["punctual"]
    ax.scatter([qx], [qy], [qz], marker="*", s=110, color=GOLD, edgecolor="0.2",
               linewidth=0.6, zorder=g.Z_ANNOT + 5)
    note(ax, qx + 0.3, qy, qz + 0.3, "$q^{\\star}$", GOLD, fs=9.0)


def main():
    fig = plt.figure(figsize=(11.6, 8.6))
    for i, fn in enumerate([panel_encoding, panel_cnot, panel_mixed, panel_hadamard,
                            panel_rebit_s, panel_injection]):
        fn(fig.add_subplot(2, 3, i + 1, projection="3d"))
    handles = [
        Line2D([0], [0], color=PRIMAL, lw=4.2, label="primal (V) defect"),
        Line2D([0], [0], color=DUAL, lw=3.4, label="dual (F) defect"),
        Line2D([0], [0], color=RED, lw=2.0, marker="o", ms=4, label=r"$\bar{X}$ support"),
        Line2D([0], [0], color=BLUE, lw=2.0, marker="o", ms=4, label=r"$\bar{Z}$ support"),
        Line2D([0], [0], color=GOLD, lw=1.9, ls=(0, (3.2, 1.8)), label="braid link"),
        Line2D([0], [0], color=ORANGE, lw=3.4, label="control close / reopen"),
        Patch(facecolor=ORANGE, alpha=0.25, label="dislocation cut / $\\bar{H}$ region"),
        Line2D([0], [0], color=PURPLE, lw=2.2, ls=(0, (3, 1.6)), label="dislocation core"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.4, handlelength=1.9)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.085, wspace=0.02, hspace=0.18)
    strip_text(fig, "gate_geometry")
    finalize(fig, "gate_geometry")


if __name__ == "__main__":
    main()

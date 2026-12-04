"""CLEAN version: all in-axes labels removed (clean_util.strip_text), and the
worded tick labels reduced to plain numbers; the legend is kept. Writes
paper/figures/time_boundary_checks.pdf (single column).

Paper-grade version of the d=3, L=2 time-boundary check figure: the RHG
lattice (primal grid; primal qubits on edges, dual qubits on faces) between
its two time boundaries (grey planes) with THREE example syndrome cubes:
  (i)   a complete primal cube (blue)  -- X syndrome, exists in every layer;
  (ii)  a complete dual cube (green)   -- Z syndrome, parity of its 6 primal
        face qubits (ringed);
  (iii) the dual cube centred ON the output plane (orange), cut by it: the
        half inside the lattice is solid, the half outside faint and dashed,
        and the cut is outlined. 5 of its 6 face qubits exist (ringed), the
        6th lies outside the lattice (open marker). Its weight-5 parity is
        still fixed by the cluster stabilizers, so it is a truncated check and
        the decoder uses it. Every dual cube centred on z=0,L is of this kind.

Qubit positions from the repo's cell_complex primitives; the checks are
cross-checked against the decoder's utils/checks.py. Palette =
make_dislocation_lattice.py.
"""
import sys
import os
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_util import strip_text, out_path, finalize, strip_3d_axis_text
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["text.usetex"] = False
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import networkx as nx

from utils.cell_complex import generate_cells
from utils.rhg_graph import link_midpoint, in_window
from utils.checks import basis_of, cube_checks, pos_key

PRIMAL = "#1a1a1a"
DRED   = "#c0392b"
BLUE   = (0.32, 0.55, 0.78)
DBLUE  = (0.13, 0.33, 0.55)
GREEN  = "#188a4a"
ORANGE = "#e67e22"
GRAYWF = "0.66"
FS = 9.2

s1 = s2 = 3; s3 = 2

# --------------------------------------------------------------- the lattice
G = nx.Graph(); nid = 0
for shift, kind in (((0, 0, 0), "primal"), ((0.5, 0.5, 0.5), "dual")):
    sites = generate_cells(dim=0, s1=s1, s2=s2, s3=s3, pad=1, shift=shift)
    for link in generate_cells(dim=1, points=sites):
        mp = link_midpoint(link)
        if in_window(mp, s1, s2, s3):
            G.add_node(nid, pos=mp, kind=kind); nid += 1
# cluster edges: qubits half a unit apart along one axis (as in utils/rhg_graph)
at = {tuple(np.round(d["pos"], 3)): n for n, d in G.nodes(data=True)}
for p, n in at.items():
    for k in range(3):
        q = list(p); q[k] = round(q[k] + 0.5, 3)
        if tuple(q) in at:
            G.add_edge(n, at[tuple(q)])
prim = np.array([d["pos"] for _, d in G.nodes(data=True) if d["kind"] == "primal"])
dual = np.array([d["pos"] for _, d in G.nodes(data=True) if d["kind"] == "dual"])
checks = cube_checks(G, {pos_key(d["pos"]): n for n, d in G.nodes(data=True)},
                     {n: basis_of("X") for n in G})     # X->X memory pattern
assert len(checks[(2.0, 1.0, 1.0)]) == 6          # example (ii): complete check
assert len(checks[(1.0, 1.0, 2.0)]) == 5          # example (iii): truncated check


def faces_of(c, half=0.5):
    cx, cy, cz = c
    return [(cx - half, cy, cz), (cx + half, cy, cz),
            (cx, cy - half, cz), (cx, cy + half, cz),
            (cx, cy, cz - half), (cx, cy, cz + half)]


def cube_faces(ax, c, fc, alpha, half=0.5, zr=None):
    """Filled box of the cube, or of its slab zr = (zlo, zhi) only."""
    cx, cy, cz = c
    zlo, zhi = zr if zr else (cz - half, cz + half)
    v = np.array([[cx + sx * half, cy + sy * half, zlo if sz < 0 else zhi]
                  for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    idx = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4),
           (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    pc = Poly3DCollection([[v[i] for i in f] for f in idx], facecolor=fc,
                          edgecolor="none", alpha=alpha)
    ax.add_collection3d(pc)


def cube_edges(ax, c, color, lw=1.5, half=0.5, zclip=None):
    """12 cube edges; if zclip is given, parts above it are drawn dashed."""
    cx, cy, cz = c
    lo, hi = cz - half, cz + half
    corners = lambda z: [(cx - half, cy - half, z), (cx + half, cy - half, z),
                         (cx + half, cy + half, z), (cx - half, cy + half, z)]
    for z in (lo, hi):
        ring = corners(z)
        ls = "--" if (zclip is not None and z > zclip) else "-"
        for a, b in zip(ring, ring[1:] + ring[:1]):
            ax.plot(*zip(a, b), color=color, lw=lw, ls=ls, zorder=8)
    for (x, y) in [(cx - half, cy - half), (cx + half, cy - half),
                   (cx + half, cy + half), (cx - half, cy + half)]:
        if zclip is not None and lo < zclip < hi:
            ax.plot([x, x], [y, y], [lo, zclip], color=color, lw=lw, zorder=8)
            ax.plot([x, x], [y, y], [zclip, hi], color=color, lw=lw, ls="--",
                    zorder=8)
        else:
            ax.plot([x, x], [y, y], [lo, hi], color=color, lw=lw, zorder=8)


fig = plt.figure(figsize=(5.6, 5.9))
ax = fig.add_subplot(111, projection="3d")
ax.set_proj_type("ortho")
ax.view_init(elev=18, azim=-60)

for y in range(s2 + 1):
    for z in range(s3 + 1):
        ax.plot([0, s1], [y, y], [z, z], color=GRAYWF, lw=0.6, zorder=1)
for x in range(s1 + 1):
    for z in range(s3 + 1):
        ax.plot([x, x], [0, s2], [z, z], color=GRAYWF, lw=0.6, zorder=1)
for x in range(s1 + 1):
    for y in range(s2 + 1):
        ax.plot([x, x], [y, y], [0, s3], color=GRAYWF, lw=0.6, zorder=1)

# time boundaries: input plane z=0 and output plane z=L (grey, outlined)
BOUND = "0.35"
xx, yy = np.meshgrid([0, s1], [0, s2])
for z in (0, s3):
    ax.plot_surface(xx, yy, np.full_like(xx, float(z)), color="0.55",
                    alpha=0.16, zorder=0, shade=False)
    ax.plot([0, s1, s1, 0, 0], [0, 0, s2, s2, 0], [z] * 5, color=BOUND,
            lw=1.4, zorder=2)

# (i) complete primal cube
C1 = (0.5, 0.5, 0.5)
cube_faces(ax, C1, BLUE, 0.22); cube_edges(ax, C1, DBLUE, lw=1.6)
ax.text(0.62, -0.75, 1.02, "(i)", fontsize=FS + 1, color=DBLUE, weight="bold")

# (ii) complete dual cube, faces ringed
C2 = (2.0, 1.0, 1.0)
cube_faces(ax, C2, GREEN, 0.16); cube_edges(ax, C2, GREEN, lw=1.6)
f2 = np.array(faces_of(C2))
ax.scatter(f2[:, 0], f2[:, 1], f2[:, 2], s=64, facecolors="none",
           edgecolors=GREEN, linewidths=1.5, zorder=9, depthshade=False)
ax.text(2.75, 0.30, 1.42, "(ii)", fontsize=FS + 1, color=GREEN, weight="bold")

# (iii) the dual cube centred ON the output plane, cut by it: solid inside
# the lattice, faint and dashed outside, the cut square outlined
C3 = (1.0, 1.0, 2.0)
L = float(s3)
cube_faces(ax, C3, ORANGE, 0.34, zr=(C3[2] - 0.5, L))
cube_faces(ax, C3, ORANGE, 0.06, zr=(L, C3[2] + 0.5))
cube_edges(ax, C3, ORANGE, lw=1.6, zclip=L)
cx, cy = C3[0], C3[1]
ax.plot([cx - 0.5, cx + 0.5, cx + 0.5, cx - 0.5, cx - 0.5],
        [cy - 0.5, cy - 0.5, cy + 0.5, cy + 0.5, cy - 0.5], [L] * 5,
        color=ORANGE, lw=2.6, zorder=9)
f3 = np.array(faces_of(C3))
exist = f3[f3[:, 2] <= s3 + 1e-9]
miss = f3[f3[:, 2] > s3 + 1e-9]
ax.scatter(exist[:, 0], exist[:, 1], exist[:, 2], s=64, facecolors="none",
           edgecolors=ORANGE, linewidths=1.5, zorder=9, depthshade=False)
ax.scatter(miss[:, 0], miss[:, 1], miss[:, 2], s=64, facecolors="white",
           edgecolors=ORANGE, linewidths=1.5, zorder=9, depthshade=False)
ax.scatter(miss[:, 0], miss[:, 1], miss[:, 2], s=22, c=ORANGE, marker="x",
           linewidths=1.5, zorder=10, depthshade=False)
ax.text(0.15, 0.55, 2.72, "(iii)", fontsize=FS + 1, color=ORANGE,
        weight="bold")

# qubits last so they stay visible
ax.scatter(prim[:, 0], prim[:, 1], prim[:, 2], s=13, c=PRIMAL, alpha=0.85,
           linewidths=0, zorder=6, depthshade=False)
ax.scatter(dual[:, 0], dual[:, 1], dual[:, 2], s=13, c=DRED, alpha=0.85,
           linewidths=0, zorder=6, depthshade=False)

ax.set_xlim(0, s1); ax.set_ylim(0, s2); ax.set_zlim(-0.4, s3 + 0.85)
ax.set_box_aspect((s1, s2, (s3 + 1.2) * 0.9))
ax.set_xlabel("x", fontsize=FS); ax.set_ylabel("y", fontsize=FS)
ax.set_zlabel("z  (time)", fontsize=FS)
for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
    a_.set_pane_color((1, 1, 1, 0))
ax.tick_params(labelsize=7.5)
ax.set_xticks(range(s1 + 1)); ax.set_yticks(range(s2 + 1))
ax.set_zticks([0, 1, 2])
ax.set_zticklabels(["0", "1", "2"], fontsize=7.5)   # clean: no worded ticks

handles = [
    Line2D([], [], marker="o", ls="", mfc=PRIMAL, mec="none", ms=4.5,
           label="primal qubit (edge)"),
    Line2D([], [], marker="o", ls="", mfc=DRED, mec="none", ms=4.5,
           label="dual qubit (face)"),
    Patch(facecolor=BLUE, edgecolor=DBLUE, alpha=0.45,
          label="(i) primal cube, complete"),
    Patch(facecolor=GREEN, edgecolor=GREEN, alpha=0.40,
          label="(ii) dual cube, complete"),
    Line2D([], [], marker="o", ls="", mfc="none", mec=GREEN, ms=6.5,
           label="6 primal face qubits"),
    Patch(facecolor="0.55", edgecolor=BOUND, alpha=0.35,
          label="time boundary ($z=0$, $z=L$)"),
    Patch(facecolor=ORANGE, edgecolor=ORANGE, alpha=0.45,
          label="(iii) dual cube cut by $z=L$"),
    Line2D([], [], color=ORANGE, lw=1.6, ls="--",
           label="dual cube part residing outside the lattice"),
]
fig.legend(handles=handles, loc="lower center", fontsize=7.3, frameon=False,
           ncol=2, columnspacing=1.2, handletextpad=0.45)
fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.17)
strip_text(fig, "time_boundary_checks", extra=strip_3d_axis_text(fig) + [
    "[x/y/z tick numbers] 0..3 / 0..3 / 0,1,2",
    "[z ticks] 0 (input plane), 1, L=2 (output plane)"])
finalize(fig, "time_boundary_checks")

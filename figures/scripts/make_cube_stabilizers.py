"""CLEAN version: all in-axes labels/equations removed (clean_util.strip_text);
panel titles and the legend are kept. Writes paper/figures/cube_stabilizers.pdf.

Regenerate figures/cube_stabilizers.pdf -- how the primal and dual cube
stabilizers of the RHG lattice are defined (Sec. on cube stabilizers and
the topological code).

Panel (a): a primal cube (integer vertices, centre at a half-integer
  point).  Multiplying the six cluster stabilizers K_f = X_f prod_e Z_e of
  its face qubits (red, dual sublattice) leaves the six-body X-parity
  check: every edge of the cube is shared by exactly two of its faces, so
  the Z's landing on the 12 edge qubits (black, primal sublattice) cancel
  in pairs.  The cluster edges of two adjacent face qubits are drawn to
  exhibit one cancelling pair.

Panel (b): a dual cube (centre ON a primal vertex).  Its six faces are
  the six primal edges incident to that vertex, so the same product
  yields a six-body X-parity check on the six primal edge qubits -- the
  vertex star.

Panel (c): syndrome pairs.  A phase (Z) error on a face qubit flips the
  two same-type cubes sharing that face; a chain of phase errors flips
  only the two cubes at its endpoints (interior cubes are hit twice), so
  error chains appear as pairs of lit checks joined through silent bulk
  -- the input of the minimum-weight matching decoder.

Palette and 3D conventions follow make_time_boundary_checks.py /
make_dislocation_lattice.py (primal cube blue, dual cube green, primal
qubits black on edges, dual qubits red on faces, lit checks orange).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["text.usetex"] = False
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from clean_util import strip_text, out_path, finalize

PRIMAL = "#1a1a1a"
DRED   = "#c0392b"          # dual qubits (faces of the primal lattice)
BLUE   = (0.32, 0.55, 0.78) # cluster edges
DBLUE  = (0.13, 0.33, 0.55) # primal cube
GREEN  = "#188a4a"          # dual cube
ORANGE = "#e67e22"          # lit (flipped) checks
GRAYWF = "0.66"
FS = 9.0


def setup(ax, sx, sy, sz, title, pad=0.55):
    ax.set_proj_type("ortho")
    ax.view_init(elev=18, azim=-60)
    ax.set_axis_off()
    ax.set_xlim(-pad, sx + pad)
    ax.set_ylim(-pad, sy + pad)
    ax.set_zlim(-pad, sz + pad)
    ax.set_box_aspect((sx + 2 * pad, sy + 2 * pad, sz + 2 * pad))
    ax.set_title(title, fontsize=10.4, y=0.98)


def draw_grid(ax, sx, sy, sz):
    for y in range(sy + 1):
        for z in range(sz + 1):
            ax.plot([0, sx], [y, y], [z, z], color=GRAYWF, lw=0.6, zorder=1)
    for x in range(sx + 1):
        for z in range(sz + 1):
            ax.plot([x, x], [0, sy], [z, z], color=GRAYWF, lw=0.6, zorder=1)
    for x in range(sx + 1):
        for y in range(sy + 1):
            ax.plot([x, x], [y, y], [0, sz], color=GRAYWF, lw=0.6, zorder=1)


def faces_of(c, half=0.5):
    cx, cy, cz = c
    return [(cx - half, cy, cz), (cx + half, cy, cz),
            (cx, cy - half, cz), (cx, cy + half, cz),
            (cx, cy, cz - half), (cx, cy, cz + half)]


def edge_midpoints(c, half=0.5):
    """Midpoints of the 12 edges of the cube centred at c."""
    cx, cy, cz = c
    out = []
    for sy in (-1, 1):
        for sz in (-1, 1):
            out.append((cx, cy + sy * half, cz + sz * half))
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append((cx + sx * half, cy, cz + sz * half))
    for sx in (-1, 1):
        for sy in (-1, 1):
            out.append((cx + sx * half, cy + sy * half, cz))
    return out


def cube_shade(ax, c, fc, alpha, half=0.5):
    cx, cy, cz = c
    v = np.array([[cx + sx * half, cy + sy * half, cz + sz * half]
                  for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    idx = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4),
           (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    pc = Poly3DCollection([[v[i] for i in f] for f in idx], facecolor=fc,
                          edgecolor="none", alpha=alpha)
    ax.add_collection3d(pc)


def cube_wire(ax, c, color, lw=1.6, half=0.5, ls="-"):
    cx, cy, cz = c
    lo, hi = cz - half, cz + half
    ring = lambda z: [(cx - half, cy - half, z), (cx + half, cy - half, z),
                      (cx + half, cy + half, z), (cx - half, cy + half, z)]
    for z in (lo, hi):
        r = ring(z)
        for a, b in zip(r, r[1:] + r[:1]):
            ax.plot(*zip(a, b), color=color, lw=lw, ls=ls, zorder=8)
    for (x, y) in [(cx - half, cy - half), (cx + half, cy - half),
                   (cx + half, cy + half), (cx - half, cy + half)]:
        ax.plot([x, x], [y, y], [lo, hi], color=color, lw=lw, ls=ls, zorder=8)


def dot(ax, p, color, s=30, ring=None, zorder=12):
    ax.scatter([p[0]], [p[1]], [p[2]], color=color, s=s, edgecolor="white",
               linewidth=0.4, zorder=zorder, depthshade=False)
    if ring is not None:
        ax.scatter([p[0]], [p[1]], [p[2]], s=s * 4.2, facecolors="none",
                   edgecolors=ring, linewidths=1.3, zorder=zorder + 1,
                   depthshade=False)


fig = plt.figure(figsize=(11.8, 4.4))

# ---------------------------------------------------------------- panel (a) --
ax = fig.add_subplot(131, projection="3d")
setup(ax, 2, 2, 2, "(a)  Primal cube check")
draw_grid(ax, 2, 2, 2)
C = (0.5, 0.5, 0.5)                       # primal cube, half-integer centre
cube_shade(ax, C, DBLUE, 0.10)
cube_wire(ax, C, DBLUE, lw=1.8)
# cluster edges K_f for two adjacent face qubits: front face (y=0) and
# right face (x=1), both camera-facing; their Z's meet on the shared
# edge qubit (1, 0, 0.5)
for f in [(0.5, 0.0, 0.5), (1.0, 0.5, 0.5)]:
    fx, fy, fz = f
    if fy == 0.0:                                    # front face: y normal
        nbrs = [(fx - 0.5, fy, fz), (fx + 0.5, fy, fz),
                (fx, fy, fz - 0.5), (fx, fy, fz + 0.5)]
    else:                                            # right face: x normal
        nbrs = [(fx, fy - 0.5, fz), (fx, fy + 0.5, fz),
                (fx, fy, fz - 0.5), (fx, fy, fz + 0.5)]
    for q in nbrs:
        ax.plot(*zip(f, q), color=BLUE, lw=2.4, zorder=11)
for p in edge_midpoints(C):                # 12 edge qubits (primal, black)
    dot(ax, p, PRIMAL, s=22)
for p in faces_of(C):                      # 6 face qubits (dual, red)
    dot(ax, p, DRED, s=34, ring=DRED)
shared = (1.0, 0.0, 0.5)                   # the exhibited cancelling pair
dot(ax, shared, PRIMAL, s=26, ring=DBLUE, zorder=13)
ax.scatter([C[0]], [C[1]], [C[2]], color=DBLUE, marker="s", s=26, zorder=12,
           depthshade=False)
ax.text(0.5, -0.15, 2.42, "$\\prod_{f\\in\\partial c} K_f"
        "\\;=\\;\\prod_{f\\in\\partial c} X_f$", color=DBLUE,
        fontsize=FS, ha="center", zorder=30)
ax.text(2.62, 0.0, 1.10, "$K_f = X_f\\prod_e Z_e$\n(two shown)", color=BLUE,
        fontsize=7.6, ha="left", zorder=30)
ax.text(0.5, -0.4, -0.72, "every cube edge borders two faces:\nthe $Z$'s on"
        " the edge qubits (black)\ncancel in pairs (ringed example)",
        color="0.25", fontsize=7.6, ha="center", zorder=30)

# ---------------------------------------------------------------- panel (b) --
ax = fig.add_subplot(132, projection="3d")
setup(ax, 2, 2, 2, "(b)  Dual cube check")
draw_grid(ax, 2, 2, 2)
V = (1, 1, 1)                              # dual cube centred ON this vertex
cube_shade(ax, V, GREEN, 0.10)
cube_wire(ax, V, GREEN, lw=1.8, ls=(0, (3.2, 1.8)))
# its six faces are the six primal edges incident to V: draw them thick
for d in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1),
          (0, 0, -1)]:
    q = (V[0] + d[0], V[1] + d[1], V[2] + d[2])
    ax.plot(*zip(V, q), color=PRIMAL, lw=2.2, zorder=9)
for p in faces_of(V):                      # 6 face qubits = primal qubits
    dot(ax, p, PRIMAL, s=34, ring=GREEN)
ax.scatter([V[0]], [V[1]], [V[2]], color=GREEN, marker="s", s=26, zorder=12,
           depthshade=False)
ax.text(1.0, 0.85, 2.42, "faces of the dual cell $=$ primal edges",
        color=GREEN, fontsize=FS, ha="center", zorder=30)
ax.text(1.0, -0.4, -0.72, "same product over the dual cell:\n$X$-parity of"
        " the six primal qubits\non the edges meeting the vertex",
        color="0.25", fontsize=7.6, ha="center", zorder=30)

# ---------------------------------------------------------------- panel (c) --
ax = fig.add_subplot(133, projection="3d")
setup(ax, 3, 2, 2, "(c)  Syndrome pairs")
draw_grid(ax, 3, 2, 2)
row = [(0.5, 0.5, 0.5), (1.5, 0.5, 0.5), (2.5, 0.5, 0.5)]
for c in row:
    cube_wire(ax, c, DBLUE, lw=1.4)
for c in (row[0], row[2]):                 # endpoint checks flip
    cube_shade(ax, c, ORANGE, 0.30)
    ax.scatter([c[0]], [c[1]], [c[2]], color=ORANGE, marker="s", s=46,
               zorder=12, depthshade=False)
ax.scatter([row[1][0]], [row[1][1]], [row[1][2]], color="0.45", marker="s",
           s=30, zorder=12, depthshade=False)
for e in [(1.0, 0.5, 0.5), (2.0, 0.5, 0.5)]:   # the phase-error chain
    dot(ax, e, DRED, s=34)
    ax.scatter([e[0]], [e[1]], [e[2]], marker="x", color=PRIMAL, s=90,
               linewidths=2.2, zorder=14, depthshade=False)
ax.text(1.5, -0.25, 2.42, "$Z$-error chain on shared face qubits",
        color=DRED, fontsize=FS, ha="center", zorder=30)
ax.text(1.5, -0.4, -0.72, "each error flips the two cubes sharing its\n"
        "face: interior checks are hit twice (silent),\nonly the chain's"
        " endpoint checks light up", color="0.25", fontsize=7.6,
        ha="center", zorder=30)

# ------------------------------------------------------------------- legend --
handles = [
    Line2D([0], [0], color=PRIMAL, marker="o", lw=0, ms=6,
           label="primal qubit (edge)"),
    Line2D([0], [0], color=DRED, marker="o", lw=0, ms=6,
           label="dual qubit (face)"),
    Line2D([0], [0], color=BLUE, lw=2.0, label="cluster edges"),
    Patch(facecolor=DBLUE, alpha=0.35, label="primal cube ($X$ syndrome)"),
    Patch(facecolor=GREEN, alpha=0.35, label="dual cube ($Z$ syndrome)"),
    Patch(facecolor=ORANGE, alpha=0.55, label="flipped check"),
    Line2D([0], [0], color=PRIMAL, marker="x", lw=0, ms=8, mew=2.2,
           label="phase ($Z$) error"),
]
fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8.4,
           frameon=False, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0,
           handlelength=1.4)
fig.subplots_adjust(left=0.0, right=1.0, top=0.96, bottom=0.10, wspace=0.0)
strip_text(fig, "cube_stabilizers")
finalize(fig, "cube_stabilizers")

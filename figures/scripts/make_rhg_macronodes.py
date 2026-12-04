"""CLEAN version of the appendix figure (paper figures/RHG_macronodes.pdf):
the RHG lattice unit cell built from macronodes. Writes
paper/figures/RHG_macronodes.pdf only.

The original plotting code is not in the repository, so the figure is
rebuilt from what it shows: the RHG unit cell (s1 = s2 = s3 = 1,
12 primal edge sites and 6 dual face sites); every site is a macronode
(yellow sphere) carrying one mode per CZ link, placed on the sphere towards
that neighbour (2 modes on a primal edge site, 4 on a dual face site); the
CZ links (blue) join modes of neighbouring macronodes.

Same treatment as the other lattice figures: no title, text typeset
by LaTeX with the manuscript's font setup (\\usepackage{times}) at the
caption size (9 pt), orthographic view, ticks at 0, 0.5, 1 placed evenly by
clean_util.regular_3d_ticklabels. The paper includes this figure at
0.75\\linewidth, so the cropped pdf is 0.75 of an APS column (183 pt) wide
and its text prints at exactly 9 pt.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D

# plotting3d applies the project rcParams on import; ours are set after it
from utils.plotting3d import primal_dual_G1_nearest_graph
from clean_util import regular_3d_ticklabels

FS = 9                                  # revtex \small = caption size
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    # "Computer Modern Roman" makes matplotlib add no font package of its
    # own ("Times" would load mathptmx); \usepackage{times} sets the text.
    "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{times}\usepackage{amsmath}",
    "font.size": FS, "legend.fontsize": FS,
    "figure.dpi": 100,
})

S = 1                                    # one unit cell
R_NODE = 0.065                           # macronode sphere radius
R_MODE = 0.75 * R_NODE                   # where the modes sit on it
YELLOW = "#f2ea6b"
G = primal_dual_G1_nearest_graph(S, S, S)
pos = {n: np.array(p, float) for n, p in nx.get_node_attributes(G, "pos").items()}
kind = nx.get_node_attributes(G, "kind")


def mode(n, m):
    """Position of the mode of macronode n that carries the link to m."""
    d = pos[m] - pos[n]
    return pos[n] + R_MODE * d / np.linalg.norm(d)


# canvas sized so the CROPPED pdf is 0.75 x one APS column (183 pt) wide
fig = plt.figure(figsize=(2.44, 2.44))
ax = fig.add_subplot(111, projection="3d")
ax.computed_zorder = False               # spheres < links < modes, fixed

# macronodes
u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 28), np.linspace(0, np.pi, 15))
sx, sy, sz = np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)
for n in G:
    x, y, z = pos[n]
    ax.plot_surface(x + R_NODE * sx, y + R_NODE * sy, z + R_NODE * sz,
                    color=YELLOW, alpha=0.5, linewidth=0, shade=False,
                    zorder=1)

# CZ links between modes of neighbouring macronodes
for a, b in G.edges():
    ax.plot(*zip(mode(a, b), mode(b, a)), color="blue", alpha=0.55, lw=0.7,
            zorder=2)

# modes: one per link, coloured by the macronode's sublattice
for n in G:
    pts = np.array([mode(n, m) for m in G[n]])
    ax.scatter(*pts.T, s=3.5, color="black" if kind[n] == "primal" else "red",
               depthshade=False, zorder=3)

ax.set_proj_type("ortho")              # no perspective: evenly placed ticks
ax.set_box_aspect((S, S, S))
pad = 1.15 * R_NODE                      # keep corner spheres inside the box
ax.set_xlim(-pad, S + pad); ax.set_ylim(-pad, S + pad); ax.set_zlim(-pad, S + pad)
ticks = [0, 0.5, 1]
TICK_LABELS = ["0", "0.5", "1"]
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.set_ticks(ticks)
    axis.set_ticklabels([""] * len(ticks))     # placed by hand below
    axis.set_tick_params(length=2, width=0.5)
ax.grid(False)

handles = [
    Line2D([], [], ls="", marker="o", ms=3, color="black", label="Primal"),
    Line2D([], [], ls="", marker="o", ms=3, color="red", label="Dual"),
    Line2D([], [], color="blue", alpha=0.55, lw=1.0, label="CZ"),
    Line2D([], [], ls="", marker="o", ms=7, color=YELLOW, alpha=0.8,
           label="Macronode"),
]
# above the cube, so it never covers a macronode
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.94),
           ncol=2, frameon=False, handletextpad=0.25, columnspacing=1.2,
           handlelength=1.2, borderaxespad=0.0)

fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
regular_3d_ticklabels(fig, ax, TICK_LABELS, FS)

# Label the macronode M0 of the circuit in the right panel (the dual face
# site at the centre of the front face, four modes) and its four
# neighbours M1-M4 (primal edge sites, two modes each). Labels are offset
# in screen points from the projected sphere centres, clear of the links.
from mpl_toolkits.mplot3d import proj3d
LABELS = {(0.5, 0.0, 0.5): (r"$M_0$", (-10, 9)),
          (0.0, 0.0, 0.5): (r"$M_1$", (-13, 0)),
          (0.5, 0.0, 1.0): (r"$M_2$", (-12, 5)),
          (1.0, 0.0, 0.5): (r"$M_3$", (12, -5)),
          (0.5, 0.0, 0.0): (r"$M_4$", (-13, 3))}
by_pos = {tuple(np.round(p, 3)): n for n, p in pos.items()}
fig.canvas.draw()
for xyz, (txt, off) in LABELS.items():
    assert xyz in by_pos, f"no macronode at {xyz}"
    x2, y2, _ = proj3d.proj_transform(*xyz, ax.get_proj())
    ax.annotate(txt, xy=(x2, y2), xycoords="data", xytext=off,
                textcoords="offset points", ha="center", va="center",
                fontsize=FS, zorder=10)

out = os.path.join(os.environ.get("MBQC_PAPER_FIG", os.path.join(REPO_ROOT, "paper", "figures")), "RHG_macronodes")
fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.02)

# log the text this figure leaves out (it goes into the caption instead)
os.makedirs(os.path.join(HERE, "removed_text"), exist_ok=True)
with open(os.path.join(HERE, "removed_text", "RHG_macronodes.txt"), "w") as f:
    f.write("[title] RHG lattice with Macronodes\n"
            "[ticks] 0.0, 0.2, ..., 1.0 on x/y/z -> 0, 0.5, 1 (all labels "
            "kept; corner labels slid apart along their axes)\n")
print("wrote", out + ".pdf")

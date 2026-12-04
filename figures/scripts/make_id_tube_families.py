"""CLEAN version: panel titles keep only their plain-text first line (the
weight/multiplicity equations are dropped) and the math tick labels are
removed; suptitle and legend are kept. Writes
paper/figures/id_tube_families.pdf.

Regenerate figures/id_tube_families.pdf — the two leading-order error
families of the defect-pair identity tube, one per readout sector.  With the
truncated checks at the time boundaries (utils/checks.py) a temporal chain
is flagged where it meets a time boundary, so only spatial families remain.

Conventions (matching the code and Secs. IV-V of the paper):
  X-bar = weight-4 star around one defect tube  -> worldsheet = CYLINDER (red)
  Z-bar = chain joining the two tubes           -> worldsheet = MEMBRANE (blue)
Family I corrupts the X-bar readout, family II the Z-bar readout.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from clean_util import strip_text, out_path, finalize, strip_3d_axis_text

L = 10.0          # tube length (z-layers)
SEP = 2.0         # tube separation (s_intra); tubes at x = -SEP/2, +SEP/2
RCYL = 0.45       # X-bar cylinder radius
XT1, XT2 = -SEP / 2, SEP / 2

RED = (0.86, 0.24, 0.22)
BLUE = (0.32, 0.55, 0.78)
GREEN = (0.16, 0.62, 0.22)

PANELS = [
    dict(key="I", sheet="cyl",
         title="Family I: spatial chain, tube to tube\n"
               r"flips $\bar{X}$ — weight $\lceil d_{\bar{X}}/2\rceil$, multiplicity $L$"),
    dict(key="II", sheet="mem",
         title="Family II: spatial loop around one tube\n"
               r"flips $\bar{Z}$ — weight $\lceil d_{\bar{Z}}/2\rceil$, multiplicity $L$"),
]


def draw_tubes(ax):
    for xt in (XT1, XT2):
        ax.plot([xt, xt], [0, 0], [0, L], color="k", lw=4.5, solid_capstyle="round")
        ax.scatter([xt, xt], [0, 0], [0, L], color="k", s=42)


def draw_cylinder(ax):
    th = np.linspace(0, 2 * np.pi, 40)
    zz = np.linspace(0, L, 12)
    TH, ZZ = np.meshgrid(th, zz)
    ax.plot_surface(XT1 + RCYL * np.cos(TH), RCYL * np.sin(TH), ZZ,
                    color=RED, alpha=0.22, linewidth=0, shade=False)
    for z in (0, L):
        ax.plot(XT1 + RCYL * np.cos(th), RCYL * np.sin(th), z,
                color=RED, alpha=0.75, lw=1.4)


def draw_membrane(ax):
    xx = np.linspace(XT1, XT2, 10)
    zz = np.linspace(0, L, 12)
    XX, ZZ = np.meshgrid(xx, zz)
    ax.plot_surface(XX, np.zeros_like(XX), ZZ,
                    color=BLUE, alpha=0.28, linewidth=0, shade=False)


def draw_chain(ax, key):
    if key == "I":                       # spatial chain between the tubes
        x = np.linspace(XT1, XT2, 8)
        ax.plot(x, 0 * x, 0 * x + L / 2, "-o", color=GREEN, lw=3.2, ms=5.5)
    elif key == "II":                    # spatial loop around tube 1
        th = np.linspace(0, 2 * np.pi, 24)
        r = 0.75
        ax.plot(XT1 + r * np.cos(th), r * np.sin(th), 0 * th + L / 2,
                "-o", color=GREEN, lw=3.2, ms=4.5)


fig = plt.figure(figsize=(9.4, 5.9))
fig.suptitle("Leading-order error families on the identity tube, by readout sector",
             fontsize=15, y=0.985)

removed = []
for i, spec in enumerate(PANELS):
    ax = fig.add_subplot(1, 2, i + 1, projection="3d")
    draw_tubes(ax)
    if spec["sheet"] == "cyl":
        draw_cylinder(ax)
    else:
        draw_membrane(ax)
    draw_chain(ax, spec["key"])
    head, _, eq = spec["title"].partition("\n")
    ax.set_title(head, fontsize=11.5, pad=-2)        # clean: no equation line
    removed.append(f"[title {spec['key']}] {eq}")
    ax.set_xlim(-1.9, 1.9); ax.set_ylim(-1.9, 1.9); ax.set_zlim(0, L)
    # clean: ticks kept, math tick labels dropped
    ax.set_xticks([XT1, XT2]); ax.set_xticklabels([])
    ax.set_yticks([0]); ax.set_yticklabels([])
    ax.set_zticks([0, L / 2, L]); ax.set_zticklabels([])
    ax.set_xlabel("x", labelpad=-4); ax.set_ylabel("y", labelpad=-6)
    ax.set_zlabel("z (time)", labelpad=-4)
    ax.view_init(elev=16, azim=-62)
    try:
        ax.set_box_aspect((1, 1, 1.15))
    except Exception:
        pass

handles = [
    Line2D([0], [0], color="k", lw=4.5, label="V-defect tube pair (encoded qubit)"),
    Patch(facecolor=RED, alpha=0.35,
          label=r"$\bar{X}$ worldsheet (cylinder swept by the 4-qubit star)"),
    Patch(facecolor=BLUE, alpha=0.40,
          label=r"$\bar{Z}$ worldsheet (membrane swept by the inter-tube chain)"),
    Line2D([0], [0], color=GREEN, lw=3.2, marker="o",
           label="minimum-weight error chain of the family"),
]
fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10.5,
           frameon=False, bbox_to_anchor=(0.5, 0.005))
fig.tight_layout(rect=(0, 0.10, 1, 0.94))
removed += strip_3d_axis_text(fig)
removed += ["[x ticks] -s_intra/2, +s_intra/2", "[y ticks] 0",
            "[z ticks] 0, L/2, L"]
strip_text(fig, "id_tube_families", extra=removed)
finalize(fig, "id_tube_families")

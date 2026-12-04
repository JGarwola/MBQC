"""Hand-drawn SKETCH version of Fig. 2, kept as a helper library: the paper's
Fig. 2 is drawn from the code by make_gate_geometry_lattice.py, which
imports the drawing helpers below. Running this script writes the sketch to
figures/gate_geometry_sketch.pdf (not a paper figure). All in-axes labels,
notes, subtitles and footers are removed (clean_util.strip_text); panel
titles and the legend are kept.

Regenerate figures/gate_geometry.pdf -- the defect-tube / braid geometry of
every logical-gate construction of Sec. V (Modeling MBQC with the RHG lattice
state), as schematic (2+1)D worldline diagrams with z = time.

Panel map (matching the subsections):
  (a) encoded qubit: primal defect-tube pair, X-bar 4-qubit star, Z-bar string;
      dual-encoded pair alongside (supports interchanged)
  (b) X-sector braided CNOT drawn after Fig. 4 of arXiv:2412.09781
      (Tournaire et al.): BOTH register qubits primal; a closed dual-defect
      ring wraps the CONTROL's lower tube before and after the control pair
      pinches shut/reopens, and sweeps once around the target's lower tube
      in between (geometry checked against the CNOT_compact_legacy d=6
      cells: control collar z=2 and z=7-8, bridges z=3/6, south rail out /
      north rail home around the target). The grey correlation-surface
      membrane shows X-bar_c in -> X-bar_c (x) X-bar_t out.
  (c) mixed-sublattice braid = both-sector CNOT (dual control winds primal
      target once)
  (d) dislocation Hadamard (both-strands, arch closure): half-cell cut over
      both tubes, core beyond them, converted lines closed into each other
      by a bulk dual arch, fresh pair whose creation bridge pierces the
      loop once, walk-back to home columns
  (e) rebit phase gate (dualized, arch closure): braid -- F-target
      dislocation-H on the I/R rebit -- braid
  (f) T by magic-state injection: U-shaped pair creation with the punctual
      qubit q* in the connector gap

Colour code (consistent across panels):
  black = primal (V) defect tube      green  = dual (F) defect worldline
  red   = X-bar support               blue   = Z-bar support
  gold dashed = braid link            orange = pinch / dislocation cut / H block
  purple dashed = dislocation core
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from clean_util import strip_text, out_path, finalize

PRIMAL = "#1a1a1a"
DUAL   = "#188a4a"
RED    = (0.86, 0.24, 0.22)     # X-bar (matches id_tube_families.pdf)
BLUE   = (0.32, 0.55, 0.78)     # Z-bar (matches id_tube_families.pdf)
GOLD   = "#c8901c"
ORANGE = "#e67e22"
PURPLE = "#8e44ad"
GRAY   = "0.78"

LW_TUBE = 4.6
FS_LAB  = 9.6
FS_SUB  = 8.7


# ---------------------------------------------------------------- helpers ---
# View direction for painter's-algorithm depth sorting. All worldlines are
# drawn as short segments whose zorder increases toward the camera, so a
# strand passing BEHIND a tube is genuinely occluded by it: the over/under
# crossing structure -- the actual content of a braid diagram -- renders
# correctly. Annotation layers (rings, notes, markers) live at zorder >= 20.
VIEW_ELEV, VIEW_AZIM = 16, -68
_e, _a = np.radians(VIEW_ELEV), np.radians(VIEW_AZIM)
VIEW = np.array([np.cos(_e) * np.cos(_a), np.cos(_e) * np.sin(_a), np.sin(_e)])

Z_ANNOT = 20.0    # floor for annotation zorders


def chaikin(pts, n=3):
    """Corner-cutting smoothing of an open polyline (endpoints preserved)."""
    P = [np.asarray(p, float) for p in pts]
    for _ in range(n):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            Q.append(0.75 * a + 0.25 * b)
            Q.append(0.25 * a + 0.75 * b)
        Q.append(P[-1])
        P = Q
    return np.array(P)


def chaikin_closed(pts, n=3):
    """Corner-cutting smoothing of a closed polygon (no endpoint artefacts)."""
    P = [np.asarray(p, float) for p in pts]
    for _ in range(n):
        Q = []
        m = len(P)
        for i in range(m):
            a, b = P[i], P[(i + 1) % m]
            Q.append(0.75 * a + 0.25 * b)
            Q.append(0.25 * a + 0.75 * b)
        P = Q
    P.append(P[0])
    return np.array(P)


def _resample(ax, P, step=0.30):
    """Insert points so no segment is longer than `step` in normalized
    (box-aspect) coordinates -- fine enough for per-segment depth sorting."""
    N = ax._norm
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(N(b) - N(a)) / step)))
        for k in range(1, n + 1):
            out.append(a + (b - a) * (k / n))
    return np.array(out)


def seg_draw(ax, P, color, lw, dz=0.0, **kw):
    """Draw a polyline as depth-sorted short segments (real occlusion).
    dz nudges the whole curve up/down within the depth band."""
    R = _resample(ax, np.asarray(P, float))
    for a, b in zip(R[:-1], R[1:]):
        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=color, lw=lw,
                solid_capstyle="round", solid_joinstyle="round",
                zorder=ax._zord((a + b) / 2) + dz, **kw)


def poly(ax, pts, color, lw, smooth=True, z=None, **kw):
    P = chaikin(pts) if smooth else np.array([np.asarray(p, float) for p in pts])
    seg_draw(ax, P, color, lw, **kw)


def tube(ax, x, y, z0, z1, color=PRIMAL, lw=LW_TUBE, z=None):
    seg_draw(ax, np.array([[x, y, z0], [x, y, z1]], float), color, lw)


def setup(ax, xr, yr, zr, title, zscale=1.0):
    ax.computed_zorder = False
    ax.set_axis_off()
    ax.set_xlim(*xr); ax.set_ylim(*yr); ax.set_zlim(*zr)
    aspect = (xr[1] - xr[0], yr[1] - yr[0], (zr[1] - zr[0]) * zscale)
    ax.set_box_aspect(aspect)
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)

    # normalized (box-aspect) coordinates + camera-depth zorder in [4, 16]
    lo = np.array([xr[0], yr[0], zr[0]], float)
    span = np.array([xr[1] - xr[0], yr[1] - yr[0], zr[1] - zr[0]], float)
    A = np.asarray(aspect, float)

    def _norm(p):
        return (np.asarray(p, float) - lo) / span * A
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1)
                        for k in (0, 1)], float) * A
    dvals = corners @ VIEW
    dmin, dmax = dvals.min(), dvals.max()

    def _zord(p):
        return 4.0 + 12.0 * ((_norm(p) @ VIEW) - dmin) / (dmax - dmin)
    ax._norm, ax._zord = _norm, _zord
    # faint frame box
    x0, x1 = xr; y0, y1 = yr; z0, z1 = zr
    for zk in (z0, z1):
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [zk] * 5,
                color=GRAY, lw=0.7, zorder=0)
    for xx, yy in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
        ax.plot([xx, xx], [yy, yy], [z0, z1], color=GRAY, lw=0.7, zorder=0)
    # time arrow on the front-left edge
    ax.quiver(x0, y0, z0, 0, 0, (z1 - z0) * 0.22, color="0.45",
              lw=1.1, arrow_length_ratio=0.18, zorder=1)
    ax.text(x0, y0, z0 + (z1 - z0) * 0.26, "z (time)", color="0.35",
            fontsize=7.8, ha="center", zorder=1)
    ax.set_title(title, fontsize=11.0, pad=-1)


def hplane(ax, xr, yr, z, color, alpha, zorder=2):
    xx, yy = np.meshgrid(np.linspace(*xr, 2), np.linspace(*yr, 2))
    ax.plot_surface(xx, yy, np.full_like(xx, float(z)), color=color,
                    alpha=alpha, linewidth=0, shade=False, zorder=zorder)


def ring_xy(ax, cx, cy, z, r, color=GOLD, lw=1.9, zorder=Z_ANNOT + 2):
    th = np.linspace(0, 2 * np.pi, 72)
    ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), np.full_like(th, float(z)),
            color=color, lw=lw, ls=(0, (3.2, 1.8)), zorder=zorder)


def note(ax, x, y, z, s, color, fs=FS_SUB, ha="left", zorder=Z_ANNOT + 4, **kw):
    ax.text(x, y, z, s, color=color, fontsize=fs, ha=ha, zorder=zorder, **kw)


def foot(ax, s):
    ax.text2D(0.5, -0.005, s, transform=ax.transAxes, ha="center",
              va="bottom", fontsize=FS_SUB, color="0.25")


# --------------------------------------------------------------- panel (a) --
def panel_encoding(ax):
    setup(ax, (0.0, 4.6), (0.9, 5.1), (0, 8),
          "(a)  encoded qubit: defect-tube pair", zscale=0.85)
    # primal pair
    tube(ax, 1, 2, 0, 8); tube(ax, 1, 4, 0, 8)
    # X-bar: 4 physical qubits on the links around the lower tube, at z=3
    loop = [(0.5, 1.5), (1.5, 1.5), (1.5, 2.5), (0.5, 2.5), (0.5, 1.5)]
    ax.plot([p[0] for p in loop], [p[1] for p in loop], [3.0] * 5,
            color=RED, lw=3.0, zorder=Z_ANNOT)
    star = [(1, 1.5), (1.5, 2), (1, 2.5), (0.5, 2)]
    ax.scatter([p[0] for p in star], [p[1] for p in star], [3.0] * 4,
               color=RED, s=30, edgecolor="white", linewidth=0.5,
               zorder=Z_ANNOT + 1)
    note(ax, 0.42, 1.3, 3.35, r"$\bar{X}$ star", RED, fs=9.5, ha="right")
    # Z-bar: string of qubits joining the two tubes, at z=5.5
    ax.plot([1, 1], [2, 4], [5.5, 5.5], color=BLUE, lw=3.2, zorder=Z_ANNOT)
    ys = np.linspace(2.33, 3.67, 3)
    ax.scatter([1] * 3, ys, [5.5] * 3, color=BLUE, s=30,
               edgecolor="white", linewidth=0.5, zorder=Z_ANNOT + 1)
    note(ax, 0.8, 1.85, 5.95, r"$\bar{Z}$ string", BLUE, fs=9.5, ha="right")
    # dual-encoded pair (half-integer offset)
    tube(ax, 3.2, 2.5, 0, 8, color=DUAL, lw=3.6)
    tube(ax, 3.2, 4.5, 0, 8, color=DUAL, lw=3.6)
    note(ax, 1.0, 2.9, -1.3, "primal-encoded", PRIMAL, ha="center", fs=FS_LAB)
    note(ax, 3.55, 3.5, -1.3,
         "dual-encoded\n" + r"($\bar{X}\leftrightarrow\bar{Z}$)",
         DUAL, ha="center", fs=FS_LAB)


# --------------------------------------------------------------- panel (b) --
GRAY_SURF = "0.55"


def cyl_z(ax, cx, cy, r, z0, z1, color=GRAY_SURF, alpha=0.30):
    """Translucent vertical cylinder (correlation-surface membrane sleeve)."""
    th = np.linspace(0, 2 * np.pi, 40)
    TH, ZZ = np.meshgrid(th, np.linspace(z0, z1, 2))
    ax.plot_surface(cx + r * np.cos(TH), cy + r * np.sin(TH), ZZ,
                    color=color, alpha=alpha, linewidth=0, shade=False,
                    zorder=3.0)


def cyl_axis(ax, p0, p1, r, color=GRAY_SURF, alpha=0.30):
    """Translucent cylinder along the general axis p0 -> p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u = p1 - p0
    L = np.linalg.norm(u); u = u / L
    a = np.array([0, 0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0, 0])
    v = np.cross(u, a); v = v / np.linalg.norm(v)
    w = np.cross(u, v)
    th = np.linspace(0, 2 * np.pi, 40)
    TH, TT = np.meshgrid(th, np.linspace(0, L, 2))
    P = (p0[:, None, None] + u[:, None, None] * TT
         + r * (v[:, None, None] * np.cos(TH) + w[:, None, None] * np.sin(TH)))
    ax.plot_surface(P[0], P[1], P[2], color=color, alpha=alpha, linewidth=0,
                    shade=False, zorder=3.0)


def mouth(ax, cx, cy, z, r, color=RED, lw=2.2):
    """X-bar ring at a membrane mouth, depth-sorted around its tube."""
    th = np.linspace(0, 2 * np.pi, 48)
    P = np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th),
                         np.full_like(th, float(z))])
    seg_draw(ax, P, color, lw, dz=0.2)


def panel_xsector_cnot(ax):
    """The benchmarked X-sector CNOT, drawn after Fig. 4 of arXiv:2412.09781:
    both register qubits primal; a closed dual-defect ring collars the
    CONTROL's lower tube below and above the pinch window (the control pair
    merges shut and reopens while the braid passes) and sweeps once around
    the target's lower tube in between; the grey membrane is the correlation
    surface X-bar_c -> X-bar_c X-bar_t, entering at the control's bottom
    mouth and leaving through both top mouths."""
    setup(ax, (-0.4, 5.6), (0.5, 5.1), (0, 10),
          "(b)  braided CNOT (both sectors)", zscale=0.75)
    z_close, z_open = 3.2, 6.5          # control pinch window
    # target pair (right): full height
    tube(ax, 4, 2, 0, 10, lw=5.2); tube(ax, 4, 4, 0, 10)
    # control pair (left): open until the merge, sealed in between, reopened
    for yc in (2, 4):
        tube(ax, 1, yc, 0, z_close); tube(ax, 1, yc, z_open, 10)
        ax.plot([1, 1], [yc, yc], [z_close, z_open], color=PRIMAL, lw=1.1,
                ls=(0, (1.5, 2.4)), alpha=0.55,
                zorder=ax._zord((1, yc, (z_close + z_open) / 2)))
    for zb in (z_close, z_open):        # the merge bridges (hole closed)
        seg_draw(ax, np.array([[1, 2, zb], [1, 4, zb]], float), ORANGE, 3.6,
                 dz=0.3)
        ax.scatter([1], [3], [zb], color=ORANGE, s=40, edgecolor="black",
                   linewidth=0.4, zorder=ax._zord((1, 3, zb)) + 0.5)
    # correlation-surface membrane (grey, as in the reference's Fig. 4):
    # sleeve up the control's lower tube (carried across the pinch by the
    # bridges), branching through the braid onto the target's lower tube
    cyl_z(ax, 1, 2, 0.50, 0.30, 9.70)               # X-bar_c in -> out
    cyl_axis(ax, (1, 2, 3.0), (4, 2, 4.9), 0.42)    # branch through the braid
    cyl_z(ax, 4, 2, 0.50, 4.90, 9.70)               # X-bar_t out
    mouth(ax, 1, 2, 0.30, 0.50)
    mouth(ax, 1, 2, 9.70, 0.50)
    mouth(ax, 4, 2, 9.70, 0.50)
    note(ax, 0.10, 1.40, 0.50, r"$\bar{X}_c^{\mathrm{in}}$", RED, fs=9.5,
         ha="right")
    note(ax, 0.10, 1.40, 9.75, r"$\bar{X}_c^{\mathrm{out}}$", RED, fs=9.5,
         ha="right")
    note(ax, 4.75, 1.45, 9.75, r"$\bar{X}_t^{\mathrm{out}}$", RED, fs=9.5)
    # closed dual-defect ring (smoothed from the CNOT_compact_legacy cells):
    # collar around the control's lower tube BELOW the pinch, south rail out
    # around the target's lower tube, north rail home, collar around the
    # control again ABOVE the pinch, closed by a riser on the control's west
    ring = chaikin_closed([
        (0.35, 2.00, 7.10),             # west riser (top)
        (0.35, 2.00, 2.50),             # west riser (bottom)
        (0.95, 1.30, 2.20),             # low collar: S of control tube
        (1.65, 1.90, 2.30),             #             E
        (1.15, 2.60, 2.50),             #             N
        (0.50, 2.30, 2.90),             #             back to W
        (1.20, 1.00, 3.40),             # exit SE while the control is shut
        (2.60, 0.75, 3.80),             # south rail out
        (4.10, 0.80, 4.10),
        (5.00, 1.40, 4.50),             # around the target's lower tube
        (5.10, 2.20, 5.00),
        (4.55, 2.70, 5.50),
        (3.00, 2.70, 5.90),             # north rail home
        (1.90, 2.60, 6.30),
        (1.15, 2.55, 6.60),             # high collar: N of control tube
        (1.65, 1.90, 6.90),             #              E
        (0.95, 1.30, 7.20),             #              S, closing at the riser
    ])
    seg_draw(ax, ring, DUAL, 3.8)
    ring_xy(ax, 4, 2, 4.85, 0.60)
    note(ax, 5.05, 1.25, 5.55, "link ×1", GOLD, fs=8.4)
    note(ax, -0.05, 2.05, 4.55, "closed\ndual ring", DUAL, fs=8.0, ha="right")
    note(ax, 0.35, 2.6, z_close - 0.85, "control closes", ORANGE, fs=7.8,
         ha="right")
    note(ax, 0.35, 2.6, z_open + 0.55, "…reopens", ORANGE, fs=7.8, ha="right")
    note(ax, 1.0, 3.1, -0.95, "control c (primal)", PRIMAL, ha="center",
         fs=FS_LAB)
    note(ax, 4.3, 3.0, -1.15, "target t (primal)", PRIMAL, ha="center",
         fs=FS_LAB)
    foot(ax, r"$\bar{X}_c\to\bar{X}_c\bar{X}_t$,"
             r"  $\bar{Z}_t\to\bar{Z}_c\bar{Z}_t$ : both sectors"
             "\n(ring kept clear of every hole)")


# --------------------------------------------------------------- panel (c) --
def panel_mixed_cnot(ax):
    setup(ax, (0.8, 6.2), (0.8, 4.2), (0, 6),
          "(c)  mixed-sublattice braid (both sectors)", zscale=1.05)
    # target = primal pair (the braided hole highlighted)
    tube(ax, 2, 2, 0, 6, lw=5.2); tube(ax, 2, 4, 0, 6)
    # control = dual pair; lower worldline winds the target hole once
    tube(ax, 5.5, 3.5, 0, 6, color=DUAL, lw=3.8)
    braid = [(5.5, 1.5, 0.25), (5.5, 1.5, 2.4),
             (1.5, 1.5, 2.5), (1.5, 1.5, 3.9),
             (1.5, 2.5, 4.4), (5.5, 2.5, 4.6), (5.5, 2.5, 6.0)]
    poly(ax, braid, DUAL, 3.8, z=6)
    ring_xy(ax, 2, 2, 3.3, 0.62)
    note(ax, 0.82, 1.15, 3.75, "link ×1", GOLD, fs=8.4)
    note(ax, 1.95, 3.05, -0.62, "target t (primal)", PRIMAL, ha="center",
         fs=FS_LAB)
    note(ax, 5.6, 2.4, -0.62, "control c (dual)", DUAL, ha="center", fs=FS_LAB)
    foot(ax, r"$\bar{X}_c\to\bar{X}_c\bar{X}_t$,"
             r"  $\bar{Z}_t\to\bar{Z}_c\bar{Z}_t$ : both sectors")


# --------------------------------------------------------------- panel (d) --
def panel_dislocation_h(ax):
    # BOTH-STRANDS variant, ARCH closure (Hadamard_dislocation_bothstrands
    # closure="arch"). The core sits BEYOND both holes (y_L = yhi + 1), so
    # BOTH defect tubes cross the slit and convert. The two converted
    # lines are CLOSED INTO EACH OTHER by a bulk F-arch (pair annihilation,
    # no tube touches the core). The x-separated fresh pair, whose
    # creation bridge pierces the closed loop once, inherits the state and
    # walks back to BOTH home columns in two stages above the arch.
    # Verified by verification/_dbg_hbothstrands_{walkback,pipeline}.py.
    setup(ax, (1.4, 5.6), (0.8, 5.6), (0, 9),
          "(d)  dislocation Hadamard (both-strands, arch)", zscale=0.88)
    # Drawn with the separation rule of the fault-tolerant settings
    # (fresh pair min(s_intra, 4) apart and clear of the arch plane,
    # walk-back clear above the arch top; diagnostics/ft/h_clearance.H_FT)
    zC, yL, zMV = 3.0, 5.0, 7.4
    # displaced half-space boundary: cut half-plane covers BOTH tubes
    # (y <= y_L = yhi + 1); core line beyond them (untouched by tubes)
    hplane(ax, (1.4, 5.6), (0.8, yL), zC, ORANGE, 0.13)
    ax.plot([1.4, 5.6], [yL, yL], [zC, zC], color=PURPLE, lw=2.4,
            ls=(0, (3, 1.6)), zorder=ax._zord((3.6, yL, zC)))
    note(ax, 5.45, yL, zC + 0.25, "core", PURPLE, fs=8.4)
    note(ax, 2.6, 1.4, 1.35, "cut: half-cell displacement\nabove (both tubes)",
         ORANGE, fs=7.8, ha="right")
    # worldlines: BOTH inputs convert at the cut
    tube(ax, 3, 2, 0, zC)                       # input lower (converts)
    tube(ax, 3, 4, 0, zC)                       # input upper (converts)
    # converted pair CLOSED into a single F-arch (pair annihilation): one
    # smooth dual curve joining the two tube tops through the bulk
    arch = [(3, 2, zC), (3.4, 2.15, 4.4), (3.45, 2.35, 5.4),
            (3.45, 3.0, 5.95), (3.45, 3.65, 5.4), (3.4, 3.85, 4.4),
            (3, 4, zC)]
    poly(ax, arch, DUAL, 3.6, z=6)
    # fresh pair: X-SEPARATED at (x_t, ymid)/(x_t+1, ymid); its creation
    # bridge pierces the arch loop once; two-stage walk-back above the
    # arch returns the qubit to BOTH home columns
    poly(ax, [(2.0, 3, 4.0), (2.0, 3, zMV), (2.0, 2, zMV), (3, 2, zMV),
              (3, 2, 9)],
         PRIMAL, LW_TUBE, z=5)                  # fresh A: south, then east
    poly(ax, [(4.6, 3, 4.0), (4.6, 3, zMV), (4.6, 4, zMV), (3, 4, zMV),
              (3, 4, 9)],
         PRIMAL, LW_TUBE, z=5)                  # fresh B: north, then west
    seg_draw(ax, np.array([[2.0, 3, 4.0], [4.6, 3, 4.0]], float), "0.55", 2.0)
    ring_xy(ax, 3.45, 3, 4.02, 0.34)
    note(ax, 2.5, 2.2, 4.6, "creation bridge\npierces the loop ×1", GOLD,
         fs=7.8, ha="right")
    note(ax, 5.45, 3.4, 5.6, "closed F-arch\n(pair annihilation)", DUAL,
         fs=7.8, ha="left")
    note(ax, 4.3, 4.95, 7.9, "walk-back to\nhome columns", "0.3", fs=7.8)
    note(ax, 2.55, 1.6, 0.35, "in", "0.3", fs=8.2)
    note(ax, 2.68, 1.45, 8.3, r"out $=\bar{H}\,|\psi\rangle$", "0.3", fs=8.2,
         ha="right")
    foot(ax, "surfaces cross $W$ with sublattice type\n"
             r"exchanged:  $\bar{X}\to\bar{Z}$,  $\bar{Z}\to\bar{X}$")


# --------------------------------------------------------------- panel (e) --
def panel_rebit_s_original(ax):
    # Alternative panel, not used in the figure: the rebit S with
    # j F-encoded and I/R V-encoded (the figure uses panel_rebit_s).
    setup(ax, (0.8, 6.2), (0.8, 4.2), (0, 13),
          "(e)  rebit phase gate: braid–$\\bar{H}$–braid", zscale=0.62)
    # I/R rebit = primal pair (target of both CNOTs)
    tube(ax, 2, 2, 0, 13, lw=5.0); tube(ax, 2, 4, 0, 13)
    # computational rebit j = dual pair; lower strand braids twice
    tube(ax, 5.5, 3.5, 0, 13, color=DUAL, lw=3.6)
    strand = [(5.5, 1.5, 0.3), (5.5, 1.5, 1.6),
              (1.5, 1.5, 1.7), (1.5, 1.5, 3.0),
              (1.5, 2.5, 3.4), (5.5, 2.5, 3.6), (5.5, 2.5, 8.9),
              (1.5, 2.5, 9.1), (1.5, 2.5, 10.3),
              (1.5, 1.5, 10.7), (5.5, 1.5, 10.9), (5.5, 1.5, 12.7)]
    poly(ax, strand, DUAL, 3.6, z=6)
    ring_xy(ax, 2, 2, 2.55, 0.58); ring_xy(ax, 2, 2, 9.95, 0.58)
    # dislocation-H block on the I/R rebit between the braids
    bx = (1.25, 2.75); by = (1.3, 4.7); bz = (5.9, 7.1)
    faces = []
    for z in bz:
        faces.append([(bx[0], by[0], z), (bx[1], by[0], z),
                      (bx[1], by[1], z), (bx[0], by[1], z)])
    for y in by:
        faces.append([(bx[0], y, bz[0]), (bx[1], y, bz[0]),
                      (bx[1], y, bz[1]), (bx[0], y, bz[1])])
    ax.add_collection3d(Poly3DCollection(faces, facecolor=ORANGE, alpha=0.10,
                                         edgecolor=ORANGE, linewidth=0.7,
                                         zorder=3))
    note(ax, 2.95, 4.8, 6.3, r"$\bar{H}$ (dislocation)", ORANGE, fs=8.8)
    note(ax, 1.5, 2.45, -0.55, "I/R (primal)", PRIMAL, ha="center", fs=8.8)
    note(ax, 4.65, 1.35, 6.9, "j (dual)", DUAL, ha="center", fs=8.8)
    foot(ax, r"$\bar{S}^{\mathrm{RE}}=\mathrm{CNOT}\cdot\mathrm{CZ}$ :"
             " braid, $\\bar{H}_{I/R}$, braid\n"
             r"(final $\bar{H}$ absorbed into the readout)")


def panel_rebit_s_displaced(ax):
    # Alternative panel, not used in the figure (the figure uses the
    # arch-closure panel_rebit_s): the single-strand dualized S. Only
    # the LOWER I/R tube converts (dual cut y_L = ylo+1/2). The converted
    # primal staple annihilates by a jog onto the core, and the I/R state
    # teleports to a DISPLACED fresh pair at x_a+1 (anchors move; braid#2
    # winds the fresh hole through its gap row).
    setup(ax, (0.8, 6.2), (0.8, 4.2), (0, 13),
          "(e)  rebit phase gate (dualized): braid–$\\bar{H}^{F}$–braid",
          zscale=0.62)
    zC = 6.0
    # I/R rebit = DUAL pair (control of both CNOTs): the upper partner
    # runs full height; the lower tube ends AT the dual cut
    tube(ax, 2, 3.5, 0, 13, color=DUAL, lw=3.8)      # partner (upper)
    tube(ax, 2, 1.5, 0, zC, color=DUAL, lw=3.8)      # lower: to the cut
    # dual cut: half-plane over the lower hole only (y <= y_L = 2.5),
    # core line at y_L
    hplane(ax, (1.2, 4.2), (0.8, 2.5), zC, ORANGE, 0.13)
    ax.plot([1.2, 4.2], [2.5, 2.5], [zC, zC], color=PURPLE, lw=2.2,
            ls=(0, (3, 1.6)), zorder=ax._zord((2.7, 2.5, zC)))
    note(ax, 4.25, 2.5, zC + 0.2, "core", PURPLE, fs=8.0)
    note(ax, 1.15, 1.0, 4.3, "cut: half-cell\n(lower hole only)", ORANGE,
         fs=7.6, ha="right")
    # converted PRIMAL staple above the cut: V-leg up at x_a, bridge,
    # V-leg down at x_a+1, jog terminating ON the core (annihilation)
    staple = [(2, 1.5, zC), (2.5, 2, zC + 0.6), (2.5, 2, 7.6),
              (3, 2, 8.05), (3.5, 2, 7.6), (3.5, 2, 6.5),
              (3.5, 2.5, zC + 0.08)]
    poly(ax, staple, PRIMAL, 3.2, z=6)
    note(ax, 1.05, 2.9, 7.75, "V-staple jogs\nonto the core", "0.3",
         fs=7.6, ha="right")
    # fresh displaced dual pair (x_a+1, holes at ylo-+1/2): its creation
    # U-bridge threads the staple loop once -- the teleport linkage
    tube(ax, 3, 1.5, 6.9, 13, color=DUAL, lw=3.8)
    tube(ax, 3, 2.5, 6.9, 13, color=DUAL, lw=3.8)
    seg_draw(ax, np.array([[3, 1.5, 6.9], [3, 2.5, 6.9]], float), DUAL, 2.0)
    ring_xy(ax, 3, 2, 6.92, 0.30)
    note(ax, 1.05, 1.0, 6.25, "creation bridge\nthreads staple ×1", GOLD,
         fs=7.6, ha="right")
    # computational rebit j = PRIMAL pair at home (x_j, ylo/yhi); the
    # lower strand braids twice: braid#1 dips south (y=1), winds the
    # LOWER I/R hole (2,1.5); braid#2 enters along the fresh gap row
    # (y=2), winds the LOWER fresh hole (3,1.5), exits south, climbs home
    tube(ax, 5, 4, 0, 13, lw=5.0)
    strand = [(5, 2, 0.3), (5, 2, 1.1), (5, 1, 1.5),
              (1.5, 1, 1.7), (1.5, 1, 3.0),
              (1.5, 2, 3.4), (5, 2, 3.7), (5, 2, 9.2),
              (2.4, 2, 9.4), (2.4, 2, 10.7),
              (2.4, 1, 11.1), (5, 1, 11.4), (5, 2, 11.8), (5, 2, 12.7)]
    poly(ax, strand, PRIMAL, 4.6, z=6)
    ring_xy(ax, 2, 1.5, 2.55, 0.58)                  # braid#1 link (I/R lo)
    ring_xy(ax, 3, 1.5, 10.45, 0.58)                 # braid#2 link (fresh lo)
    note(ax, 1.5, 2.2, -0.55, "I/R (dual)", DUAL, ha="center", fs=8.8)
    note(ax, 5.35, 1.6, 0.4, "j (primal)", PRIMAL, fs=8.8)
    note(ax, 1.05, 0.9, 12.15, "fresh pair ($x_a{+}1$)\n= I/R out", DUAL,
         fs=7.6, ha="right")
    foot(ax, r"$\bar{S}^{\mathrm{RE}}=\bar{H}_j\,$braid$\,\bar{H}^{F}_{I/R}"
             r"\,$braid$\,\bar{H}_j$ ; dual = control"
             "\n"
             r"(outer $\bar{H}$'s absorbed into the I/O frame)")


def panel_rebit_s(ax):
    # DUALIZED rebit S, ARCH closure (stim-verified by
    # verification/rebit_s_dual_arch_composite.py; model emitter
    # S_rebit_dual(closure="arch")). j is PRIMAL and the shared I/R rebit
    # is permanently DUAL. The F-target dislocation-H mirrors the
    # both-strands arch Hadamard of panel (d). The dual cut covers BOTH
    # I/R tubes (core beyond both holes, never touched). The two converted
    # PRIMAL legs are closed into each other by a bulk arch (pair
    # annihilation). The X-separated fresh dual pair pierces the closed
    # loop once and WALKS BACK to both home columns (no anchor move).
    # Braid#1 winds the lower I/R hole below the H. Braid#2 is its exact
    # N/S mirror, winding the SAME home hole above.
    setup(ax, (0.8, 6.2), (0.8, 4.7), (0, 13),
          "(e)  rebit phase gate (dualized, arch $\\bar{H}^{F}$)",
          zscale=0.62)
    zC, yL, zMV = 4.6, 4.3, 8.0
    # I/R rebit = DUAL pair: BOTH tubes end at the cut
    tube(ax, 2, 1.5, 0, zC, color=DUAL, lw=3.8)
    tube(ax, 2, 3.5, 0, zC, color=DUAL, lw=3.8)
    # dual cut: half-plane over BOTH holes (y <= y_L, beyond them);
    # core line at y_L — never touched by any tube
    hplane(ax, (1.2, 4.2), (0.8, yL), zC, ORANGE, 0.13)
    ax.plot([1.2, 4.2], [yL, yL], [zC, zC], color=PURPLE, lw=2.2,
            ls=(0, (3, 1.6)), zorder=ax._zord((2.7, yL, zC)))
    note(ax, 4.25, yL, zC + 0.2, "core", PURPLE, fs=8.0)
    note(ax, 3.3, 0.85, 2.5, "cut: half-cell\n(both tubes)", ORANGE,
         fs=7.6, ha="left")
    # both converted PRIMAL lines closed into each other by a bulk arch
    # (pair annihilation — the dual mirror of panel (d)'s F-arch)
    arch = [(2, 1.5, zC), (2.5, 2, 5.5), (2.5, 2, 6.4),
            (2.5, 2.4, 7.0), (2.5, 2.9, 7.25), (2.5, 3.4, 7.0),
            (2.5, 3.8, 6.4), (2.5, 3.8, 5.5), (2, 3.5, zC)]
    poly(ax, arch, PRIMAL, 3.2, z=6)
    note(ax, 1.05, 1.0, 7.2, "closed V-arch\n(pair annihilation)", "0.3",
         fs=7.6, ha="right")
    # fresh dual pair, X-separated at ymid: creation bridge pierces the
    # arch loop once, then two-stage walk-back to BOTH home columns
    poly(ax, [(2, 2.65, 6.0), (2, 2.65, zMV), (2, 1.5, zMV), (2, 1.5, 13)],
         DUAL, 3.8, z=5)                       # fresh A: slide south, home
    poly(ax, [(3.2, 2.65, 6.0), (3.2, 2.65, zMV), (3.2, 3.5, zMV),
              (2, 3.5, zMV), (2, 3.5, 13)],
         DUAL, 3.8, z=5)                       # fresh B: north, west, home
    seg_draw(ax, np.array([[2, 2.65, 6.0], [3.2, 2.65, 6.0]], float),
             DUAL, 2.0)
    ring_xy(ax, 2.5, 2.65, 6.02, 0.30)
    note(ax, 1.05, 1.0, 5.7, "creation bridge\npierces the loop ×1", GOLD,
         fs=7.6, ha="right")
    note(ax, 1.05, 1.0, 8.7, "walk-back to\nhome columns", "0.3",
         fs=7.6, ha="right")
    # computational rebit j = PRIMAL pair; the lower strand braids the
    # SAME I/R home hole (2,1.5) twice: braid#1 below the H, braid#2 =
    # its N/S mirror above the walk-back
    tube(ax, 5, 4, 0, 13, lw=5.0)
    strand = [(5, 2, 0.3), (5, 2, 0.9), (5, 1, 1.3),
              (1.5, 1, 1.5), (1.5, 1, 2.5),
              (1.5, 2, 2.9), (5, 2, 3.2), (5, 2, 8.8),
              (1.5, 2, 9.1), (1.5, 2, 10.1),
              (1.5, 1, 10.5), (5, 1, 10.8), (5, 2, 11.2), (5, 2, 12.7)]
    poly(ax, strand, PRIMAL, 4.6, z=6)
    ring_xy(ax, 2, 1.5, 1.95, 0.58)             # braid#1 link (I/R lo)
    ring_xy(ax, 2, 1.5, 9.6, 0.58)              # braid#2 link (same hole)
    note(ax, 1.5, 2.2, -0.55, "I/R (dual)", DUAL, ha="center", fs=8.8)
    note(ax, 5.35, 1.6, 0.4, "j (primal)", PRIMAL, fs=8.8)
    foot(ax, r"$\bar{S}^{\mathrm{RE}}=\bar{H}_j\,$braid$\,\bar{H}^{F}_{I/R}"
             r"\,$braid$\,\bar{H}_j$ ; dual = control"
             "\n"
             r"(I/R returns home; outer $\bar{H}$'s absorbed)")


# --------------------------------------------------------------- panel (f) --
def panel_injection(ax):
    setup(ax, (0.6, 3.8), (0.8, 5.2), (0, 8),
          "(f)  $\\bar{T}$: magic-state injection", zscale=0.85)
    hplane(ax, (0.6, 3.8), (0.8, 5.2), 1.0, "0.5", 0.06)
    # U-shaped pair creation: connector chain runs up from the lower hole,
    # with the 1-qubit gap (q*) at the TOPMOST link, adjacent to the upper
    # hole (verified template: gap at y = yhi - 0.5; no material above q*)
    tube(ax, 2, 2, 1, 8); tube(ax, 2, 4, 1, 8)
    seg_draw(ax, np.array([[2, 2.0, 1], [2, 3.35, 1]], float), PRIMAL, 3.4)
    ax.scatter([2], [3.65], [1], color=GOLD, s=120, marker="*",
               edgecolor="black", linewidth=0.5, zorder=Z_ANNOT + 1)
    note(ax, 2.2, 3.85, 0.3, r"$q^{\star}$", GOLD, fs=11)
    ax.quiver(2, 3.65, 1.3, 0, 0, 1.7, color=RED, lw=1.6,
              arrow_length_ratio=0.16, zorder=Z_ANNOT)
    note(ax, 2.35, 4.55, 3.35,
         "measure $q^{\\star}$ in $(X{-}Y)/\\sqrt{2}$\n"
         r"$\Rightarrow |\bar{A}\rangle$ teleports in", RED, fs=8.2)
    note(ax, 0.85, 1.15, 6.5, "topological\nprotection", "0.3", fs=7.8)
    note(ax, 2.45, 4.85, 0.85, "creation plane:\ndistance 1 at $q^{\\star}$",
         "0.35", fs=7.8)
    foot(ax, r"$(q^{\star},\,\mathrm{logical})$ = Bell pair $\Rightarrow$ any"
             " state injects;\npurify by 15-to-1 distillation")


# ------------------------------------------------------------------ figure --
def main():
    fig = plt.figure(figsize=(11.6, 8.6))
    panels = [panel_encoding, panel_xsector_cnot, panel_mixed_cnot,
              panel_dislocation_h, panel_rebit_s, panel_injection]
    for i, fn in enumerate(panels):
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        fn(ax)

    handles = [
        Line2D([0], [0], color=PRIMAL, lw=4.2, label="primal (V) defect tube"),
        Line2D([0], [0], color=DUAL, lw=3.4, label="dual (F) defect tube"),
        Line2D([0], [0], color=RED, lw=2.8, label=r"$\bar{X}$ support"),
        Line2D([0], [0], color=BLUE, lw=2.8, label=r"$\bar{Z}$ support"),
        Patch(facecolor=GRAY_SURF, alpha=0.35, label="correlation surface"),
        Line2D([0], [0], color=GOLD, lw=1.9, ls=(0, (3.2, 1.8)), label="braid link"),
        Line2D([0], [0], color=ORANGE, marker="o", lw=0, ms=7, label="tube pinch"),
        Patch(facecolor=ORANGE, alpha=0.25, label="dislocation cut / $\\bar{H}$ region"),
        Line2D([0], [0], color=PURPLE, lw=2.2, ls=(0, (3, 1.6)), label="dislocation core"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9.5,
               frameon=False, bbox_to_anchor=(0.5, 0.0), columnspacing=1.4,
               handlelength=1.9)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.085,
                        wspace=0.02, hspace=0.18)
    import os
    import clean_util
    clean_util.PAPER_FIG = os.path.join(clean_util.REPO_ROOT, "figures")
    strip_text(fig, "gate_geometry_sketch")
    finalize(fig, "gate_geometry_sketch")


if __name__ == "__main__":
    main()

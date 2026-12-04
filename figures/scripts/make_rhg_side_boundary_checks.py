"""CLEAN version: all in-axes labels, notes, subtitles and footers removed
(clean_util.strip_text); panel titles and the legend are kept. Writes
paper/figures/rhg_side_boundary_checks.pdf.

RHG lattice at a side boundary (y = 0): the two-sector asymmetry.

Four panels (endorsed dislocation_lattice.py style):

(a) The window cuts on INTEGER planes: the face is a cell-BOUNDARY plane
    of the primal lattice (primal cubes end flush, weight-6 to the last
    layer) and simultaneously a cell-CENTRE plane of the dual lattice
    (dual cubes are bisected; their centres -- open red squares -- lie IN
    the face). This alignment is the root of everything below.

(b) A dual-sector string terminating at the face exits through the
    boundary FACE of the last primal cube (2/6 flipped -> silent); the
    endpoint check would be centred outside where its qubits never
    existed. Openness is GEOMETRIC -- no convention can close it.

(c) A primal-sector string terminates ON a dual-cube centre lying in the
    face: the weight-5 truncated check there flips odd (1/5) and the decoder
    uses it (utils/checks.py), so the endpoint is detected. The wall is
    closed for primal strings.

(d) Defect tubes: a dual (F) tube's tunnel of dropped primal cubes
    continues into the never-existing outside cubes; where a primal (V)
    tube meets the wall, the in-face cube has a removed face and is no
    check (its residual Z-legs land on X-measured qubits), so the tube end
    is a boundary of the matching graph.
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
DRED   = "#c0392b"          # dual qubits / dual lattice
BLUE   = (0.32, 0.55, 0.78) # cluster NN edges
ORANGE = "#e67e22"          # the side boundary face / skipped wall check
PURPLE = "#8e44ad"          # error string
YELLOW = "#f1c40f"          # flipped check (syndrome)
GRAYWF = "0.72"
GHOST  = "0.62"             # no check (outside the lattice or not a stabilizer)
FS_LAB = 8.6

VIEW_ELEV, VIEW_AZIM = 22, -55
_e, _a = np.radians(VIEW_ELEV), np.radians(VIEW_AZIM)
VIEW = np.array([np.cos(_e) * np.cos(_a), np.cos(_e) * np.sin(_a), np.sin(_e)])


def _resample(ax, P, step=0.30):
    N = ax._norm
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(N(b) - N(a)) / step)))
        for k in range(1, n + 1):
            out.append(a + (b - a) * (k / n))
    return np.array(out)


def seg_draw(ax, P, color, lw, dz=0.0, **kw):
    R = _resample(ax, np.asarray(P, float))
    for a, b in zip(R[:-1], R[1:]):
        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=color, lw=lw,
                solid_capstyle="round", solid_joinstyle="round",
                zorder=ax._zord((a + b) / 2) + dz, **kw)


def dot(ax, p, color, s=26, dz=0.6):
    ax.scatter([p[0]], [p[1]], [p[2]], color=color, s=s, edgecolor="white",
               linewidth=0.4, zorder=ax._zord(p) + dz)


def ring(ax, p, color=PURPLE, s=120, dz=1.2, lw=1.6):
    ax.scatter([p[0]], [p[1]], [p[2]], s=s, facecolors="none",
               edgecolors=color, linewidths=lw, zorder=ax._zord(p) + dz)


def cross(ax, p, color, s=55, dz=1.6, lw=2.0):
    ax.scatter([p[0]], [p[1]], [p[2]], marker="x", s=s, color=color,
               linewidths=lw, zorder=ax._zord(p) + dz)


def sq(ax, p, color=DRED, s=30, dz=0.8, lw=1.1):
    ax.scatter([p[0]], [p[1]], [p[2]], marker="s", s=s, facecolors="none",
               edgecolors=color, linewidths=lw, zorder=ax._zord(p) + dz)


def note(ax, x, y, z, s, color, fs=7.8, ha="left", zorder=30, **kw):
    ax.text(x, y, z, s, color=color, fontsize=fs, ha=ha, zorder=zorder, **kw)


def foot(ax, s):
    ax.text2D(0.5, -0.015, s, transform=ax.transAxes, ha="center",
              va="bottom", fontsize=8.2, color="0.25")


def subtitle(ax, s, color="0.35"):
    ax.text2D(0.5, 0.925, s, transform=ax.transAxes, ha="center",
              va="top", fontsize=8.6, color=color, style="italic")


def setup(ax, xr, yr, zr, title):
    ax.computed_zorder = False
    ax.set_axis_off()
    ax.set_xlim(*xr); ax.set_ylim(*yr); ax.set_zlim(*zr)
    aspect = (xr[1] - xr[0], yr[1] - yr[0], zr[1] - zr[0])
    ax.set_box_aspect(aspect)
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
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
    ax.set_title(title, fontsize=10.0, y=0.985)


def bonds(nx, ny, nz):
    out = []
    for i in range(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                a = (i, j, k)
                for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    b = (i + d[0], j + d[1], k + d[2])
                    if b[0] <= nx and b[1] <= ny and b[2] <= nz:
                        out.append((np.array(a, float), np.array(b, float)))
    return out


def cube_edges(c0, c1):
    (x0, y0, z0), (x1, y1, z1) = c0, c1
    V = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    idx = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
           (0, 4), (1, 5), (2, 6), (3, 7)]
    return [(np.array(V[a], float), np.array(V[b], float)) for a, b in idx]


def cube_faces(c0, c1):
    (x0, y0, z0), (x1, y1, z1) = np.asarray(c0, float), np.asarray(c1, float)
    faces = []
    for zf in (z0, z1):
        faces.append([(x0, y0, zf), (x1, y0, zf), (x1, y1, zf), (x0, y1, zf)])
    for yf in (y0, y1):
        faces.append([(x0, yf, z0), (x1, yf, z0), (x1, yf, z1), (x0, yf, z1)])
    for xf in (x0, x1):
        faces.append([(xf, y0, z0), (xf, y1, z0), (xf, y1, z1), (xf, y0, z1)])
    return faces


def draw_cube(ax, centre, color, lw=1.3, dz=0.4, ls="-", fill=None,
              fill_alpha=0.14):
    c = np.asarray(centre, float)
    c0, c1 = c - 0.5, c + 0.5
    if fill is not None:
        ax.add_collection3d(Poly3DCollection(
            cube_faces(c0, c1), facecolor=fill, alpha=fill_alpha,
            edgecolor="none", zorder=20))
    kw = {} if ls == "-" else {"ls": ls}
    for a, b in cube_edges(c0, c1):
        seg_draw(ax, np.array([a, b]), color, lw, dz=dz, **kw)


def draw_prism(ax, c0, c1, color, alpha=0.16, lw=1.0, dz=0.5, zorder=18):
    ax.add_collection3d(Poly3DCollection(
        cube_faces(c0, c1), facecolor=color, alpha=alpha,
        edgecolor="none", zorder=zorder))
    for a, b in cube_edges(tuple(c0), tuple(c1)):
        seg_draw(ax, np.array([a, b]), color, lw, dz=dz)


def boundary_plane(ax, xr, zr, y=0.0, alpha=0.16):
    xx, zz = np.meshgrid(np.linspace(xr[0], xr[1], 2),
                         np.linspace(zr[0], zr[1], 2))
    ax.plot_surface(xx, np.full_like(xx, y - 0.02), zz, color=ORANGE,
                    alpha=alpha, linewidth=0, shade=False, zorder=1)


def face_qubits_of_cube(c):
    cx, cy, cz = c
    return [(cx - 0.5, cy, cz), (cx + 0.5, cy, cz),
            (cx, cy - 0.5, cz), (cx, cy + 0.5, cz),
            (cx, cy, cz - 0.5), (cx, cy, cz + 0.5)]


# --------------------------------------------------------------- panel (a) --
def panel_lattice(ax):
    setup(ax, (-0.4, 2.9), (-1.0, 2.4), (-0.3, 3.6),
          "(a)  The face cuts the two sublattices differently")
    subtitle(ax, "primal cell-BOUNDARY plane $=$ dual cell-CENTRE plane")
    boundary_plane(ax, (-0.25, 2.25), (-0.25, 3.25))
    for a, b in bonds(2, 2, 3):
        seg_draw(ax, np.array([a, b]), GRAYWF, 0.8, dz=-0.5)

    E, F = [], []
    for i in range(2):
        for k in range(4):
            E.append((i + 0.5, 0.0, float(k)))
    for i in range(3):
        for k in range(3):
            E.append((float(i), 0.0, k + 0.5))
    for i in range(2):
        for k in range(3):
            F.append((i + 0.5, 0.0, k + 0.5))
    for f in F:
        for d in ((0.5, 0, 0), (-0.5, 0, 0), (0, 0, 0.5), (0, 0, -0.5)):
            q = np.array([f[0] + d[0], f[1] + d[1], f[2] + d[2]])
            seg_draw(ax, np.array([np.array(f), q]), BLUE, 1.0, dz=0.2)
    for f in F:
        seg_draw(ax, np.array([[f[0], -0.5, f[2]], [f[0], 0.5, f[2]]]),
                 DRED, 0.9, dz=0.1, ls=(0, (2.6, 1.8)))
    for p in E:
        dot(ax, np.array(p), PRIMAL, s=20)
    for p in F:
        dot(ax, np.array(p), DRED, s=22)

    # dual-cube centres lying IN the face plane (integer vertices)
    for i in range(3):
        for k in range(4):
            sq(ax, (float(i), 0.0, float(k)), s=26, lw=0.9)
    # one dual cell bisected by the face; its centre emphasized
    for a, b in cube_edges((0.5, -0.5, 1.5), (1.5, 0.5, 2.5)):
        seg_draw(ax, np.array([a, b]), DRED, 1.1, dz=0.3, ls=(0, (2.6, 1.8)))
    sq(ax, (1.0, 0.0, 2.0), s=64, lw=1.5, dz=1.2)

    note(ax, 0.1, -0.95, -0.55, "side boundary face $y=0$", ORANGE,
         fs=FS_LAB, ha="center")
    note(ax, 2.42, 0.0, 2.85, "primal (edge) qubits\nlie IN the face",
         PRIMAL, fs=7.6)
    note(ax, 2.42, 0.0, 1.5, "outermost dual (face)\nqubits lie IN the face",
         DRED, fs=7.6)
    note(ax, 2.42, 0.0, 0.35, "□ = dual-cube CENTRES\nlie IN the "
         "face", DRED, fs=7.6)
    note(ax, 0.15, -0.75, 2.95, "dual cell bisected;\nits centre "
         "(■) in the face", DRED, fs=7.6, ha="center")
    foot(ax, "the window cuts on integer planes: primal cubes end flush "
             "(weight-6),\ndual cubes are bisected (weight-5) — the root "
             "of the asymmetry")


# --------------------------------------------------------------- panel (b) --
def panel_primal_cubes(ax):
    setup(ax, (-0.2, 3.2), (-1.7, 3.0), (-0.3, 3.6),
          "(b)  Dual string exits through a cube face")
    subtitle(ax, "openness is GEOMETRIC — no outside check can exist",
             DRED)
    boundary_plane(ax, (-0.1, 3.1), (-0.1, 3.1))
    for a, b in bonds(3, 3, 3):
        seg_draw(ax, np.array([a, b]), GRAYWF, 0.7, dz=-0.5)

    col_x, col_z = 1.5, 1.5
    draw_cube(ax, (col_x, -0.5, col_z), GHOST, lw=1.1, dz=0.5,
              ls=(0, (2.2, 2.0)))
    draw_cube(ax, (col_x, 0.5, col_z), "0.35", lw=1.4, dz=0.4)
    draw_cube(ax, (col_x, 1.5, col_z), "0.35", lw=1.5, dz=0.4,
              fill=YELLOW, fill_alpha=0.22)
    for c in ((col_x, 0.5, col_z), (col_x, 1.5, col_z)):
        for q in face_qubits_of_cube(c):
            dot(ax, np.array(q), DRED, s=22)

    seg_draw(ax, np.array([[col_x, -0.5, col_z], [col_x, 0.0, col_z]]),
             PURPLE, 3.2, dz=1.6, ls=(0, (1.6, 1.4)))
    seg_draw(ax, np.array([[col_x, 0.0, col_z], [col_x, 1.5, col_z]]),
             PURPLE, 3.2, dz=1.6)
    for q in ((col_x, 0.0, col_z), (col_x, 1.0, col_z)):
        dot(ax, np.array(q), DRED, s=26, dz=1.8)
        ring(ax, np.array(q), dz=2.0)

    note(ax, col_x, -1.15, 2.6, "endpoint check would sit\nOUTSIDE — its "
         "qubits\nNEVER existed", "0.45", fs=7.6, ha="center")
    note(ax, 2.95, 0.15, 0.2, "last cube stays weight-6:\nstring enters + "
         "exits\n(2/6 flips) $\\Rightarrow$ silent", "0.25", fs=7.6)
    note(ax, 2.65, 1.75, 2.75, "single syndrome\nat the bulk end", "#8a6d00",
         fs=7.9)
    note(ax, 0.35, -0.15, 3.25, "dual-sector string ends\nON the face — "
         "undetected", PURPLE, fs=7.9, ha="center")
    foot(ax, "the terminal qubit IS the boundary face of the last cube:\n"
             "the wall absorbs dual strings unconditionally")


# --------------------------------------------------------------- panel (c) --
def panel_dual_cubes(ax):
    setup(ax, (-0.2, 3.2), (-1.7, 3.0), (-0.3, 3.6),
          "(c)  Primal string flagged at the face")
    subtitle(ax, "the truncated check closes the wall for primal strings",
             "0.25")
    boundary_plane(ax, (-0.1, 3.1), (-0.1, 3.1))
    for a, b in bonds(3, 3, 3):
        seg_draw(ax, np.array([a, b]), GRAYWF, 0.7, dz=-0.5)

    col_x, col_z = 1.0, 1.0
    draw_cube(ax, (col_x, 0.0, col_z), DRED, lw=1.3, dz=0.4,
              ls=(0, (2.6, 1.8)), fill=YELLOW, fill_alpha=0.22)
    sq(ax, (col_x, 0.0, col_z), s=64, lw=1.5, dz=1.4)
    draw_cube(ax, (col_x, 1.0, col_z), DRED, lw=1.2, dz=0.4,
              ls=(0, (2.6, 1.8)))
    draw_cube(ax, (col_x, 2.0, col_z), DRED, lw=1.3, dz=0.4,
              ls=(0, (2.6, 1.8)), fill=YELLOW, fill_alpha=0.22)
    for c in ((col_x, 1.0, col_z), (col_x, 2.0, col_z)):
        for q in face_qubits_of_cube(c):
            dot(ax, np.array(q), PRIMAL, s=20)
    for q in face_qubits_of_cube((col_x, 0.0, col_z)):
        if q[1] >= -1e-9:
            dot(ax, np.array(q), PRIMAL, s=20)

    seg_draw(ax, np.array([[col_x, 0.0, col_z], [col_x, 2.0, col_z]]),
             PURPLE, 3.2, dz=1.6)
    for q in ((col_x, 0.5, col_z), (col_x, 1.5, col_z)):
        dot(ax, np.array(q), PRIMAL, s=24, dz=1.8)
        ring(ax, np.array(q), dz=2.0)

    note(ax, col_x - 0.55, -1.6, 2.3, "check centred ON the face\n"
         "(■): weight-5, flips\nodd (1/5)", "0.45", fs=7.6, ha="center")
    note(ax, 2.75, 2.3, 1.85, "syndromes at both\nends of the string", "#8a6d00",
         fs=7.9)
    note(ax, 1.42, 1.0, 1.92, "flipped twice $\\Rightarrow$ silent",
         "0.35", fs=7.2, ha="center")
    note(ax, 0.1, -0.35, -0.15, "primal-sector string ends\nON the face — "
         "detected", PURPLE, fs=7.9, ha="center")
    foot(ax, "the terminal qubit ends on a dual-cube centre IN the face:\n"
             "the weight-5 truncated check there flags it")


# --------------------------------------------------------------- panel (d) --
def panel_tubes(ax):
    setup(ax, (-0.2, 3.2), (-1.7, 3.0), (-0.3, 3.6),
          "(d)  Defect tubes ending on the wall")
    subtitle(ax, "both tube ends are boundaries of the matching graph")
    boundary_plane(ax, (-0.1, 3.1), (-0.1, 3.1))
    for a, b in bonds(3, 3, 3):
        seg_draw(ax, np.array([a, b]), GRAYWF, 0.7, dz=-0.5)

    # ---- dual (F) tube along y at (0.5, ., 2.5): removed dual qubits ----
    draw_prism(ax, (0.32, -0.45, 2.32), (0.68, 1.75, 2.68), DRED,
               alpha=0.14, lw=1.0, dz=0.6)
    for q in ((0.5, 0.0, 2.5), (0.5, 1.0, 2.5)):
        cross(ax, np.array(q), DRED)
    # dropped primal cubes along the tube + never-existing outside cube
    draw_cube(ax, (0.5, 0.5, 2.5), GHOST, lw=1.0, dz=0.3,
              ls=(0, (2.2, 2.0)))
    draw_cube(ax, (0.5, 1.5, 2.5), GHOST, lw=1.0, dz=0.3,
              ls=(0, (2.2, 2.0)))
    draw_cube(ax, (0.5, -0.5, 2.5), GHOST, lw=1.0, dz=0.3,
              ls=(0, (2.2, 2.0)))

    # ---- primal (V) tube along y at (2, ., 1): removed primal qubits ----
    draw_prism(ax, (1.82, 0.0, 0.82), (2.18, 1.75, 1.18), "0.25",
               alpha=0.16, lw=1.0, dz=0.6)
    for q in ((2.0, 0.5, 1.0), (2.0, 1.5, 1.0)):
        cross(ax, np.array(q), PRIMAL)
    # dropped interior dual cubes; the in-face junction cube has a removed
    # face, so it is no check either
    draw_cube(ax, (2.0, 1.0, 1.0), GHOST, lw=1.0, dz=0.3,
              ls=(0, (2.6, 1.8)))
    draw_cube(ax, (2.0, 2.0, 1.0), GHOST, lw=1.0, dz=0.3,
              ls=(0, (2.6, 1.8)))
    draw_cube(ax, (2.0, 0.0, 1.0), GHOST, lw=1.0, dz=0.3,
              ls=(0, (2.6, 1.8)))
    sq(ax, (2.0, 0.0, 1.0), color=GHOST, s=64, lw=1.5, dz=1.4)

    note(ax, 0.25, -1.5, 3.55, "dual (F) tube: pokes THROUGH the wall — its "
         "tunnel of\ndropped primal cubes continues into cubes that\nNEVER "
         "existed (graceful, always)", DRED, fs=7.6, ha="center")
    note(ax, 3.05, 0.4, -0.55, "primal (V) tube: stops AT the wall —\n"
         "the junction cube has a removed face\nand is no check (□)",
         "0.25", fs=7.6, ha="center")
    foot(ax, "the wall absorbs dual strings; primal strings are flagged\n"
             "except where a primal tube meets the wall")


# ------------------------------------------------------------------ figure --
fig = plt.figure(figsize=(11.6, 10.4))
gs = fig.add_gridspec(2, 2)
for (r, c), fn in zip(((0, 0), (0, 1), (1, 0), (1, 1)),
                      (panel_lattice, panel_primal_cubes,
                       panel_dual_cubes, panel_tubes)):
    ax = fig.add_subplot(gs[r, c], projection="3d")
    fn(ax)

handles = [
    Line2D([0], [0], color=PRIMAL, marker="o", lw=0, ms=6,
           label="primal qubit (edge)"),
    Line2D([0], [0], color=DRED, marker="o", lw=0, ms=6,
           label="dual qubit (face)"),
    Line2D([0], [0], color=DRED, marker="s", lw=0, ms=7,
           markerfacecolor="none", label="dual-cube centre in the face"),
    Patch(facecolor=ORANGE, alpha=0.3, label="side boundary face"),
    Line2D([0], [0], color="0.35", lw=1.5, label="primal cube check"),
    Line2D([0], [0], color=DRED, lw=1.3, ls=(0, (2.6, 1.8)),
           label="dual cube check"),
    Patch(facecolor=YELLOW, alpha=0.35, label="flipped check (syndrome)"),
    Line2D([0], [0], color=GHOST, lw=1.3, ls=(0, (2.2, 2.0)),
           label="no check"),
    Line2D([0], [0], color=PURPLE, lw=3.0, label="error string"),
    Line2D([0], [0], color=PURPLE, marker="o", lw=0, ms=8,
           markerfacecolor="none", label="flipped qubit"),
    Patch(facecolor=DRED, alpha=0.25, label="dual (F) defect tube"),
    Patch(facecolor="0.35", alpha=0.3, label="primal (V) defect tube"),
    Line2D([0], [0], color=PRIMAL, marker="x", lw=0, ms=7, mew=2,
           label="defect qubit (removed from graph)"),
]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.4,
           frameon=False, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0,
           handlelength=1.4)
fig.subplots_adjust(left=0.0, right=1.0, top=0.965, bottom=0.095,
                    wspace=0.02, hspace=0.10)
import os
strip_text(fig, "rhg_side_boundary_checks")
finalize(fig, "rhg_side_boundary_checks")

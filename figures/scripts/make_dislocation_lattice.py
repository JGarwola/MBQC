"""CLEAN version: all in-axes labels, notes, subtitles and footers removed
(clean_util.strip_text); panel titles and the legend are kept. Writes
paper/figures/dislocation_lattice.pdf.

Regenerate figures/dislocation_lattice.pdf -- the microscopic (unit-cell
level) picture of the half-cell lattice dislocation that implements the
logical Hadamard (Sec. on the single-qubit logical Hadamard), drawn after
Fig. 5 of arXiv:2412.09781 (Tournaire et al.).

Three panels (pedagogical sequence):

Panel (a): a regular 2x2x3 block of the RHG lattice. Primal cubic cells
  (integer vertices, light wireframe) carry a qubit on every edge (black)
  and every face (red); the red face qubits are simultaneously the edge
  qubits of the interleaved dual cubic lattice (dashed cell, offset by
  half a body diagonal). The front plane of the block is fully decorated;
  blue segments are the cluster nearest-neighbour edges around each front
  face qubit.

Panel (b): the dislocation move, drawn at TRUE positions: the same
  2x2x3 block is cut open along the membrane W (the plane z = 1.5,
  through the middle of a cell layer) and the upper piece is displaced
  rigidly by half a body diagonal INTO the cut, b = (-1/2,-1/2,-1/2)
  (dark grid; grey dashed ghost = original position; arrow = the shift).
  The piece's intact grid planes (z = 2, 3) land at z = 1.5, 2.5, so its
  bottom grid lies IN the cut plane, half a cell off diagonally against
  the lower piece. The cell layer bisected by the cut is drawn SHEARED:
  its vertical lattice lines run diagonally from the unshifted z = 1
  vertices to their landed shifted positions in the cut plane -- the
  half-cell of distorted geometry that connects the two pieces. Because
  b maps RHG qubit positions onto RHG qubit positions (edges <-> faces),
  shifted edge qubits land exactly on ambient face-qubit positions
  (purple ring; qubits KEEP their own edge/face colours -- the piece is
  rigid, so its edge qubits stay edge qubits; the relabelling is
  positional, not painted on). Cluster bonds across the seam are
  deferred to (c).

Panel (c): the reglued, bounded dislocation, drawn in the gauge where the
  AMBIENT LATTICE IS UNTOUCHED -- only the shifted block is modified.
  Above the cut, the material directly over the bounded slit (the
  front-most row of blocks) carries the full half-body-diagonal shift
  INTO the cut; the diagonal half-cell regluing lines therefore appear
  ONLY under that front slab. At the slit W (orange) the gluing is a
  seamless MERGE: the block's boundary qubits land EXACTLY on the
  ambient qubit plane at the cut and are identified with it, the
  ordinary nearest-neighbour rule supplying the bonds (the short
  diagonal cluster edges at the seam); the merge absorbs one plane of
  qubits (the Burgers deficit -- our sign of the Burgers vector; ref.
  Fig. 5 uses the mirror convention, inserting half a cell instead).
  Behind the core there is NO cut and NO shift: the lattice there is the
  strictly regular lattice of panel (b)'s unshifted piece, with straight
  lines everywhere. The mismatch between the shifted front slab and the
  untouched lattice behind it is absorbed entirely at the cut's edge --
  the dislocation core -- into which the straddling bonds are absorbed
  (the pipeline's core_mode="drop-edges"; they are not drawn).
  The regluing is drawn explicitly at cell level: the half-cell layer
  bisected by the cut is completed as a SHEARED cell (green) whose
  bottom frame is the ambient z = 1 grid and whose top frame is the
  block's landed bottom plane, its vertical edges being the diagonal
  seam lines -- since both frames carry the same local structure (edge
  qubits primal, face qubits dual), this is an ordinary, complete cell
  of the merged lattice, regluing the displaced (yellow) cell onto the
  regular unshifted cell below it. The qubits ON the merged plane belong
  to BOTH frames at once -- each is an edge qubit of one frame and a
  face qubit of the other -- so every membrane qubit participates in a
  primal cube check on one side of W and a dual cube check on the other
  (which side is primal depends on the site type; both orders occur).
  These mixed-check membrane qubits are coloured GREEN, like the
  sheared cell whose faces mix the two frames.
  The graph and stabilizers are
  standard everywhere except along the dislocation CORE (purple), the
  line where the merged slit terminates, around which the bicolouring is
  frustrated. Qubits are coloured by their role in their OWN block
  (edge = primal/black, face = dual/red): the block shifts rigidly, so
  its edge qubits stay edge qubits and stay black. The primal<->dual
  exchange is shown against the AMBIENT frame instead: the displaced
  (yellow) primal cell coincides EXACTLY with an ambient dual cell
  (red dashed cube, the panel-(a) dual-cell style), and one of the
  block's edge qubits is ringed (purple) where it is identified with an
  ambient face site. A defect line that crosses W once
  (front, thick) enters primal (black) and continues on an ambient dual
  (half-integer) column (red), and -- having lost one qubit plane to
  the merge -- ends half a time step before the line in the untouched
  lattice (thick, black), which never crosses W and keeps its type.
  (The pipeline's build_dislocation_lattice_hcut realizes the same
  defect in a different, physically equivalent W-gauge: the taper spread
  in z on the far side, giving a flat displaced readout plane.)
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
DRED   = "#c0392b"          # dual qubits / dual lattice (paper Fig. 1 red)
BLUE   = (0.32, 0.55, 0.78) # cluster NN edges (paper Fig. 1 blue)
ORANGE = "#e67e22"          # cut membrane W (matches gate_geometry.pdf)
PURPLE = "#8e44ad"          # dislocation core (matches gate_geometry.pdf)
YELLOW = "#f1c40f"          # displaced highlighted cell (after ref. Fig. 5)
GREEN  = "#188a4a"          # reglued sheared cell (gate_geometry green)
GRAYWF = "0.72"             # lattice wireframe
GHOST  = "0.62"             # ghost (original position) wireframe
FS_LAB = 9.2

# ---------------------------------------------------------------- helpers ---
VIEW_ELEV, VIEW_AZIM = 24, -56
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
    """Polyline as depth-sorted short segments (true occlusion)."""
    R = _resample(ax, np.asarray(P, float))
    for a, b in zip(R[:-1], R[1:]):
        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=color, lw=lw,
                solid_capstyle="round", solid_joinstyle="round",
                zorder=ax._zord((a + b) / 2) + dz, **kw)


def dot(ax, p, color, s=26, dz=0.6):
    ax.scatter([p[0]], [p[1]], [p[2]], color=color, s=s, edgecolor="white",
               linewidth=0.4, zorder=ax._zord(p) + dz)


def note(ax, x, y, z, s, color, fs=8.2, ha="left", zorder=30, **kw):
    ax.text(x, y, z, s, color=color, fontsize=fs, ha=ha, zorder=zorder, **kw)


def foot(ax, s):
    ax.text2D(0.5, -0.01, s, transform=ax.transAxes, ha="center",
              va="bottom", fontsize=8.4, color="0.25")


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
    # time arrow on the front-left edge
    ax.quiver(xr[0] + 0.05, yr[0] + 0.1, 0, 0, 0, 1.15, color="0.45",
              lw=1.1, arrow_length_ratio=0.16, zorder=1)
    ax.text(xr[0] + 0.05, yr[0] + 0.1, 1.45, "z (time)", color="0.35",
            fontsize=7.6, ha="center", zorder=1)
    ax.set_title(title, fontsize=10.4, y=0.97)


# ------------------------------------------------------------ lattice data --
NX, NZ = 2, 3                   # unit cells of the drawn blocks (x, z)
# half a body diagonal INTO the cut (the pipeline's b): the displaced
# half's boundary plane lands exactly on the ambient plane at the cut and
# merges with it -- the seamless diagonal regluing of the slit W
SHIFT = np.array([-0.5, -0.5, -0.5])
Z_C = 1.5                       # the cut plane (mid-cell)


def bonds(ny):
    """All NN bonds of the primal cubic lattice block (NX x ny x NZ)."""
    out = []
    for i in range(NX + 1):
        for j in range(ny + 1):
            for k in range(NZ + 1):
                a = (i, j, k)
                for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    b = (i + d[0], j + d[1], k + d[2])
                    if b[0] <= NX and b[1] <= ny and b[2] <= NZ:
                        out.append((np.array(a, float), np.array(b, float)))
    return out


def is_half(v):
    return abs(v - round(v)) > 0.25


def qcolor(p):
    """Ambient bicolouring: 1 half-integer coordinate = primal edge qubit
    (black), 2 = dual/face qubit (red)."""
    n = sum(is_half(c) for c in p)
    return PRIMAL if n == 1 else DRED


def front_plane_qubits():
    """Qubit positions on the (fully decorated) front plane y = 0:
    x-edge midpoints, z-edge midpoints, and face centres."""
    E, F = [], []
    for i in range(NX):
        for k in range(NZ + 1):
            E.append((i + 0.5, 0.0, float(k)))          # x-edges
    for i in range(NX + 1):
        for k in range(NZ):
            E.append((float(i), 0.0, k + 0.5))          # z-edges
    for i in range(NX):
        for k in range(NZ):
            F.append((i + 0.5, 0.0, k + 0.5))           # faces
    return E, F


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
    return faces


# --------------------------------------------------------------- panel (a) --
def panel_regular(ax):
    setup(ax, (-0.4, 3.0), (-0.4, 2.6), (-0.3, 3.9),
          "(a)  Regular RHG lattice")
    for a, b in bonds(2):
        seg_draw(ax, np.array([a, b]), GRAYWF, 0.8, dz=-0.5)
    E, F = front_plane_qubits()
    for f in F:
        for d in ((0.5, 0, 0), (-0.5, 0, 0), (0, 0, 0.5), (0, 0, -0.5)):
            q = np.array([f[0] + d[0], f[1] + d[1], f[2] + d[2]])
            seg_draw(ax, np.array([np.array(f), q]), BLUE, 1.1, dz=0.2)
    for p in E + F:
        dot(ax, np.array(p), qcolor(p), s=22)
    # the interleaved dual lattice (offset by half a body diagonal),
    # dashed red.  The dual cell is drawn STRADDLING the front plane so
    # the duality is explicit on the decorated qubits: the red face
    # qubits ARE its edge qubits (midpoints of its y-directed edges) and
    # the black edge qubits sit at its face centres
    for a, b in cube_edges((0.5, -0.5, 0.5), (1.5, 0.5, 1.5)):
        seg_draw(ax, np.array([a, b]), DRED, 1.0, dz=0.1, ls=(0, (2.6, 1.8)))
    # dual lattice lines through the remaining front-plane red qubits:
    # each red qubit is the midpoint of a y-directed dual edge
    for x, z in ((0.5, 2.5), (1.5, 2.5)):
        seg_draw(ax, np.array([[x, -0.5, z], [x, 0.5, z]]), DRED, 0.9,
                 dz=0.1, ls=(0, (2.6, 1.8)))
    note(ax, 1.72, -0.5, 0.02, "dual cell", DRED, fs=FS_LAB)
    note(ax, 0.15, -0.4, -0.62, "primal cell", PRIMAL, fs=FS_LAB, ha="center")
    note(ax, 2.60, 0.0, 2.42, "edge qubit\n(primal)", PRIMAL, fs=7.8)
    note(ax, 2.60, 0.0, 1.15, "face qubit\n(dual)", DRED, fs=7.8)
    foot(ax, "qubits on the edges (black) and faces (red) of the\nprimal "
             "cells; red qubits = edge qubits of the dual cells")


# --------------------------------------------------------------- panel (b) --
def panel_shifted(ax):
    setup(ax, (-1.0, 3.0), (-1.0, 2.6), (-0.3, 4.15),
          "(b)  Cut open and shift by half a cell")

    # --- lower piece: everything at z <= Z_C, untouched -------------------
    for a, b in bonds(2):
        if a[2] <= Z_C and b[2] <= Z_C:
            seg_draw(ax, np.array([a, b]), GRAYWF, 0.8, dz=-0.5)
        elif min(a[2], b[2]) <= 1 and max(a[2], b[2]) >= 2:
            # vertical edge of the bisected cell layer: its lower vertex is
            # unshifted, its upper vertex is carried by the shifted piece
            # (landing in the cut plane), so the lattice line runs
            # DIAGONALLY -- the sheared half-cell connecting the two pieces
            lo, hi = (a, b) if a[2] < b[2] else (b, a)
            seg_draw(ax, np.array([lo, hi + SHIFT]), "0.45", 1.0, dz=1.0)

    # cut membrane W on the exposed face of the lower piece
    xx, yy = np.meshgrid(np.linspace(-0.25, 2.25, 2),
                         np.linspace(-0.25, 2.25, 2))
    ax.plot_surface(xx, yy, np.full_like(xx, Z_C - 0.02), color=ORANGE,
                    alpha=0.24, linewidth=0, shade=False, zorder=10)

    # --- the upper piece, RIGIDLY SHIFTED by b (its true final position):
    # the grid planes originally at z = 2, 3 land at z = 1.5, 2.5, so the
    # piece's bottom grid lies IN the cut plane, offset half a cell
    # diagonally against the lower piece (the half-layer of cell geometry
    # bisected by the cut is absorbed into the landing plane -- the
    # Burgers deficit)
    for a, b in bonds(2):
        if a[2] >= 2 and b[2] >= 2:
            seg_draw(ax, np.array([a + SHIFT, b + SHIFT]), "0.45", 1.0,
                     dz=2.5)

    # --- front-plane decor: lower piece on y = 0, shifted piece on its own
    # front plane (y = -0.5 after the shift); no bonds join the two pieces
    E, F = front_plane_qubits()

    def owner(p):                # bisected layer (1 < z < 2): sheared
        if p[2] >= 2 - 1e-9:
            return "hi"
        return "mid" if p[2] > 1 + 1e-9 else "lo"

    def draw_at(p):
        p = np.asarray(p, float)
        if owner(p) == "hi":
            return p + SHIFT
        if owner(p) == "mid":
            # qubits of the bisected half-cell layer ride their sheared
            # edges/faces: the edge (face) midpoint shears by b/2
            return p + SHIFT / 2
        return p

    for f in F:
        for d in ((0.5, 0, 0), (-0.5, 0, 0), (0, 0, 0.5), (0, 0, -0.5)):
            q = (f[0] + d[0], f[1] + d[1], f[2] + d[2])
            if owner(f) != owner(q):
                continue         # cluster edge severed by the cut: omitted
            seg_draw(ax, np.array([draw_at(f), draw_at(q)]), BLUE, 1.1,
                     dz={"hi": 2.6, "mid": 1.2, "lo": 0.2}[owner(f)])
    for p in E + F:
        q = draw_at(p)           # qubits KEEP their local edge/face colour:
        dot(ax, q, qcolor(p), s=22,   # the rigid shift moves, not repaints
            dz={"hi": 3.1, "mid": 1.4, "lo": 0.6}[owner(p)])

    # one shifted edge qubit (black) that lands EXACTLY on an ambient
    # face-qubit position of the cut plane (ring): edges land on faces
    land = np.array([1.0, 0.5, 1.5])
    dot(ax, land, PRIMAL, s=30, dz=3.4)
    ax.scatter([land[0]], [land[1]], [land[2]], s=110, facecolors="none",
               edgecolors=PURPLE, linewidths=1.4,
               zorder=ax._zord(land) + 3.6)

    # --- ghost of the upper piece at its ORIGINAL position ----------------
    for a, b in cube_edges((0, 0, Z_C), (2, 2, 3)):
        seg_draw(ax, np.array([a, b]), GHOST, 0.9, dz=1.8,
                 ls=(0, (2.2, 2.0)))
    # one displaced cell (ref. Fig. 5 yellow): drawn on the shifted piece
    ax.add_collection3d(Poly3DCollection(
        cube_faces(np.array([0, 0, 2.0]) + SHIFT,
                   np.array([1, 1, 3.0]) + SHIFT),
        facecolor=YELLOW, alpha=0.12, edgecolor=YELLOW, linewidth=1.3,
        zorder=24))
    # the shift arrow: ghost corner -> shifted corner
    ax.quiver(2.0, 2.0, 3.0, SHIFT[0], SHIFT[1], SHIFT[2],
              color="0.15", lw=2.0, arrow_length_ratio=0.22, zorder=28)

    # annotations: the two steps of the move
    note(ax, 0.55, -0.6, -0.62, "1. cut the lattice open\nalong the "
         "membrane $W$ (orange)", ORANGE, fs=8.2, ha="center")
    note(ax, 2.05, 2.05, 3.75, "2. shift the upper piece by half a\nbody "
         "diagonal, into the cut", "0.15", fs=8.2, ha="center")
    note(ax, -0.9, 0.35, 3.55, "original position\n(ghost)", GHOST, fs=7.8,
         ha="center")
    note(ax, 2.55, 0.4, 2.05, "the bisected half-cell layer\nis sheared: "
         "diagonal lattice\nlines join the two pieces,\ncarrying their "
         "qubits along;\nshifted edge qubits land on\nambient face "
         "positions (ring)", "0.30", fs=7.6)
    foot(ax, "the shifted piece (dark grid) is drawn at its true position; "
             "the sheared\nhalf-cell layer (diagonals) connects it to the "
             "unshifted lattice")


# --------------------------------------------------------------- panel (c) --
def f_of(p):
    """Displacement fraction, in the gauge where the AMBIENT LATTICE STAYS
    STRAIGHT: only the material directly above the bounded slit (z > z_c,
    rows y <= 1 -- the front-most row of blocks) carries the full shift,
    merging onto the ambient plane at the cut with the diagonal half-cell
    seam lines of panel (b). Behind the core (y >= 2) there is no cut and
    no shift: the lattice is exactly regular. No taper -- the mismatch is
    absorbed at the cut's edge (the core); the straddling bonds there are
    absorbed into the core and not drawn."""
    if p[2] <= Z_C + 1e-9:
        return 0.0
    return 1.0 if p[1] <= 1.0 + 1e-9 else 0.0


def phi(p, dislocated):
    p = np.asarray(p, float)
    return p + f_of(p) * SHIFT if dislocated else p


def panel_reglued(ax):
    setup(ax, (-0.9, 3.0), (-0.9, 4.3), (-0.3, 3.9),
          "(c)  Reglued: the bounded dislocation")
    # the merged plane: displaced z=2 qubits land at z=1.5 exactly on the
    # ambient seam-qubit plane -> W is drawn AT that shared plane
    zW = Z_C
    # the core = the line where the merged slit terminates (beyond it the
    # shift tapers through the leaning wall instead of jumping)
    yCORE, zCORE = 0.75, 1.62
    # cut membrane W: bounded branch cut ending on the core inside the bulk
    xx, yy = np.meshgrid(np.linspace(-0.85, 2.35, 2),
                         np.linspace(-0.85, yCORE, 2))
    ax.plot_surface(xx, yy, np.full_like(xx, zW - 0.03), color=ORANGE,
                    alpha=0.16, linewidth=0, shade=False, zorder=2)
    for a, b in bonds(4):
        df = abs(f_of(a) - f_of(b))
        if df > 1e-6 and a[2] == b[2]:
            # horizontal bond straddling the cut's edge behind the slab:
            # mismatched pair, absorbed into the core (the pipeline's
            # core_mode="drop-edges") -- not drawn
            continue
        fa, fb = phi(a, True), phi(b, True)
        seg_draw(ax, np.array([fa, fb]), "0.60" if df > 1e-6 else GRAYWF,
                 0.9 if df > 1e-6 else 0.8, dz=-0.5)
    E, F = front_plane_qubits()
    # blue cluster NN edges: links straddling the cut are KEPT -- they are
    # the short diagonal regluing bonds of the merged slit
    for f in F:
        for d in ((0.5, 0, 0), (-0.5, 0, 0), (0, 0, 0.5), (0, 0, -0.5)):
            q = (f[0] + d[0], f[1] + d[1], f[2] + d[2])
            seg_draw(ax, np.array([phi(f, True), phi(q, True)]), BLUE, 1.1,
                     dz=0.2)
    for p in E + F:
        fp = phi(p, True)        # qubits KEEP their local edge/face colour
        # ... except ON the merged plane: each membrane qubit belongs to
        # BOTH frames (edge qubit in one = face qubit in the other), so
        # it participates in a primal cube check on one side of W and a
        # dual cube check on the other -- coloured green, like the
        # sheared mixed-frame cell
        on_W = abs(fp[2] - Z_C) < 1e-6 and fp[1] <= yCORE
        dot(ax, fp, GREEN if on_W else qcolor(p), s=22)
    # one edge (primal, black) qubit of the displaced yellow cell, ringed
    # where it is identified with an ambient face (dual) site of the
    # merged plane
    ident = phi(np.array([0.5, 0.0, 2.0]), True)
    ax.scatter([ident[0]], [ident[1]], [ident[2]], s=110, facecolors="none",
               edgecolors=PURPLE, linewidths=1.4,
               zorder=ax._zord(ident) + 3.6)
    # dislocation core: the edge of the merged slit W
    seg_draw(ax, np.array([[-0.85, yCORE, zCORE],
                           [2.35, yCORE, zCORE]], float), PURPLE, 2.6,
             dz=0.8, ls=(0, (3, 1.6)))
    # displaced cell highlighted (ref. Fig. 5 yellow cell); the arrow
    # carries the shift (a ghost cube here would tangle in projection)
    c0 = np.array([0.0, 0.0, 2.0]) + SHIFT
    c1 = np.array([1.0, 1.0, 3.0]) + SHIFT
    ax.add_collection3d(Poly3DCollection(cube_faces(c0, c1), facecolor=YELLOW,
                                         alpha=0.12, edgecolor=YELLOW,
                                         linewidth=1.3, zorder=24))
    # the displaced PRIMAL cell has half-integer corners: it coincides
    # exactly with an ambient DUAL cell (drawn in panel (a)'s dashed
    # dual-cell style) -- the primal/dual roles are exchanged
    for a, b in cube_edges(c0, c1):
        seg_draw(ax, np.array([a, b]), DRED, 1.0, dz=0.4,
                 ls=(0, (2.6, 1.8)))
    # the full reglue of the displaced cell onto the regular unshifted
    # cell below it: the half-cell layer bisected by the cut is completed
    # as a SHEARED cell (green) -- bottom frame = the ambient z = 1 grid,
    # top frame = the block's landed bottom plane, vertical edges = the
    # diagonal seam lines.  Both frames carry the same local structure
    # (edge qubits primal, face qubits dual), so it is an ordinary,
    # complete cell of the merged lattice
    sb = [np.array([x, y, 1.0]) for x, y in
          ((0, 0), (1, 0), (1, 1), (0, 1))]
    st = [p + np.array([0.0, 0.0, 1.0]) + SHIFT for p in sb]
    sheared_faces = [sb, st] + [[sb[i], sb[(i + 1) % 4],
                                 st[(i + 1) % 4], st[i]] for i in range(4)]
    ax.add_collection3d(Poly3DCollection(
        [[tuple(p) for p in f] for f in sheared_faces], facecolor=GREEN,
        alpha=0.10, edgecolor=GREEN, linewidth=1.2, zorder=23))
    ax.quiver(0.5, 0.5, 2.5, SHIFT[0] * 0.9, SHIFT[1] * 0.9,
              SHIFT[2] * 0.9, color="0.30", lw=1.5,
              arrow_length_ratio=0.22, zorder=27)
    note(ax, -0.9, -0.4, 3.0, "shifted block: bottom plane\nmerged into "
         "the cut plane;\nthe sheared cell (green)\nreglues the displaced "
         "cell\nonto the regular cell below", "0.30", fs=7.6, ha="center")
    note(ax, 2.45, 0.3, -0.88, "roles exchanged: the displaced primal "
         "cell $=$ an\nambient dual cell (dashed); its ringed edge qubit\n"
         "$=$ an ambient face qubit, a membrane qubit (green)", DRED,
         fs=7.6, ha="center")
    # ---- the two defect lines (removed from the graph) (ref. Fig. 5 thick lines) ----
    # line 1 (front, x=2, y=0): crosses W once -> primal in, DUAL out; the
    # displaced continuation of the column starts ON the merged plane
    seg_draw(ax, np.array([[2, 0, 0], [2, 0, 1], [1.5, -0.5, zW]]), PRIMAL,
             4.0, dz=1.5)
    seg_draw(ax, np.array([[1.5, -0.5, zW], [1.5, -0.5, 2.5]]), DRED,
             4.0, dz=1.5)
    dot(ax, (2, 0, 0.5), PRIMAL, s=34, dz=2.0)
    dot(ax, (1.5, -0.5, 2.0), DRED, s=34, dz=2.0)
    # line 2 (behind the core, x=2, y=4): in the untouched straight
    # lattice -- never crosses W, stays primal, ends on the ambient top
    seg_draw(ax, np.array([[2, 4, 0], [2, 4, 3.0]]), PRIMAL, 4.0, dz=1.5)
    dot(ax, (2, 4, 0.5), PRIMAL, s=34, dz=2.0)
    dot(ax, (2, 4, 2.5), PRIMAL, s=34, dz=2.0)
    note(ax, 2.4, -0.05, 3.05, "crosses $W$ once:\nprimal $\\to$ dual\n"
         "($=$ Hadamard)", DRED, fs=8.0, ha="left")
    note(ax, 2.15, 4.35, -0.9, "never crosses $W$:\ntype unchanged",
         PRIMAL, fs=8.0, ha="center")
    # labels
    note(ax, -0.3, -0.85, -0.4, "cut membrane $W$\n(merged plane)", ORANGE,
         fs=8.2, ha="center")
    note(ax, 2.42, yCORE, 1.52, "core", PURPLE, fs=8.4)
    note(ax, 1.35, 2.3, 3.62, "behind the core: no cut, no shift --\n"
         "the untouched straight lattice of (b);\nall mismatch collects "
         "on the core", "0.30", fs=7.6, ha="center")
    foot(ax, "membrane qubits (green) lie in both frames: each joins a "
             "primal cube\ncheck on one side of $W$ and a dual cube check "
             "on the other side")


# ------------------------------------------------------------------ figure --
fig = plt.figure(figsize=(12.8, 5.0))
gs = fig.add_gridspec(1, 3, width_ratios=[0.86, 1.0, 1.18])
for i, fn in enumerate((panel_regular, panel_shifted, panel_reglued)):
    ax = fig.add_subplot(gs[0, i], projection="3d")
    fn(ax)

handles = [
    Line2D([0], [0], color=PRIMAL, marker="o", lw=0, ms=6,
           label="primal qubit (edge)"),
    Line2D([0], [0], color=DRED, marker="o", lw=0, ms=6,
           label="dual qubit (face)"),
    Line2D([0], [0], color=DRED, lw=1.1, ls=(0, (2.6, 1.8)),
           label="dual lattice"),
    Line2D([0], [0], color=GREEN, marker="o", lw=0, ms=6,
           label="membrane qubit (primal $+$ dual checks)"),
    Line2D([0], [0], color=BLUE, lw=1.4, label="cluster edges"),
    Patch(facecolor=ORANGE, alpha=0.3, label="cut membrane $W$"),
    Line2D([0], [0], color=GHOST, lw=1.4, ls=(0, (2.2, 2.0)),
           label="original position (ghost)"),
    Line2D([0], [0], color=PURPLE, lw=2.2, ls=(0, (3, 1.6)),
           label="dislocation core"),
    Patch(facecolor=YELLOW, alpha=0.3, label="displaced cell"),
    Line2D([0], [0], color=PRIMAL, lw=3.4, label="defect line (removed from graph)"),
]
fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.8,
           frameon=False, bbox_to_anchor=(0.5, 0.0), columnspacing=1.1,
           handlelength=1.5)
fig.subplots_adjust(left=0.0, right=1.0, top=0.94, bottom=0.115, wspace=0.03)
strip_text(fig, "dislocation_lattice")
finalize(fig, "dislocation_lattice")

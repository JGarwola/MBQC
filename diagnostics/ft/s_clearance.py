"""Geometric pre-check for the dual rebit S (arch closure): must PASS before anything is launched.

The gate is braid#1' -> F-target arch H on the I/R rebit -> braid#2'. Each
braid is a primal loop of the computational rebit j around the I/R lower
dual hole, and the arch H is itself a braid (h_clearance.py), here mirrored
onto the dual sublattice. The rules are those of h_clearance.py and the
braid CNOT (clearance.py, Raussendorf, Harrington and Goyal 2007 Sec. 6),
with one target T = min(s_intra, 4), the memory distance:
  primal-dual (braid): j's loop winds the I/R lower dual hole at clearance
    c. Wherever the loop is open at one height, an error chain across it,
    past the hole, closes the loop with a short arc of j and undoes the
    braid. That chain has length 2c + 1, so c >= (T - 1)/2 (c = 1/2, 1/2,
    3/2 gave distance 2, 2, 4 at d = 6, 9, 12 before this rule).
  primal-dual (arch): the arch's primal legs and bridge against every dual
    feature except their own converted tubes, c >= T/2 - 1 (h_clearance.py;
    the arch H alone has the memory's distance at d = 6, 9, 12).
  dual-boundary: every dual feature keeps c >= T - 1/2 from the spatial
    faces, and every dual feature except the I/R tubes (which end on the
    input and output) from the time boundaries.
  primal-boundary: primal features keep c >= T from the spatial faces, and
    every primal feature except j's two home columns from the time
    boundaries.
  braid height: j's home column rejoins each braid braid_dz layers above
    where it leaves; the segments rule below sets braid_dz >= T.
  primal and dual segments: two vertices of one type that are far apart
    along the defect (more than 3T edges, or on different components) must
    be at least T apart (Manhattan). Dual pairs with an I/R tube below the
    cut are only reported, as the converted tubes are in h_clearance.py.
  cores: the lattice is displaced over the slab x_slab above the cut. The
    displacement ends on three lines: the core (y = y_L), the slab's east
    edge (the wedge, y <= y_L) and its west edge (y > y_L), all at z = z_c.
    Every defect keeps c >= T/2 - 1 from them (2412.09781 Sec. 4.1.2).
  east twist line: the east edge at the cut (x = x_hi, y <= y_L, z = z_c)
    ends short logical chains like a boundary. A dual chain from the I/R
    tubes reaches it at x_hi - 1 and a primal chain from j's home columns
    at x_hi - 1/2, so both chains need length >= T. (j's braid arms below
    the cut come closer at d = 6 and 9 without lowering the distance, so
    the rule covers the home columns only, as the witnesses do.) The two lengths add up to x_j - x_a,
    which must be at least 2T (at d = 12 the lengths 3 and 3 gave
    distance 3 below the memory's 4).

Usage: python diagnostics/ft/s_clearance.py --d 6 9 12 [--template]
"""
import argparse
import os
import sys
from pathlib import Path

import networkx as nx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))

from h_clearance import half, segments  # noqa: E402

# The rescaled settings per distance (s_intra = 2, 3, 4). base = the
# unpadded lattice (s1, s2) whose N = 2 hole layout is kept; pad = (px, py)
# columns on each side and rows below (MBQC_HOLE_PAD). The I/R arch H uses
# the Hadamard's own settings (h_clearance.H_FT); braid_clear = (T - 1)/2
# rounded up to a half integer (the braid rule below); h1, h2 keep j T away from the arch's primal
# legs and bridge; braid_dz = T is the height of each braid, so that j's
# home column is T long across its gap; pre and post keep the braids T from
# the time boundaries. base s1 sets x_j - x_a = s1 // 2 and slab_east places
# the slab's east edge between them (the twist-line rule below).
S_FT = {6: dict(base=(12, 6), pad=(0, 1), fresh_sep=2, clear=0.5, core_gap=1,
                braid_clear=0.5, braid_dz=2, h1=1, h2=1, pre=1, post=0, slab_east=2),
        9: dict(base=(12, 9), pad=(2, 2), fresh_sep=3, clear=0.5, core_gap=1,
                braid_clear=1.5, braid_dz=3, h1=2, h2=2, pre=2, post=1, slab_east=2),
        12: dict(base=(16, 12), pad=(3, 2), fresh_sep=4, clear=1.5, core_gap=2,
                 braid_clear=1.5, braid_dz=4, h1=2, h2=2, pre=3, post=2, slab_east=3)}


def set_pad(px, py):
    if px or py:
        os.environ["MBQC_HOLE_PAD"] = f"{px},{py}"
    else:
        os.environ.pop("MBQC_HOLE_PAD", None)


def ft_model(d, braids=True, settings=None):
    """The rescaled gate at distance d: Id x pre; S (arch); Id x post on the
    padded lattice, with MBQC_HOLE_PAD set for the rest of the process.
    Register: I/R = qubit 0 (F), j = qubit 1 (V)."""
    from utils.cluster_model import MBQC_3D_cluster_state
    p = dict(S_FT[d], **(settings or {}))
    set_pad(*p["pad"])
    s1, s2 = p["base"][0] + 2 * p["pad"][0], p["base"][1] + p["pad"][1]
    m = MBQC_3D_cluster_state(s1, s2, 2)
    m.qubit_basis = ["F", "V"]
    for _ in range(p["pre"]):
        m.Id(0)
    m.S_rebit_dual(qubits_id=1, ir_qubit_id=0, closure="arch", fresh_sep=p["fresh_sep"],
                   clear=p["clear"], core_gap=p["core_gap"], braid_clear=p["braid_clear"],
                   braid_dz=p["braid_dz"], h1=p["h1"], h2=p["h2"], slab_east=p["slab_east"],
                   _braids=braids)
    for _ in range(p["post"]):
        m.Id(0)
    return m


def template_model(braids=True):
    """The verified (12, 6) template, distance 1 (the check must FAIL it)."""
    from utils.cluster_model import MBQC_3D_cluster_state
    set_pad(0, 0)
    m = MBQC_3D_cluster_state(12, 6, 2)
    m.layer = 0
    m.qubit_basis = ["F", "V"]
    m.S_rebit_dual(qubits_id=1, ir_qubit_id=0, closure="arch", _braids=braids)
    return m


def elements(tubes, s3):
    """Primal and dual defect graphs of a tube list in pre (material)
    coordinates. A column (x, y, zlo, zhi) removes the z-links whose
    midpoints lie in [zlo, zhi]: half-integer z for a primal column (integer
    x, y), integer z for a dual one. A single edge (zlo == zhi) is primal if
    one coordinate is half-integer, dual if two are. Unlike h_clearance.py
    this also places columns with half-integer ends (the F-target H)."""
    G = {"P": nx.Graph(), "D": nx.Graph()}
    for t, (x, y, zlo, zhi) in enumerate(tubes):
        zhi = s3 if zhi is None else zhi
        if zlo != zhi:
            kind = "D" if half(x) else "P"
            off = 0.5 if kind == "P" else 0.0
            k = int(-(-(zlo - off) // 1))            # ceil
            while k + off <= zhi + 1e-9:
                m = k + off
                G[kind].add_edge((x, y, m - 0.5), (x, y, m + 0.5))
                k += 1
            continue
        c = [x, y, zlo]
        h = [i for i in range(3) if half(c[i])]
        kind, axis = ("P", h[0]) if len(h) == 1 else ("D", [i for i in range(3) if not half(c[i])][0])
        u, v = list(c), list(c)
        u[axis] -= 0.5
        v[axis] += 0.5
        G[kind].add_edge(tuple(u), tuple(v))
    return G


def check(m):
    sr = m._s_rebit
    s1, s2, s3 = m.s1, m.s2, m.layer
    x_a, x_j, ylo, yhi = sr["x_a"], sr["x_j"], sr["ylo"], sr["yhi"]
    T = min(int(yhi - ylo), 4)
    z_c, y_L = sr["z_c"], sr["y_L"]
    x_lo, x_hi = sr["x_slab"]
    G = elements(sr["tubes"], s3)
    P, D = list(G["P"]), list(G["D"])
    fx = x_a - 0.5
    ir_tube = {v for v in D if v[0] == fx and v[1] in (ylo - 0.5, yhi - 0.5)}
    conv = {v for v in ir_tube if v[2] <= z_c}
    j_home = {v for v in P if v[0] == x_j and v[1] in (ylo, yhi)}
    j_comp = set().union(*(c for c in nx.connected_components(G["P"]) if c & j_home))
    arch = [v for v in P if v not in j_comp]
    cheb = lambda a, b: max(abs(p - q) for p, q in zip(a, b))
    need_pd_j, need_pd, need_core = (T - 1) / 2, T / 2 - 1, T / 2 - 1
    # primal-dual: j against every dual vertex; the arch against the dual
    # features that are not its own converted tubes
    pd_j = min((cheb(a, b), a, b) for a in j_comp for b in D)
    pd_arch = min(((cheb(a, b), a, b) for a in arch for b in D if b not in conv),
                  default=(99, None, None))
    spatial = lambda v: {"x=0": v[0], f"x={s1}": s1 - v[0], "y=0": v[1], f"y={s2}": s2 - v[1]}
    temporal = lambda v: {"z=0": v[2], f"z={s3}": s3 - v[2]}
    fails = []
    for name, verts, need, exempt in (("dual", D, T - 0.5, ir_tube), ("primal", P, T, j_home)):
        worst = {}
        for v in verts:
            faces = dict(spatial(v), **({} if v in exempt else temporal(v)))
            for k, c in faces.items():
                if c < worst.get(k, (99,))[0]:
                    worst[k] = (c, v)
        fails += [f"{name}-boundary {k}: {c} < {need} at {v}" for k, (c, v) in worst.items() if c < need]
    if pd_j[0] < need_pd_j:
        fails.append(f"primal-dual (j) {pd_j[0]} < {need_pd_j} at {pd_j[1]}, {pd_j[2]}")
    if pd_arch[0] < need_pd:
        fails.append(f"primal-dual (arch) {pd_arch[0]} < {need_pd} at {pd_arch[1]}, {pd_arch[2]}")
    seg, _ = segments(G["P"], T, set())
    dseg, dseg_conv = segments(G["D"], T, conv)
    if seg is not None:
        fails.append(f"primal segments {seg[1]} and {seg[2]} only {seg[0]} apart")
    if dseg is not None:
        fails.append(f"dual segments {dseg[1]} and {dseg[2]} only {dseg[0]} apart")
    # displacement lines at the cut (x, y ranges; z = z_c .. z_c + w)
    clip = lambda u, lo, hi: max(lo - u, 0, u - hi)
    lines = {"core y=y_L": lambda v: max(clip(v[0], x_lo, x_hi), abs(v[1] - y_L), clip(v[2], z_c, z_c + 1)),
             "east edge": lambda v: max(clip(v[0], x_hi - 1, x_hi), clip(v[1], 0, y_L), clip(v[2], z_c, z_c + 1)),
             "west edge": lambda v: max(abs(v[0] - x_lo), clip(v[1], y_L, s2), clip(v[2], z_c, z_c + 1))}
    core = {}
    for name, dist in lines.items():
        core[name] = min((dist(v), v) for v in P + D)
        if core[name][0] < need_core:
            fails.append(f"{name}: {core[name][0]} < {need_core} at {core[name][1]}")
    # east twist line: chain lengths from the I/R tubes (dual) and from j
    # (primal), counted at the height of the cut
    at_cut = lambda v: max(clip(v[1], 0, y_L), clip(v[2], z_c, z_c + 1))
    twist = {"I/R": min((max(abs(x_hi - 1 - v[0]), at_cut(v)), v) for v in ir_tube),
             "j": min((max(abs(v[0] - (x_hi - 0.5)), at_cut(v)), v) for v in j_home)}
    for name, (c, v) in twist.items():
        if c < T:
            fails.append(f"east twist line ({name}): {c} < {T} at {v}")
    info = dict(T=T, lattice=(s1, s2, s3), z_c=z_c, y_L=y_L, x_slab=(x_lo, x_hi), primal_dual_j=pd_j[0],
                primal_dual_arch=pd_arch[0], cores={k: c[0] for k, c in core.items()},
                twist={k: c[0] for k, c in twist.items()},
                dual_pairs_with_converted_tube=dseg_conv)
    return info, fails


if __name__ == "__main__":
    import types
    sys.modules.setdefault("quimb", types.ModuleType("quimb"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, nargs="+", default=[6, 9, 12])
    ap.add_argument("--template", action="store_true", help="check the (12, 6) template instead")
    a = ap.parse_args()
    bad = False
    for d in ([None] if a.template else a.d):
        m = template_model() if d is None else ft_model(d)
        info, fails = check(m)
        print(f"{'template' if d is None else f'd={d}'}: {info} -> "
              f"{'PASS' if not fails else 'FAIL ' + '; '.join(fails)}", flush=True)
        bad |= bool(fails)
    sys.exit(1 if bad else 0)

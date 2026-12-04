"""Geometric pre-check for the arch Hadamard: must PASS before anything is launched.

The arch closure is a braid: the two converted strands, closed into each
other by the arch, form a dual loop, and the fresh primal pair is created
through it. The rules are those of the braid CNOT (clearance.py, Raussendorf,
Harrington and Goyal 2007 Sec. 6) with one target T = min(s_intra, 4), the
memory distance in both readout directions:
  primal-dual: a primal chain from a hole around a dual feature at clearance
    c and back has length 2c + 2, so c >= T/2 - 1. The converted tubes are
    the arch's own continuation through the dislocation and are exempt.
  dual-boundary: a dual chain from the arch to a lattice or time boundary
    has length c + 1/2, so c >= T - 1/2.
  primal-boundary (spatial faces): a primal chain from a hole to the face has
    length c, so c >= T.
  primal segments: two primal vertices that are far apart along the defect
    (more than 3T edges, or on different components) must be at least T apart
    (Manhattan). Pairs with a converted tube are only reported (see check).
  dual segments: the same rule for dual vertices (for H.H, the two arches).
  core: the dual features keep c >= T/2 - 1 from the dislocation line y = y_L
    (2412.09781 Sec. 4.1.2).

Usage: python diagnostics/ft/h_clearance.py --d 12 --clear 1.5 --core-gap 2 [--pre 3 --post 1]
"""
import argparse
import sys
from pathlib import Path

import networkx as nx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def half(v):
    return abs(v * 2) % 2 == 1


def elements(tubes, s3):
    """Primal and dual defect vertices of the tube list, plus the defect graph
    of each type. A column (x, y, zlo, zhi) with integer x, y is primal; with
    half-integer x, y it is a dual column whose edges sit at integer z. A
    single edge (zlo == zhi) is primal if one coordinate is half-integer, dual
    if two are."""
    G = {"P": nx.Graph(), "D": nx.Graph()}
    for t, (x, y, zlo, zhi) in enumerate(tubes):
        zhi = s3 if zhi is None else zhi
        if zlo != zhi:
            if not half(x) and not half(y):
                zs = range(int(zlo), int(zhi) + 1)
                nx.add_path(G["P"], [(x, y, z) for z in zs])
                for z in zs:
                    G["P"].nodes[(x, y, z)].setdefault("tube", t)
            else:
                for z in range(int(zlo), int(zhi) + 1):
                    G["D"].add_edge((x, y, z - 0.5), (x, y, z + 0.5))
            continue
        c = [x, y, zlo]
        h = [i for i in range(3) if half(c[i])]
        kind, axis = ("P", h[0]) if len(h) == 1 else ("D", [i for i in range(3) if not half(c[i])][0])
        u, v = list(c), list(c)
        u[axis] -= 0.5
        v[axis] += 0.5
        G[kind].add_edge(tuple(u), tuple(v))
    return G


def segments(Gk, T, own):
    """Closest pair of defect vertices that are far apart along the defect
    (more than 3T edges, or on different components) but less than T apart in
    space (Manhattan): (pairs without, pairs with a vertex in ``own``)."""
    man = lambda a, b: sum(abs(p - q) for p, q in zip(a, b))
    seg, seg_own = None, None
    V = list(Gk)
    for i, u in enumerate(V):
        near = [v for v in V[i + 1:] if man(u, v) < T]
        if not near:
            continue
        dist = nx.single_source_shortest_path_length(Gk, u, cutoff=3 * T)
        for v in near:
            if v in dist:
                continue
            if u in own or v in own:
                if seg_own is None or man(u, v) < seg_own[0]:
                    seg_own = (man(u, v), u, v)
            elif seg is None or man(u, v) < seg[0]:
                seg = (man(u, v), u, v)
    return seg, seg_own


def check(m):
    dl = m._dislocation
    s1, s2, s3 = m.s1, m.s2, m.layer
    (x1, y1), (x2, y2) = [c for i, c in m.qubits_index_coordinates if i == dl["target"]]
    s_intra = abs(y2 - y1)
    T = min(s_intra, 4)
    G = elements(dl["tubes"], s3)
    conv = {(x1, y1), (x2, y2)}
    # converted tubes: below the (last) cut; for H.H the second gate's are the
    # first gate's home columns, capped at its cut
    z_last = dl["stack2_yz"][1] if dl.get("stack2_yz") else dl["z_c"]
    own = {v for v in G["P"] if (v[0], v[1]) in conv and v[2] <= z_last}
    prim = [v for v in G["P"] if v not in own]
    dual = list(G["D"])
    cheb = lambda a, b: max(abs(p - q) for p, q in zip(a, b))
    man = lambda a, b: sum(abs(p - q) for p, q in zip(a, b))
    pd = min(cheb(a, b) for a in dual for b in prim)
    need_pd = T / 2 - 1
    bnd = {"x=0": min(v[0] for v in dual), f"x={s1}": min(s1 - v[0] for v in dual),
           "y=0": min(v[1] for v in dual), f"y={s2}": min(s2 - v[1] for v in dual),
           "z=0": min(v[2] for v in dual), f"z={s3}": min(s3 - v[2] for v in dual)}
    pb = {"x=0": min(v[0] for v in G["P"]), f"x={s1}": min(s1 - v[0] for v in G["P"]),
          "y=0": min(v[1] for v in G["P"]), f"y={s2}": min(s2 - v[1] for v in G["P"])}
    core = min(abs(v[1] - dl["y_L"]) for v in dual)
    # Pairs with a converted tube are reported, not failed: at d = 9 the old
    # gate has the creation bridge 2 cells from the lower tube's converted end
    # and still reaches distance 3 = T.
    seg, seg_conv = segments(G["P"], T, own)
    dseg, _ = segments(G["D"], T, set())
    fails = []
    if pd < need_pd:
        fails.append(f"primal-dual clearance {pd} < {need_pd}")
    fails += [f"dual-boundary {k}: {c} < {T - 0.5}" for k, c in bnd.items() if c < T - 0.5]
    fails += [f"primal-boundary {k}: {c} < {T}" for k, c in pb.items() if c < T]
    if core < need_pd:
        fails.append(f"dual-core clearance {core} < {need_pd}")
    if seg is not None:
        fails.append(f"primal segments {seg[1]} and {seg[2]} only {seg[0]} apart")
    if dseg is not None:
        fails.append(f"dual segments {dseg[1]} and {dseg[2]} only {dseg[0]} apart")
    odd = [v for v, k in G["D"].degree() if k % 2]
    info = dict(T=T, primal_dual=pd, dual_boundary=bnd, primal_boundary=pb, dual_core=core,
                dual_endpoints=odd, converted_tube_nearest=seg_conv)
    return info, fails


def model(d, clear, core_gap, pre, post, fresh_sep=None, n_gates=1, gap=0):
    from utils.cluster_model import MBQC_3D_cluster_state
    m = MBQC_3D_cluster_state(d, d, 1)
    g = min(d // 3, 4) if fresh_sep is None else fresh_sep
    for _ in range(pre):
        m.Id(0)
    for k in range(n_gates):
        if k:
            for _ in range(gap):
                m.Id(0)
        m.Hadamard_dislocation_bothstrands(0, closure="arch", fresh_sep=g, core_gap=core_gap,
                                           clear=clear)
    for _ in range(post):
        m.Id(0)
    return m



# The fault-tolerant settings (exact distance = memory's at every d, Stim
# HADAMARD / H.H IDENTITY, p = 0 pipeline regression _dbg_hft_pipeline.py).
H_FT = {6: dict(fresh_sep=2, clear=0.5, core_gap=1, pre=2, gap=0),
        9: dict(fresh_sep=3, clear=0.5, core_gap=1, pre=2, gap=1),
        12: dict(fresh_sep=4, clear=1.5, core_gap=2, pre=3, gap=2)}


def ft_model(d, n_gates=1, post=1):
    """The benchmark model at distance d: Id x pre; H [; Id x gap; H]; Id x post."""
    p = H_FT[d]
    return model(d, p["clear"], p["core_gap"], p["pre"], post, p["fresh_sep"], n_gates, p["gap"])


if __name__ == "__main__":
    import types
    sys.modules.setdefault("quimb", types.ModuleType("quimb"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--clear", type=float, default=0.5)
    ap.add_argument("--core-gap", type=int, default=1)
    ap.add_argument("--fresh-sep", type=int, default=None)
    ap.add_argument("--pre", type=int, default=2)
    ap.add_argument("--post", type=int, default=1)
    ap.add_argument("--hh", type=int, default=None, metavar="GAP",
                    help="two stacked gates with GAP Id layers between them")
    a = ap.parse_args()
    m = model(a.d, a.clear, a.core_gap, a.pre, a.post, a.fresh_sep,
              n_gates=1 if a.hh is None else 2, gap=a.hh or 0)
    info, fails = check(m)
    print(f"d={a.d} {m.s1}x{m.s2}x{m.layer} clear={a.clear} core_gap={a.core_gap} pre={a.pre} hh_gap={a.hh} "
          f"post={a.post}: {info} -> {'PASS' if not fails else 'FAIL ' + '; '.join(fails)}")
    sys.exit(1 if fails else 0)

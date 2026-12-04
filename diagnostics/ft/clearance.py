"""Geometric pre-check for CNOT_ft runs: must PASS before anything is launched.

Rules (Raussendorf, Harrington and Goyal 2007, Sec. 6), with T_X, T_Z the
volume-matched memory distances (T_X = min(s_intra, 4), T_Z = 4):
  Z sector: a dual chain from the dual loop to a lattice boundary (x, y or the
    time boundaries) has length c + 1/2 for clearance c, so c >= T_Z - 1/2.
  X sector: a primal chain from a hole around a dual strand at clearance c and
    back has length 2c + 2, so c >= T_X / 2 - 1.
  Z sector, mirror rule: a dual chain from the ring around a primal hole at
    clearance c and back has length 2c + 2, so also c >= T_Z / 2 - 1 (= 1 at
    every d). The ring must cross between the control's two holes, so this
    needs s_intra >= 3. At d = 6 (s_intra = 2) the rule is relaxed to Z
    distance > T_X (c >= 1/2). The gate's distance, min over sectors, then
    still equals the memory's.
  Z sector: two dual vertices that are far apart along the defect (more than
    3 T_Z edges) but close in space bound a short dual chain between distinct
    segments of the ring, so they must be at least T_Z apart (Manhattan).
  The dual loop must be one closed loop (no odd-degree dual vertices).

Usage: python diagnostics/ft/clearance.py --d 6 --s1-extra 2 --pad 3 3 --top 1 [--delta 1.5 --south-extra 0 --pre 3 --post 4]
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cnot_ft


def ends(e):
    i = [k for k, c in enumerate(e) if float(c) % 1 == 0]
    assert len(i) == 1, e
    out = []
    for s in (-0.5, 0.5):
        v = list(map(float, e)); v[i[0]] += s; out.append(tuple(v))
    return out


def check(m, T_X, T_Z=4):
    dual = [v for E in m.get_defect_tubes_dual().values() for e in E for v in ends(e)]
    deg = Counter(dual)
    odd = [v for v, k in deg.items() if k % 2]
    prim = set()
    for E in m.get_defect_tubes_primal().values():
        for e in E:
            i = [k for k, c in enumerate(e) if float(c) % 1 != 0]
            if len(i) == 1:
                for s in (-0.5, 0.5):
                    v = list(map(float, e)); v[i[0]] += s; prim.add(tuple(v))
    # distinct segments of the ring: close in space, far along the defect
    import networkx as nx
    Gd = nx.Graph()
    for E in m.get_defect_tubes_dual().values():
        for e in E:
            u, v = ends(e)
            Gd.add_edge(u, v)
    verts = list(Gd.nodes)
    seg = None
    for i, u in enumerate(verts):
        near = [v for v in verts[i + 1:] if sum(abs(a - b) for a, b in zip(u, v)) < T_Z]
        if not near:
            continue
        dist = nx.single_source_shortest_path_length(Gd, u, cutoff=3 * T_Z)
        for v in near:
            if v not in dist:
                m_uv = sum(abs(a - b) for a, b in zip(u, v))
                if seg is None or m_uv < seg[0]:
                    seg = (m_uv, u, v)
    s1, s2, s3 = m.s1, m.s2, m.layer
    bnd = {"x=0": min(v[0] for v in dual), f"x={s1}": min(s1 - v[0] for v in dual),
           "y=0": min(v[1] for v in dual), f"y={s2}": min(s2 - v[1] for v in dual),
           "z=0": min(v[2] for v in dual), f"z={s3}": min(s3 - v[2] for v in dual)}
    hole = min(max(abs(a - b) for a, b in zip(v, p)) for v in set(dual) for p in prim)
    # Z hole rule: 2c + 2 >= T_Z. At s_intra = 2 (T_X = 2) the ring must pass
    # between holes 2 apart, so c = 1/2 and Z distance 3 > T_X. This is
    # accepted because the gate's distance, min over sectors, then still
    # equals the memory's.
    need_b, need_h = T_Z - 0.5, (max(T_X, T_Z) if T_X >= 3 else T_X + 1) / 2 - 1
    fails = [f"boundary {k}: {c} < {need_b}" for k, c in bnd.items() if c < need_b]
    if hole < need_h:
        fails.append(f"hole clearance {hole} < {need_h}")
    if seg is not None:
        fails.append(f"dual segments {seg[1]} and {seg[2]} only {seg[0]} apart")
    if odd:
        fails.append(f"open dual loop at {odd}")
    return bnd, hole, fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--delta", type=float, default=1.5)
    ap.add_argument("--s1-extra", type=int, default=0)
    ap.add_argument("--south-extra", type=int, default=0)
    ap.add_argument("--pad", type=int, nargs=2, default=[0, 0])
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--pre", type=int, default=3)
    ap.add_argument("--post", type=int, default=4)
    ap.add_argument("--width", type=int, default=None)
    a = ap.parse_args()
    cnot_ft.set_pad(*a.pad, a.top)
    m = cnot_ft.braid(a.d, a.delta, a.s1_extra, a.south_extra, a.pre, a.post, a.width)
    T_X = min(a.d // 3 * 2 - a.d // 3, 4)
    bnd, hole, fails = check(m, T_X)
    print(f"d={a.d} lattice {m.s1}x{m.s2}x{m.layer} T_X={T_X} T_Z=4: boundary clearances {bnd}, "
          f"hole clearance {hole} -> {'PASS' if not fails else 'FAIL ' + '; '.join(fails)}")
    sys.exit(1 if fails else 0)

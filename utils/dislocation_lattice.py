"""Ramp-wedge dislocation RHG lattice (paper arXiv:2412.09781v3 §4.1.2, Fig. 5).

This module provides the lattice for the non-terminal per-qubit Hadamard.
`build_dislocation_lattice` is the vertical-cut construction described
below. `build_dislocation_lattice_hcut` is the horizontal-cut orientation
that the Hadamard gates use.

Geometry, in this codebase's coordinates (z = simulated time; each logical
qubit's two defect tubes sit at the same x, separated in y; the defect
line L runs along x):

  - Burgers vector b = (-1/2, -1/2, +1/2)  (the codebase's body diagonal —
    the RHG lattice maps to itself under b, swapping primal<->dual).
  - Displaced block = all pre-image qubits with y > y_d, displaced by
    u = f(z) * b,  f = clip((z - z_d)/w, 0, 1): rigid b-shift for
    z >= z_d + w, undisplaced below z_d, RAMP of distorted-but-full cells
    in between (pre-image adjacency kept; positions interpolate).
  - Slit W (invisible relabeling, "arbitrary"): at f = 1 the block's
    boundary plane (pre y = y_d + 1/2) lands EXACTLY on the exterior's
    y = y_d plane, type-swapped (primal<->dual). Nodes are merged by
    post-position; the block's own pre-image edges then provide the
    standard cross-slit adjacency. No distortion, no domain wall.
  - Core L (the "coloring conflict"): pre-image pairs straddling y_d with
    f > 0 are dropped — qubits and connections missing along the line
    (y_d, z in (z_d, z_d + w + 1/2)) x all x. Everywhere else the lattice
    is locally completely normal; the defect is detectable only by the
    monodromy around L (a loop crossing the ramp once and W once returns
    primal<->dual swapped).

A V-tube (punctured integer-(x,y) column) with y > y_d rides the ramp and
exits as an F-column at post (x-1/2, y-1/2) on half-integer z planes — a
site hole "in displaced coordinates" = plaquette hole in absolute terms.
A tube with y < y_d is untouched. A qubit with one tube on each side of
y_d therefore exits as a MIXED pair: the Hadamard defect.

Top surface: exterior ends at z = z_top; the block sticks up to
z_top + 1/2 (stepped readout surface, same mechanism as the terminal
half-cell mesa, which is the boundary special case of this construction).

Properties of this construction to know before using it:
 1. Since b is a lattice symmetry, the displacement field is bookkeeping:
    the only PHYSICAL structures are the core line(s) L, surface steps,
    the deleted-half-plane content of W, and the tube worldlines. "A tube
    rides the ramp" is a coordinate statement, not a physical event.
 2. core_mode='drop-edges' leaves degree-clipped X-measured qubits along
    L — each acts as a mini-cap (random-sign dephaser). That curtain
    decoheres any qubit whose correlation surfaces touch it. Use
    'nn-patch' (the paper's Fig-5 nearest-neighbour rule): the healed
    core is transparent. Single (upward) ramp: nn_cutoff=0.51 suffices;
    a bounded pocket's mirrored down-ramp band needs nn_cutoff=0.72.
 3. A W membrane / step edge running BETWEEN a qubit's two holes up
    through the readout surface condenses the Z-strings and kills the
    qubit; beside the pair it is harmless.
 4. With z_u set (bounded pocket) the readout is the plain z_top plane:
    pocket transit is a verified coherent identity, and a Fig-6 braid-
    back (F-arc annihilating on L + linked fresh V-pair) is a verified
    coherent teleport — but IDENTITY-class in this vertical orientation:
    the exterior y < y_d region is a W-free highway, so the logical
    routes around the membrane. The Hadamard needs the membrane
    transverse to the worldlines (bounded horizontal disk whose core
    loop encircles the tubes) so every input->output route crosses W
    exactly once. `build_dislocation_lattice_hcut` builds that
    orientation.
"""
import numpy as np
import networkx as nx

B_DEFAULT = (-0.5, -0.5, 0.5)


def _r(x):
    return round(float(x), 4)


def _pre_positions(s1, s2, z_top):
    """Standard RHG qubit positions (pre-image), mirroring
    generate_RHG_graph: primal = integer-link midpoints, dual = midpoints
    of links between (1/2,1/2,1/2)-shifted sites; window inclusive."""
    pos = {}  # (x,y,z) rounded -> kind
    # primal: exactly one half-integer coordinate
    for shift, kind in (((0, 0, 0), "primal"), ((0.5, 0.5, 0.5), "dual")):
        sx, sy, sz = shift
        # sites of this sublattice (pad 1 like generate_cells(pad=1))
        xs = np.arange(-1 + sx, s1 + 2 + sx)
        ys = np.arange(-1 + sy, s2 + 2 + sy)
        zs = np.arange(-1 + sz, z_top + 2 + sz)
        for axis in range(3):
            step = np.zeros(3)
            step[axis] = 0.5
            for x in xs:
                for y in ys:
                    for z in zs:
                        mp = (x + step[0], y + step[1], z + step[2])
                        if (-1e-9 <= mp[0] <= s1 + 1e-9
                                and -1e-9 <= mp[1] <= s2 + 1e-9
                                and -1e-9 <= mp[2] <= z_top + 1e-9):
                            pos[(_r(mp[0]), _r(mp[1]), _r(mp[2]))] = kind
    return pos


def _pre_neighbors(p):
    """The 4 pre-image face-edge partners of a FACE (dual-type) position:
    f +- e_i/2 for the two half-integer axes i of f."""
    half_axes = [i for i in range(3) if not np.isclose(p[i] % 1, 0)]
    out = []
    for ax in half_axes:
        for s in (-0.5, 0.5):
            q = list(p)
            q[ax] = _r(q[ax] + s)
            out.append(tuple(q))
    return out


def _kind_of_pos(p):
    """primal (1 half-coord) or dual (2 half-coords) by position."""
    nhalf = sum(0 if np.isclose(c % 1, 0) else 1 for c in p)
    return {1: "primal", 2: "dual"}.get(nhalf, None)


def build_dislocation_lattice(s1, s2, z_top, y_d=None, z_d=None, w=1,
                              z_u=None,
                              b=B_DEFAULT, tube_columns=(),
                              core_mode="drop-edges", nn_cutoff=0.51,
                              return_meta=False):
    """Build the ramp-wedge dislocation RHG graph.

    Args:
      s1, s2, z_top: window (pre-image), inclusive.
      y_d: slit plane (integer). Block = pre-image y > y_d. None = no
           dislocation (plain lattice; regression control).
      z_d: defect layer (integer); ramp = z in [z_d, z_d + w].
      w:   ramp width in cells.
      b:   Burgers vector (must be a half-body diagonal).
      tube_columns: iterable of (x, y) integer defect columns to puncture
           (pre-image; punctures follow the material through the ramp).
      core_mode: treatment of the core band (straddling pairs with f > 0):
           'drop-edges'   : drop the connections, keep the dangling qubits
                            (X-measured degree-clipped qubits — DEPHASING;
                            kept for regression/negative-control purposes).
           'remove-qubits': drop the connections AND delete the qubits in
                            the core band that lost bonds ("some qubits
                            are missing", Fig. 5) — erasures, not dephasers.
           'nn-patch'     : complete the distorted transition cells with
                            nearest-neighbour bonds in POST positions
                            (cutoff nn_cutoff) across the straddle.
           'nn+remove'    : nn-patch, then delete still-deficient core
                            qubits.

    Returns G (networkx, attrs pos/kind/pre/f) [, meta dict].
    """
    b = np.asarray(b, dtype=float)
    pre = _pre_positions(s1, s2, z_top)

    # puncture tube columns (pre-image). Entries are (cx, cy) for a
    # full-height column, or (cx, cy, zlo, zhi) for a z-ranged segment.
    # Half-integer (cx, cy) punctures the dual z-link column (F-tube).
    specs = []
    for t in tube_columns:
        if len(t) == 2:
            specs.append((float(t[0]), float(t[1]), -1e9, 1e9))
        else:
            specs.append((float(t[0]), float(t[1]), float(t[2]), float(t[3])))
    if specs:
        def punctured(p):
            for cx, cy, zlo, zhi in specs:
                if (np.isclose(p[0], cx) and np.isclose(p[1], cy)
                        and zlo - 1e-9 <= p[2] <= zhi + 1e-9):
                    return True
            return False
        pre = {p: k for p, k in pre.items() if not punctured(p)}

    def f_of(p):
        if y_d is None or p[1] <= y_d + 1e-9:
            return 0.0
        if z_d is None:
            return 0.0
        up = float(np.clip((p[2] - z_d) / w, 0.0, 1.0))
        if z_u is None:
            return up
        # bounded pocket: ramp back down over [z_u - w, z_u] (the W
        # membrane {y=y_d, z in (z_d, z_u)} is then a bounded rectangle
        # whose two long edges are nn-healable core lines; no material
        # jump at the top face)
        down = float(np.clip((z_u - p[2]) / w, 0.0, 1.0))
        return min(up, down)

    def post_of(p):
        f = f_of(p)
        return tuple(_r(c) for c in (np.asarray(p) + f * b)), f

    # nodes keyed by POST position -> merge = the slit identification
    post2id = {}
    G = nx.Graph()
    nid = 0
    merged = []
    for p in pre:
        q, f = post_of(p)
        if q in post2id:
            # merge: record; keep first id, note the second pre-image
            merged.append((q, post2id[q], p))
            G.nodes[post2id[q]].setdefault("pre2", p)
            continue
        kind = _kind_of_pos(q) if (f in (0.0, 1.0)) else pre[p]
        if kind is None:
            kind = pre[p]
        G.add_node(nid, pos=q, kind=kind, pre=p, f=f)
        post2id[q] = nid
        nid += 1

    # pre-image id lookup (pre pos -> node id), including merged aliases
    pre2id = {}
    for n, d in G.nodes(data=True):
        pre2id[d["pre"]] = n
        if "pre2" in d:
            pre2id[d["pre2"]] = n

    # edges: pre-image face-edge adjacency with the straddle rule
    n_core_dropped = 0
    for p, kind in pre.items():
        if kind != "dual":
            continue  # iterate faces only; each face-edge pair seen once
        u = pre2id.get(p)
        if u is None:
            continue
        for q in _pre_neighbors(p):
            if q not in pre:
                continue
            v = pre2id.get(q)
            if v is None or v == u:
                continue
            if y_d is not None:
                side_p = p[1] <= y_d + 1e-9
                side_q = q[1] <= y_d + 1e-9
                if side_p != side_q:
                    fb = f_of(p if not side_p else q)  # the block one
                    if fb > 1e-9:
                        n_core_dropped += 1
                        continue  # core: connection missing
                elif (z_u is not None and not side_p
                      and abs(f_of(p) - f_of(q)) >= 1 - 1e-9):
                    continue  # pocket top face: seamless, merge wires it
            G.add_edge(u, v)

    def _in_core_band(z, pad=0.0):
        if z_d + 1e-9 - pad < z <= z_d + w + 0.5 + pad + 1e-9:
            return True
        if z_u is not None and \
                z_u - w - 0.5 - pad - 1e-9 <= z < z_u + 0.5 + pad - 1e-9:
            return True
        return False

    core_band_nodes = []
    if y_d is not None and z_d is not None:
        for n, d in G.nodes(data=True):
            x, y, z = d["pos"]
            if abs(y - y_d) <= 0.5 + 1e-9 and _in_core_band(z):
                core_band_nodes.append(n)

    n_patched = 0
    if core_mode in ("nn-patch", "nn+remove") and core_band_nodes:
        # complete the distorted transition cells: NN bonds in POST
        # positions across the y_d straddle within the core band
        ext = [n for n in core_band_nodes
               if G.nodes[n]["pre"][1] <= y_d + 1e-9]
        blk = [n for n, d in G.nodes(data=True)
               if d["pre"][1] > y_d + 1e-9
               and abs(d["pos"][1] - y_d) <= 1.0
               and _in_core_band(d["pos"][2], pad=0.5)]
        for u in ext:
            pu = np.asarray(G.nodes[u]["pos"])
            for v in blk:
                if u == v or G.has_edge(u, v):
                    continue
                pv = np.asarray(G.nodes[v]["pos"])
                if np.linalg.norm(pu - pv) <= nn_cutoff:
                    G.add_edge(u, v)
                    n_patched += 1

    n_removed = 0
    if core_mode in ("remove-qubits", "nn+remove") and core_band_nodes:
        # delete core-band qubits left with deficient degree ("some
        # qubits are missing") — erasures instead of dephasers
        interior = [n for n in core_band_nodes
                    if 0.5 <= G.nodes[n]["pos"][0] <= s1 - 0.5
                    and G.degree(n) < 4]
        G.remove_nodes_from(interior)
        n_removed = len(interior)

    if return_meta:
        meta = {"merged": merged, "n_core_dropped": n_core_dropped,
                "n_patched": n_patched, "n_removed": n_removed,
                "post2id": post2id, "pre2id": pre2id}
        return G, meta
    return G


# ── audits ───────────────────────────────────────────────────────────────────

def audit(G, s1, s2, z_top, y_d=None, z_d=None, w=1, verbose=True):
    """Degree audit: interior nodes (away from window boundary, tubes and
    the core scar) must have the standard RHG degree 4; anomalies must be
    confined to the core line (y ~ y_d, z in [z_d, z_d + w + 1/2])."""
    anomalies = []
    n_interior = 0
    for n, d in G.nodes(data=True):
        x, y, z = d["pos"]
        interior = (0.5 <= x <= s1 - 0.5 and 0.5 <= y <= s2 - 0.5
                    and 0.5 <= z <= z_top - 0.5)
        if not interior:
            continue
        n_interior += 1
        deg = G.degree(n)
        if deg != 4:
            anomalies.append((n, d["pos"], d["pre"], deg))
    near_core = 0
    far = []
    for n, pos, prepos, deg in anomalies:
        if (y_d is not None and z_d is not None
                and abs(pos[1] - y_d) <= 1.0
                and z_d - 0.5 <= pos[2] <= z_d + w + 1.0):
            near_core += 1
        else:
            far.append((pos, prepos, deg))
    if verbose:
        print(f"audit: {G.number_of_nodes()} nodes, {G.number_of_edges()} "
              f"edges; {n_interior} interior, {len(anomalies)} deg!=4 "
              f"({near_core} near core, {len(far)} elsewhere)")
        for pos, prepos, deg in far[:20]:
            print(f"   far anomaly: post={pos} pre={prepos} deg={deg}")
    return anomalies, far


def burgers_circuit_check(G, meta, y_d, z_d, w=1, verbose=True):
    """Monodromy witness (Burgers circuit): lift a closed post-space loop
    around the core L back to PRE-image coordinates. Within the exterior,
    the ramp and the block, pre-images vary continuously; crossing the
    slit W through a merged node forces an alias jump pre -> pre2 = pre - b.
    A loop encircling L crosses W exactly once => net alias jump = b
    (monodromy = primal<->dual). A trivial loop nets zero.

    Implemented as signed crossing count of the merged plane
    {y = y_d, z >= z_d + w + 1/2} minus crossings of the (absent) plane
    below the core — i.e. we verify the identification surface TERMINATES
    at the core: merges exist only above z_d + w, while below z_d the two
    sides are pre-image-glued with no aliasing."""
    merged_pos = {m[0] for m in meta["merged"]}
    if not merged_pos:
        if verbose:
            print("burgers check: no merged nodes — no slit, no defect")
        return 0
    zs = sorted(p[2] for p in merged_pos)
    ys = {p[1] for p in merged_pos}
    ok_plane = (ys == {float(y_d)}) and zs[0] >= z_d + w + 0.5 - 1e-9
    # termination: below z_d there must be direct (non-aliased) cross-plane
    # edges at y_d, and none in the core band
    pos = {n: d["pos"] for n, d in G.nodes(data=True)}
    pre = {n: d["pre"] for n, d in G.nodes(data=True)}
    cross_below = cross_core = 0
    for u, v in G.edges():
        yu, yv = pre[u][1], pre[v][1]
        if (yu <= y_d) == (yv <= y_d):
            continue
        zc = max(pre[u][2], pre[v][2])
        if zc <= z_d + 1e-9:
            cross_below += 1
        elif zc < z_d + w - 1e-9:
            cross_core += 1
    winding = 1 if (ok_plane and cross_below > 0 and cross_core == 0) else 0
    if verbose:
        print(f"burgers check: merged plane y={ys}, z>= {zs[0]}; "
              f"cross-plane edges below core: {cross_below}, inside core "
              f"band: {cross_core} => monodromy "
              f"{'b (defect present)' if winding else 'ABSENT/ill-formed'}")
    return winding


def build_dislocation_lattice_hcut(s1, s2, z_top, y_L, z_c, w=1,
                                   b=(-0.5, -0.5, -0.5), tube_columns=(),
                                   core_mode="drop-edges", nn_cutoff=0.72,
                                   x_slab=None, stack2=None,
                                   return_meta=False):
    """Horizontal-cut dislocation (the Fig-5 orientation, transverse to
    the tube worldlines).

    The ENTIRE upper half-space z > z_c is displaced by the body diagonal
    b (b_z = -1/2: into the cut). Gluing at z_c:
      y <= y_L : slit W — seamless diagonal regluing (the displaced
                 boundary plane pre z_c+1/2 lands exactly on the exterior
                 z_c plane and is merged). Graph-locally standard;
                 crossed transversally by tubes: the puncture may either
                 follow the glued material (pre-column, stays site-type
                 in the displaced frame) or run straight in absolute
                 position (= the displaced frame's DUAL column: the
                 converted, plaquette-type continuation).
      y >  y_L : ramp — displacement interpolates over z in (z_c, z_c+w]:
                 distorted-but-full transition cells (pre-adjacency).
    Core L = the line (y ~ y_L, z ~ z_c..z_c+w) along x where jump meets
    ramp (mismatched straddling pairs handled per core_mode).

    The top surface is displaced UNIFORMLY: the readout is the single
    flat post-plane z_top - 1/2 (no step edge — the vertical-cut
    orientation's fatal string-condensing line does not exist here).
    Physical invariant: the y <= y_L side has one fewer half-plane
    between input and readout (the Burgers deficit).
    """
    b = np.asarray(b, dtype=float)
    pre = _pre_positions(s1, s2, z_top)

    specs = []
    for t in tube_columns:
        if len(t) == 2:
            specs.append((float(t[0]), float(t[1]), -1e9, 1e9))
        else:
            specs.append((float(t[0]), float(t[1]), float(t[2]), float(t[3])))
    if specs:
        def punctured(p):
            for cx, cy, zlo, zhi in specs:
                if (np.isclose(p[0], cx) and np.isclose(p[1], cy)
                        and zlo - 1e-9 <= p[2] <= zhi + 1e-9):
                    return True
            return False
        pre = {p: k for p, k in pre.items() if not punctured(p)}

    def _f_one(p, yl, zc):
        """Single-dislocation displacement factor at cut (yl, zc)."""
        if p[2] <= zc + 1e-9:
            return 0.0
        fz = 1.0 if p[1] <= yl + 1e-9 else \
            float(np.clip((p[2] - zc) / w, 0.0, 1.0))
        if x_slab is None:
            return fz
        # x-bounded slab (per-qubit defect): left face at x_lo = seamless
        # jump (b_x = -1/2 displaces INTO it -> merge); right face = a
        # lateral wedge over [x_hi - w, x_hi] (a jump there would leave a
        # vacancy sheet).
        x_lo, x_hi = x_slab
        if p[0] < x_lo - 1e-9:
            return 0.0
        gx = float(np.clip((x_hi - p[0]) / w, 0.0, 1.0))
        return min(fz, gx)

    def f_of(p):
        f1 = _f_one(p, y_L, z_c)
        if stack2 is None:
            return f1
        # second stacked dislocation (H.H = I test): parameters given in
        # the FIRST cut's displaced-frame coordinates (y_L2, z_c2 are
        # frame values; frame pos = pre + b for f1 = 1). Total shift for
        # z beyond both cuts = 2b = a full lattice vector.
        y_L2, z_c2 = stack2
        fp = tuple(np.asarray(p) + f1 * np.asarray(b))  # frame position
        f2 = _f_one(fp, y_L2, z_c2)
        return f1 + f2

    post2id = {}
    G = nx.Graph()
    nid = 0
    merged = []
    for p in pre:
        f = f_of(p)
        q = tuple(_r(c) for c in (np.asarray(p) + f * b))
        if q in post2id:
            merged.append((q, post2id[q], p))
            G.nodes[post2id[q]].setdefault("pre2", p)
            continue
        kind = _kind_of_pos(q) if abs(f - round(f)) < 1e-9 else pre[p]
        if kind is None:
            kind = pre[p]
        G.add_node(nid, pos=q, kind=kind, pre=p, f=f)
        post2id[q] = nid
        nid += 1

    pre2id = {}
    for n, d in G.nodes(data=True):
        pre2id[d["pre"]] = n
        if "pre2" in d:
            pre2id[d["pre2"]] = n

    n_core_dropped = 0
    core_pairs = []
    for p, kind in pre.items():
        if kind != "dual":
            continue
        u = pre2id.get(p)
        if u is None:
            continue
        fp = f_of(p)
        for q in _pre_neighbors(p):
            if q not in pre:
                continue
            v = pre2id.get(q)
            if v is None or v == u:
                continue
            fq = f_of(q)
            if abs(fp - fq) > 1e-9:
                # mismatched displacement. Legit cases:
                #  - ramp interior (both y > y_L): |df| <= 1/(2w): keep
                #    (distorted transition bond)
                #  - crossing z_c on the ramp side: keep (same)
                #  - crossing z_c on the jump side (df = 1): the merge
                #    supplies adjacency; the pre-edge would be wrong: drop
                #  - core ribbon (straddling y_L above z_c, df in (0,1)):
                #    core_mode decides
                side_p = p[1] <= y_L + 1e-9
                side_q = q[1] <= y_L + 1e-9
                if abs(fp - fq) >= 1 - 1e-9:
                    # full jump (df = 1): the merge wires this face
                    continue
                if core_mode == "keep-stretched":
                    pass  # distorted-but-FULL cells: keep the pre-bond
                          # as a stretched bond (Fig-5's rule)
                elif side_p != side_q and min(fp, fq) < 1.0 - 1e-9 \
                        and max(fp, fq) > 1e-9:
                    n_core_dropped += 1
                    core_pairs.append((u, v))
                    continue
            G.add_edge(u, v)

    n_patched = 0
    if core_mode == "nn-patch" and core_pairs:
        # heal the core ribbon: complete the distorted transition cells
        # with nearest-neighbour bonds in POST positions among nodes in
        # the ribbon neighbourhood (|y - y_L| <= 1, z in the cut band).
        # candidates: the genuinely distorted (fractional-f) ribbon nodes,
        # to be completed against nearby rigid nodes. Pairs of rigid nodes
        # are NEVER patched (the seam is standard; extra bonds there would
        # corrupt the invisible gluing).
        frac = [n for n, d in G.nodes(data=True) if 1e-9 < d["f"] < 1 - 1e-9
                and abs(d["pos"][1] - y_L) <= 1.5 + 1e-9]
        near = [n for n, d in G.nodes(data=True)
                if abs(d["pos"][1] - y_L) <= 1.5 + 1e-9
                and z_c - 0.6 <= d["pos"][2] <= z_c + w + 0.6]
        for u in frac:
            pu = np.asarray(G.nodes[u]["pos"])
            for v in near:
                if u == v or G.has_edge(u, v):
                    continue
                if 1e-9 < G.nodes[v]["f"] < 1 - 1e-9:
                    continue  # frac-frac pairs already pre-glued
                pv = np.asarray(G.nodes[v]["pos"])
                if np.linalg.norm(pu - pv) <= nn_cutoff:
                    G.add_edge(u, v)
                    n_patched += 1

    n_removed = 0
    if core_mode == "remove-qubits" and core_pairs:
        band = set()
        for u, v in core_pairs:
            for n in (u, v):
                if G.has_node(n) and G.degree(n) < 4 \
                        and 0.5 <= G.nodes[n]["pos"][0] <= s1 - 0.5:
                    band.add(n)
        G.remove_nodes_from(band)
        n_removed = len(band)

    if return_meta:
        meta = {"merged": merged, "n_core_dropped": n_core_dropped,
                "n_removed": n_removed, "n_patched": n_patched,
                "post2id": post2id, "pre2id": pre2id}
        return G, meta
    return G

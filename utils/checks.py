"""Syndrome checks of the measured RHG cluster.

A cube parity is a check when the cluster stabilizers fix its value.  Take
the X-measured nodes F at the cube's six face midpoints.  The product of
their stabilizers K_v = X_v prod_{w~v} Z_w is X on F times Z on the residual
R, the nodes next to an odd number of faces.  If every node of R is measured
in Z, the XOR of the outcomes on F and R is fixed, so it is a check.

Missing and Z-measured face nodes drop out of F.  A face measured in any
other basis (Y, a rotated angle) rules the cube out.  The same rule covers
the bulk, the input and readout planes, the side boundaries and defect
walls.  Where cells are deformed beyond cubes (a dislocation cut, a moving
defect), a local search on the graph finds them.

The value of a check may be 1 (a teleportation sign, say), so the pipeline
compares every check with its value on a noiseless reference sample.
"""
import glob
import hashlib
import os
from collections import Counter
from itertools import product

import networkx as nx
import numpy as np

RADII = (2, 3, 4)  # graph radii searched for a check around an unchecked node
MAX_FACES = 12     # largest check the local search may add
_FACES = [(-0.5, 0, 0), (0.5, 0, 0), (0, -0.5, 0), (0, 0.5, 0), (0, 0, -0.5), (0, 0, 0.5)]


def pos_key(p):
    return tuple(round(float(c), 6) for c in p)


def basis_of(label):
    """'X', 'Z' or None for a measurement-pattern label (0 means X)."""
    if isinstance(label, str):
        return label if label in ("X", "Z") else None
    return "X" if np.isclose(label, 0) else None


def _faces(pos2node, basis, centre):
    """X-measured face nodes of a cube (missing and Z-measured faces drop
    out), or None if a face is measured in another basis."""
    faces = set()
    for d in _FACES:
        v = pos2node.get(pos_key(np.add(centre, d)))
        if v is None or basis.get(v) == "Z":
            continue
        if basis.get(v) != "X":
            return None
        faces ^= {v}            # a node at two face positions cancels
    return faces


def _support(G, basis, faces):
    """Faces plus residual Z-legs, if every residual leg is Z-measured."""
    if not faces:
        return None
    legs = Counter(w for v in faces for w in G.neighbors(v))
    residual = {w for w, k in legs.items() if k % 2}
    if any(basis.get(w) != "Z" for w in residual):
        return None
    return tuple(sorted(faces | residual))


def _rref(M):
    """Reduced row echelon form of a boolean matrix over GF(2):
    (nonzero rows, pivot column of each)."""
    M, piv, r = M.copy(), [], 0
    for c in range(M.shape[1]):
        hit = np.nonzero(M[r:, c])[0]
        if not len(hit):
            continue
        M[[r, r + hit[0]]] = M[[r + hit[0], r]]
        others = np.nonzero(M[:, c])[0]
        M[others[others != r]] ^= M[r]
        piv.append(c)
        r += 1
        if r == len(M):
            break
    return M[:r], piv


def _local_check(G, basis, v, free, radius):
    """A small set F of ``free`` X-measured nodes, containing v and within
    ``radius`` hops of it, whose stabilizer product has only Z-measured
    residual legs; or None.  Solves the local parity equations over GF(2)
    and lowers the weight greedily along the null space."""
    ball = nx.single_source_shortest_path_length(G, v, cutoff=radius)
    var = [u for u in ball if u in free]
    col = {u: i for i, u in enumerate(var)}
    rows = sorted({w for u in var for w in G.neighbors(u) if basis.get(w) != "Z"})
    M = np.zeros((len(rows) + 1, len(var) + 1), dtype=bool)   # last column: rhs
    for r, w in enumerate(rows):
        for u in G.neighbors(w):
            if u in col:
                M[r, col[u]] = True
    M[-1, col[v]] = M[-1, -1] = True                          # F contains v
    R, piv = _rref(M)
    if piv and piv[-1] == len(var):
        return None                                           # no solution
    x = np.zeros(len(var), dtype=bool)
    x[piv] = R[:, -1]
    null = []
    for f in sorted(set(range(len(var))) - set(piv)):
        b = np.zeros(len(var), dtype=bool)
        b[f] = True
        b[piv] = R[:, f]
        null.append(b)
    improved = True
    while improved:
        improved = False
        for b in null:
            if (x ^ b).sum() < x.sum() and (x ^ b)[col[v]]:
                x ^= b
                improved = True
    return {var[i] for i in np.nonzero(x)[0]} if x.sum() <= MAX_FACES else None


def cube_checks(G, pos2node, basis):
    """Every check of the measured cluster, as {cube centre: node ids}.

    ``pos2node`` maps ``pos_key(position)`` to a node; on a dislocation
    lattice a node may appear at two positions.  ``basis`` maps each node to
    'X', 'Z' or None.  Primal cubes have half-integer centres, dual cubes
    integer ones; the candidate range comes from the node positions.

    Cells that are not cubes (the collapsed band at a dislocation cut,
    ragged spots of moving defects) are found from the graph: for every
    X-measured node in no check, the smallest valid product around it.

    Primal and dual checks are decoded by ONE matcher: across a dislocation
    cut a node is a primal face on one side and a dual face on the other.
    Matching needs every node in at most two checks.
    """
    pts = np.array(list(pos2node))
    lo, hi = np.floor(pts.min(0)), np.ceil(pts.max(0))
    checks, seen = {}, set()

    def add(centre, support):
        if support and support not in seen:
            seen.add(support)
            checks[pos_key(centre)] = support

    for offset in (0.5, 0.0):
        axes = [np.arange(l + offset, h + 1e-9, 1.0) for l, h in zip(lo, hi)]
        for centre in product(*axes):
            faces = _faces(pos2node, basis, centre)
            if faces:
                add(centre, _support(G, basis, faces))

    # Cells deformed beyond any cube (the collapsed band at a dislocation
    # cut, ragged spots of moving defects): for each X-measured node still in
    # no check, search the graph around it for the smallest valid product,
    # using only nodes in fewer than two checks.
    weight = Counter(v for s in checks.values() for v in s)
    for v in [u for u in G if basis.get(u) == "X" and not weight[u]]:
        if weight[v]:
            continue
        free = {u for u in G if basis.get(u) == "X" and weight[u] < 2}
        for radius in RADII:
            faces = _local_check(G, basis, v, free, radius)
            support = faces and _support(G, basis, faces)
            if support and all(weight[u] < 2 for u in support):
                add(G.nodes[v]["pos"], support)
                weight.update(support)
                break

    heavy = [v for v, k in weight.items() if k > 2]
    assert not heavy, f"nodes in more than two checks: {heavy[:10]}"
    return checks


def code_hash():
    """Short hash of the decoder source (utils/*.py), stored with results."""
    h = hashlib.sha1()
    for path in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "*.py"))):
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]

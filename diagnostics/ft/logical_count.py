"""Count and locate the minimum-weight logical errors of a run.

The decoding problem of one run is captured at sigma_0 (check matrix,
readouts). Every noisy measurement is an edge of the matching graph between
the (at most two) checks it lights, or between its check and the boundary.
A logical error that lights no check is a path from the boundary to the
boundary that flips a scored readout an odd number of times. A breadth-first
search over (check, readout parity) counts all such paths of minimum length,
with parallel edges counted separately. Both ends of a path lie on the one
boundary node, so the search finds each path once from each end, and the
counts are halved. Reported per scored qubit: the
minimum weight w (it equals the exact graphlike distance when the minimum
logical touches the boundary), the number of weight-w logicals, their
leading-order failure probability (sum over them of the product of the
flip probabilities at sigma_0), and where their edges sit (share of edge
uses per z, x and y). Logicals that are closed loops (no boundary) and
measurements in three or more checks are not counted; their numbers are
printed. Also reported: the logicals that flip at least one scored readout
(which fail a joint readout), their minimum weight, number and probability,
split by which readouts they flip.

Usage: python diagnostics/ft/logical_count.py --case cnot --basis Z --d 6 --p 0.075
"""
import argparse
import contextlib
import io
import sys
import types
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))
sys.modules.setdefault("quimb", types.ModuleType("quimb"))

import cnot_ft  # noqa: E402
from utils.noise_model import measurement_error_rates  # noqa: E402
from utils.pipeline import run_error_corrected  # noqa: E402


def capture(m, basis, sig):
    m._capture_decoder = True
    with contextlib.redirect_stdout(io.StringIO()):
        run_error_corrected(s1=m.s1, s2=m.s2, N=m.N, MBQC_model=m, noise_variance=sig,
                            noise_type="physical", shots=1, input_logical_basis=basis,
                            output_logical_basis=basis)
    return m._decoder


def edges(D, sig, scored):
    """(u, v, obs bits, p, node) per noisy measurement; u, v are checks or
    'B'. Also the counts of skipped hyperedges and of check-free flips that
    flip a readout (weight-1 logicals)."""
    H = D["H"].tocsc()
    noisy = [(q, th) for q, th in D["pattern"] if q not in D["noiseless"]]
    rates = measurement_error_rates(D["G"], sig, noisy)
    obs = defaultdict(int)
    for i in scored:
        out, _, bulk, _ = D["readouts"][i][0]
        for v, k in Counter(list(out) + list(bulk)).items():
            if k % 2:
                obs[v] ^= 1 << i
    E, hyper, w1 = [], 0, 0
    for q, _ in noisy:
        rows = H[:, q].indices if q < H.shape[1] else []
        if len(rows) > 2:
            hyper += 1
            continue
        if len(rows) == 0:
            w1 += obs[q] != 0
            continue
        u, v = (rows[0], rows[1]) if len(rows) == 2 else (rows[0], "B")
        E.append((u, v, obs[q], rates.get(q, 0.0), q))
    return E, hyper, w1


def _search(E, mask):
    """Breadth-first search over (check, readout parities under ``mask``)
    from the boundary. Returns the adjacency, distances, numbers and summed
    probabilities of shortest walks, and the visiting order."""
    adj = defaultdict(list)
    for k, (u, v, o, p, q) in enumerate(E):
        f = o & mask
        adj[u].append((v, f, k))
        adj[v].append((u, f, k))
    start = ("B", 0)
    dist, num, prob = {start: 0}, {start: 1}, {start: 1.0}
    order, dq = [start], deque([start])
    while dq:
        s = dq.popleft()
        if s[0] == "B" and s != start:
            continue                              # the boundary ends a path
        for v, f, k in adj[s[0]]:
            t = (v, s[1] ^ f)
            p = E[k][3]
            if t not in dist:
                dist[t] = dist[s] + 1
                num[t], prob[t] = 0, 0.0
                order.append(t)
                dq.append(t)
            if dist[t] == dist[s] + 1:
                num[t] += num[s]
                prob[t] += prob[s] * p
    return adj, dist, num, prob, order


# Both ends of a logical lie on the one boundary node, so the search finds
# every logical twice, once from each end. The counts and probabilities
# below are halved for that.

def count(E, bit):
    """Minimum boundary-to-boundary weight flipping ``bit``, the number of
    such logicals, their summed probability, and per-edge use counts."""
    adj, dist, num, prob, order = _search(E, 1 << bit)
    start, goal = ("B", 0), ("B", 1 << bit)
    if goal not in dist:
        return None
    # backward pass: number of shortest continuations to the goal, for edge use
    back = {goal: 1}
    use = Counter()
    for s in reversed(order):
        if s == goal or (s[0] == "B" and s != start):
            continue
        for v, f, k in adj[s[0]]:
            t = (v, s[1] ^ f)
            if t in back and dist.get(t) == dist[s] + 1:
                back[s] = back.get(s, 0) + back[t]
                use[k] += num[s] * back[t]
    return dist[goal], num[goal] // 2, prob[goal] / 2, use


def joint(E, bits):
    """Logicals that flip at least one of the readouts ``bits``, which is
    what fails a joint readout. Returns the minimum weight w over all of
    them, their number and summed probability at weight w, and the number
    at weight w for each nonzero flip pattern (a tuple of 0/1 per bit)."""
    mask = sum(1 << b for b in bits)
    _, dist, num, prob, _ = _search(E, mask)
    hits = {par: dist[("B", par)] for par in range(1, mask + 1)
            if par & mask == par and ("B", par) in dist}
    if not hits:
        return None
    w = min(hits.values())
    patt = {tuple((par >> b) & 1 for b in bits): num[("B", par)] // 2
            for par, dv in hits.items() if dv == w}
    pr = sum(prob[("B", par)] / 2 for par, dv in hits.items() if dv == w)
    return w, sum(patt.values()), pr, patt


def most_likely(E, bit):
    """The most probable boundary-to-boundary logical flipping ``bit``
    (Dijkstra with edge weight -log p), as (probability, edge indices)."""
    import heapq
    adj = defaultdict(list)
    for k, (u, v, o, p, q) in enumerate(E):
        if p > 0:
            adj[u].append((v, (o >> bit) & 1, k, -np.log(p)))
            adj[v].append((u, (o >> bit) & 1, k, -np.log(p)))
    start, goal = ("B", 0), ("B", 1)
    best, prev, heap = {start: 0.0}, {}, [(0.0, 0, start)]
    tick = 0
    while heap:
        c, _, s = heapq.heappop(heap)
        if c > best.get(s, np.inf) or s == goal:
            if s == goal:
                break
            continue
        if s[0] == "B" and s != start:
            continue
        for v, f, k, w in adj[s[0]]:
            t = (v, s[1] ^ f)
            if c + w < best.get(t, np.inf):
                best[t], prev[t] = c + w, (s, k)
                tick += 1
                heapq.heappush(heap, (c + w, tick, t))
    if goal not in best:
        return None
    path, s = [], goal
    while s != start:
        s, k = prev[s]
        path.append(k)
    return float(np.exp(-best[goal])), path[::-1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["cnot", "mem"], default="cnot")
    ap.add_argument("--basis", choices=["X", "Z"], default="Z")
    ap.add_argument("--d", type=int, default=6)
    ap.add_argument("--p", type=float, default=0.075)
    a = ap.parse_args()
    m = cnot_ft.ft_model(a.d, a.case)
    D = capture(m, a.basis, a.p)
    E, hyper, w1 = edges(D, a.p, (0, 1))
    tag = f"{a.case} {a.basis}->{a.basis} d={a.d} sig={a.p} ({m.s1}x{m.s2}x{m.layer})"
    print(f"{tag}: {len(E)} edges, {hyper} hyperedges skipped, {w1} check-free readout flips",
          flush=True)
    pos = D["G"].nodes
    for i in (0, 1):
        r = count(E, i)
        if r is None:
            print(f"  q{i}: no boundary-to-boundary logical", flush=True)
            continue
        w, n, pr, use = r
        tot = sum(use.values())
        hist = {lab: Counter() for lab in "zxy"}
        for k, c in use.items():
            xyz = pos[E[k][4]]["pos"]
            for ax, lab in ((2, "z"), (0, "x"), (1, "y")):
                hist[lab][int(np.floor(xyz[ax]))] += c / tot
        print(f"  q{i}: min weight {w}, {n} logicals, leading-order probability {pr:.3e}", flush=True)
        for lab in "zxy":
            print(f"    edge use over {lab}: " +
                  ", ".join(f"{k}:{v:.2f}" for k, v in sorted(hist[lab].items()) if v >= 0.005),
                  flush=True)
        ml = most_likely(E, i)
        if ml is not None:
            pml, path = ml
            pts = [tuple(round(c, 1) for c in pos[E[k][4]]["pos"]) + (round(E[k][3], 4),)
                   for k in path]
            print(f"    most likely logical: probability {pml:.3e}, {len(path)} flips "
                  f"(x, y, z, p): {pts}", flush=True)
    r = joint(E, (0, 1))
    if r is None:
        print("  joint: no boundary-to-boundary logical", flush=True)
    else:
        w, n, pr, patt = r
        print(f"  joint (q0 or q1 flipped): min weight {w}, {n} logicals, leading-order "
              f"probability {pr:.3e}; by flip pattern (q0, q1): "
              + ", ".join(f"{k}: {v}" for k, v in sorted(patt.items())), flush=True)

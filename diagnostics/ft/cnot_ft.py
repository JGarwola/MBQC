"""Exact checks of the clearance-scaled braid CNOT_ft(delta).

For each (d, delta): one capture run gives the checks and the readouts. The
X->X distance comes from a detector error model built straight from them
(one readout flip per noisy node, the same model test_cube_checks builds
through Stim, without simulating the circuit). Also reported: the minimal
error's positions, the X footprint, p=0 errors over a few shots, and the
distance of the volume-matched N=2 memory.

Usage: python diagnostics/ft/cnot_ft.py --d 6 9 12 --delta 0.5 1.5 [--s1-extra k] [--no-control]
"""
import argparse
import os
import contextlib
import io
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import stim

# The pipeline calls np.isclose on scalars millions of times. Same
# semantics for real scalars, without the array machinery; arrays fall back.
_isclose = np.isclose


def _fast_isclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    if isinstance(a, (float, int, np.floating, np.integer)) and \
            isinstance(b, (float, int, np.floating, np.integer)):
        return abs(a - b) <= atol + rtol * abs(b)
    return _isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)


np.isclose = _fast_isclose

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))

import utils.MBQC_model_with_decoding as mbqc
from cnot_diag import footprint
from utils.pipeline import run_error_corrected


def skip_simulation():
    """Replace the Stim reference sample by zeros. The checks, readouts and
    hence the distance do not depend on it; the p=0 shots then carry no
    information (the Choi test is the correctness check)."""
    import utils.pipeline as pl
    pl._reference_sample = lambda ideal: np.zeros(ideal.num_measurements, dtype=bool)


def capture(m, noise=0.01, shots=1, ntype="measurement", basis="X"):
    m._capture_decoder = True
    m._capture_surfaces = True
    with contextlib.redirect_stdout(io.StringIO()):
        res = run_error_corrected(s1=m.s1, s2=m.s2, N=m.N, MBQC_model=m, noise_variance=noise,
                                  noise_type=ntype, shots=shots, input_logical_basis=basis,
                                  output_logical_basis=basis)
    return m._decoder, m._captured, res


def dem(D, scored=(0, 1)):
    """Readout-flip DEM: node v flips the checks holding it an odd number of
    times and every scored observable whose readout holds it oddly."""
    det_of, obs_of = {}, {}
    for r, sup in enumerate(D["checks"].values()):
        for v, c in Counter(sup).items():
            if c % 2:
                det_of.setdefault(v, []).append(r)
    for i in scored:
        out, _, bulk, _ = D["readouts"][i][0]
        for v, c in Counter(list(out) + list(bulk)).items():
            if c % 2:
                obs_of.setdefault(v, []).append(i)
    lines, nodes = [], []
    for q, _ in D["pattern"]:
        if q in D["noiseless"] or (q not in det_of and q not in obs_of):
            continue
        t = [f"D{r}" for r in det_of.get(q, [])] + [f"L{i}" for i in obs_of.get(q, [])]
        lines.append("error(0.001) " + " ".join(t))
        nodes.append(q)
    lines.append(f"detector D{len(D['checks']) - 1}")
    return stim.DetectorErrorModel("\n".join(lines)), nodes


def hyperedges(D):
    """Single flips that light more than two checks. The graphlike search
    ignores them, so the distance is exact only when this count is 0."""
    n = Counter()
    for sup in D["checks"].values():
        for v, c in Counter(sup).items():
            if c % 2:
                n[v] += 1
    return sum(1 for q, _ in D["pattern"] if q not in D["noiseless"] and n[q] > 2)


def distance(D):
    model, nodes = dem(D)
    err = model.shortest_graphlike_error()
    # map each error term back to a node by its symptom set
    sym = {}
    for k, inst in enumerate(model.flattened()):
        if inst.type == "error":
            sym.setdefault(tuple(sorted(str(t) for t in inst.targets_copy())), []).append(nodes[k])
    G = D["G"]
    where = []
    for inst in err:
        key = tuple(sorted(str(t) for t in inst.targets_copy()))
        v = sym[key][0]
        where.append((tuple(round(c, 2) for c in G.nodes[v]["pos"]), G.degree(v)))
    return len(err), where


def coupling(cap, m):
    """For each output X surface, the input qubits it couples to. The input
    star of qubit j crosses j's hole-to-hole Z string once; any loop that
    wraps no hole crosses it an even number of times. So the parity of the
    surface's z = 0 overlap with that string is gauge invariant, unlike the
    side of the lattice the surface touches."""
    y1, y2 = sorted({c[1] for _, c in m.qubits_index_coordinates})
    xs = sorted({c[0] for _, c in m.qubits_index_coordinates})
    key = lambda p: tuple(round(2 * c) for c in p)
    out = []
    for surf in cap["surfaces"]:
        pts = {key(p) for p in surf if abs(p[2]) < 1e-6}
        out.append([j for j, x in enumerate(xs)
                    if sum(key((x, y + 0.5, 0)) in pts for y in range(y1, y2)) % 2])
    return out


PAD = (0, 0)       # (px, py): see _MBQC_arangement_of_qubits / MBQC_HOLE_PAD
TOP = 0            # extra rows above; s2 // 3 rows of the base are unchanged when
                   # (d + TOP) // 3 == d // 3 and 2 (d + TOP) // 3 == 2 d // 3


def set_pad(px, py, top=0):
    global PAD, TOP
    PAD, TOP = (px, py), top
    os.environ["MBQC_HOLE_PAD"] = f"{px},{py}"


def lattice(d, s1_extra):
    assert (d + TOP) // 3 == d // 3 and 2 * (d + TOP) // 3 == 2 * d // 3, "top rows move the holes"
    return d + s1_extra + 2 * PAD[0], d + PAD[1] + TOP


def coupling_z(cap, m):
    """Z-sector version of coupling(): the input Zbar of qubit j is a chain
    from its lower to its upper hole, which crosses the star of the lower
    hole once; a chain or loop that ends on no hole of j crosses it an even
    number of times."""
    key = lambda p: tuple(round(2 * c) for c in p)
    holes = {}
    for j, (x, y) in m.qubits_index_coordinates:
        holes.setdefault(j, []).append((x, y))
    out = []
    for surf in cap["surfaces"]:
        pts = {key(p) for p in surf if abs(p[2]) < 1e-6}
        row = []
        for j in sorted(holes):
            x, y = min(holes[j], key=lambda h: h[1])
            star = [(x + .5, y, 0), (x - .5, y, 0), (x, y + .5, 0), (x, y - .5, 0)]
            if sum(key(q) in pts for q in star) % 2:
                row.append(j)
        out.append(row)
    return out


def braid(d, delta, s1_extra=0, south_extra=1, pre=1, post=1, width=None):
    s1, s2 = lattice(d, s1_extra)
    m = mbqc.MBQC_3D_cluster_state(s1=s1, s2=s2, N=2)
    for _ in range(pre):
        m.Id(0)
    m.CNOT_ft(0, 1, delta=delta, south_extra=south_extra, width=width)
    for _ in range(post):
        m.Id(0)
    return m


def control(d, L, s1_extra=0):
    s1, s2 = lattice(d, s1_extra)
    m = mbqc.MBQC_3D_cluster_state(s1=s1, s2=s2, N=2)
    for _ in range(L):
        m.Id(0)
    return m


# The benchmark geometries (width-5 braid, every rule of clearance.py met).
# Distances X->X / Z->Z: d6 2/3, d9 3/4, d12 4/4.
FT_BRAID = dict(delta=1.5, south_extra=0, pre=3, post=4, width=5)
FT_LATTICE = {6: dict(s1_extra=6, pad=(2, 3), top=1),
              9: dict(s1_extra=3, pad=(2, 2), top=0),
              12: dict(s1_extra=0, pad=(2, 1), top=0)}


def ft_model(d, case):
    """The benchmark model: case "cnot" is the braid, case "mem" the N=2
    memory on the same padded lattice with the same number of layers."""
    g = FT_LATTICE[d]
    set_pad(*g["pad"], g["top"])
    m = braid(d, s1_extra=g["s1_extra"], **FT_BRAID)
    if case == "mem":
        m = control(d, m.layer, g["s1_extra"])
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, nargs="+", default=[6, 9, 12])
    ap.add_argument("--delta", type=float, nargs="+", default=[0.5])
    ap.add_argument("--s1-extra", type=int, default=0)
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--basis", default="X", choices=["X", "Z"])
    ap.add_argument("--south-extra", type=int, default=1)
    ap.add_argument("--pad", type=int, nargs=2, default=[0, 0])
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--width", type=int, default=None, help="dual strand separation (odd)")
    ap.add_argument("--no-sim", action="store_true",
                    help="skip the reference simulation; distance only")
    ap.add_argument("--allow-bad-geometry", action="store_true",
                    help="only for reproducing an old, known-short geometry")
    ap.add_argument("--pre", type=int, default=1)
    ap.add_argument("--post", type=int, default=1)
    ap.add_argument("--identity", action="store_true", help="calibrate on an N=2 memory")
    a = ap.parse_args()
    set_pad(*a.pad, a.top)
    if a.no_sim:
        skip_simulation()
    for d in a.d:
        for delta in a.delta:
            t0 = time.time()
            m = (braid(d, delta, a.s1_extra, a.south_extra, a.pre, a.post, a.width) if not a.identity
                 else control(d, 20, a.s1_extra))
            if not a.identity:
                from clearance import check
                fails = check(m, min(2 * d // 3 - d // 3, 4))[2]
                if fails and not a.allow_bad_geometry:
                    sys.exit(f"geometry fails the clearance check, not running: {fails}")
            # noise 1e-12 takes the Stim sampler; noise 0 falls back to Aer, which
            # needs the full tableau in memory (32 GB on the padded d = 9 lattice)
            D, cap, res = capture(m, noise=1e-12, shots=4, basis=a.basis)
            errs = [sum(r["logical_outcomes"][q]["error"] for r in res) for q in (0, 1)]
            out_x = [sum(p[0] for p in pts) / len(pts) for pts in cap["outX"]]
            n, where = distance(D)
            # coupling_z reads the wrong nodes for Z inputs (the N=2 memory gives
            # [[], []]), so the Z sector relies on the Choi test instead: the gate
            # fixes no output-only Zbar product, so any closed readout surface
            # must involve the inputs.
            cpl = coupling(cap, m) if a.basis == "X" else "-"
            nh = hyperedges(D)
            flags = getattr(m, "_surface_flags", [])
            line = (f"CNOT_ft {a.basis}->{a.basis} hyperedges={nh} d={d} s1={m.s1} s2={m.s2} pad={PAD} top={TOP} width={a.width} delta={delta} layers={m.layer}: distance {n}, "
                    f"footprint {footprint(cap, sum(out_x) / 2)}, coupling {cpl}, p=0 errors {errs if not a.no_sim else 'not simulated'}/4, "
                    f"minimal error {where}, surface flags {flags or 'none'}")
            if not a.no_control:
                Dc, _, _ = capture(control(d, m.layer, a.s1_extra), noise=1e-12, basis=a.basis)
                line += f", N=2 memory {distance(Dc)[0]}"
            print(line + f"  [{time.time() - t0:.0f} s]", flush=True)

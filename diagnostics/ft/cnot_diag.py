"""Stage-1 CNOT diagnostics: exact distance, footprint and the minimal error.

For each existing braid and d, one 1-shot capture gives the decoding problem
and the correlation surfaces.  Reported: the exact graphlike distance, the
X-basis footprint (which inputs each output surface touches; a CNOT has
exactly one surface touching both), the positions of the minimal
undetectable error, and the distance of the volume-matched N=2 memory.

Usage: python diagnostics/ft/cnot_diag.py compact1 compact2 compact3 legacy mixed [--d 6 9 12]
"""
import contextlib
import io
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "verification"))

import utils.MBQC_model_with_decoding as mbqc
from test_cube_checks import stim_problem
from utils.pipeline import run_error_corrected


def run(m, inb="X", outb="X"):
    m._capture_decoder = True
    m._capture_surfaces = True
    with contextlib.redirect_stdout(io.StringIO()):
        run_error_corrected(s1=m.s1, s2=m.s2, N=m.N, MBQC_model=m, noise_variance=0.05,
                            noise_type="physical", shots=1, input_logical_basis=inb,
                            output_logical_basis=outb)
    return m._decoder, m._captured


def distance(D, scored=(0, 1)):
    err = stim_problem(D, list(scored)).shortest_graphlike_error()
    nodes = [e.circuit_error_locations[0].instruction_targets.targets_in_range[0].gate_target.value
             for e in err]
    return len(err), nodes


def footprint(cap, x_split):
    touched = []
    for surf in cap["surfaces"]:
        z0 = [p for p in surf if abs(p[2]) < 1e-6]
        touched.append(sorted({0 if p[0] < x_split else 1 for p in z0}))
    return touched


def braid(kind, d):
    m = mbqc.MBQC_3D_cluster_state(s1=d, s2=d, N=2)
    m.Id(0)
    if kind.startswith("compact"):
        m.CNOT_compact_legacy(0, 1, rail_gap=int(kind[-1]))
    else:
        m.CNOT(0, 1)
    m.Id(0)
    return m


def control(d, L):
    m = mbqc.MBQC_3D_cluster_state(s1=d, s2=d, N=2)
    for _ in range(L):
        m.Id(0)
    return m


def describe(D, nodes):
    G = D["G"]
    return [(tuple(round(c, 2) for c in G.nodes[v]["pos"]), G.degree(v)) for v in nodes]


def main(kinds, ds=(6, 9, 12)):
    for kind in kinds:
        if kind == "mixed":
            from mixed_cnot_pipeline import MixedCNOTModel
            for inb in ("X", "Z"):
                D, cap = run(MixedCNOTModel(), inb, inb)
                dist, nodes = distance(D)
                print(f"mixed (9,6) {inb}->{inb}: distance {dist}, minimal error {describe(D, nodes)}",
                      flush=True)
            continue
        for d in ds:
            m = braid(kind, d)
            L = m.layer
            D, cap = run(m)
            out_x = [sum(p[0] for p in pts) / len(pts) for pts in cap["outX"]]
            dist, nodes = distance(D)
            Dc, _ = run(control(d, L))
            dc, _ = distance(Dc)
            print(f"{kind} d={d} layers={L}: distance {dist} (N=2 memory control {dc}), "
                  f"footprint {footprint(cap, sum(out_x) / 2)}, minimal error {describe(D, nodes)}",
                  flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    ds = [int(a) for a in args[args.index("--d") + 1:]] if "--d" in args else (6, 9, 12)
    main([a for a in args[:args.index("--d")]] if "--d" in args else args, ds)

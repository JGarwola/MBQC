"""Exact tests of the decoder's checks (utils/checks.py) on every gate family.

For each family the decoding problem is captured from run_error_corrected
(``model._capture_decoder``) and tested without sampling.

1. Determinism.  Stim builds a detector error model with one DETECTOR per
   check and one OBSERVABLE per scored logical readout.  It refuses any
   detector or observable that the noiseless circuit does not fix.
2. Distance.  The shortest undetected logical error made of single outcome
   flips (an X_ERROR before every noisy measurement) must be at least the
   family's expected distance.  A check equal to a logical observable would
   leave no undetected logical error at all, which also fails here.
3. Single faults, for families of distance >= 3.  Every single outcome flip
   is decoded and read through the pipeline's own readout (``evaluate``)
   with no logical error (uniform weights, so this tests the code, not the
   weights).  A single v2 noise source can flip several outcomes at once (a
   CZ's x noise reaches every later neighbour, a "hook"); none may cause a
   logical error without lighting a check.  Sources that light checks but
   are miscorrected are counted and printed: they are a property of
   matching with marginal weights, not of the checks.

Known exception: the injection's punctual qubit q* has distance 1 by
design.  Readouts of logical Ybar are checked for
determinism of the detectors only.

Run:  python3 verification/test_cube_checks.py [--quick]
"""
import contextlib
import io
import os
import sys
from collections import Counter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np
import pymatching
import stim

import utils.MBQC_model_with_decoding as mbqc
from utils.noise_model import readout_map
from utils.pipeline import _to_stim, run_error_corrected


def capture(s1, s2, N, build, inb, outb, **kw):
    """Decoding problem of one family (a 1-shot noisy run with the hook)."""
    m = mbqc.MBQC_3D_cluster_state(s1, s2, N)
    build(m)
    m._capture_decoder = True
    with contextlib.redirect_stdout(io.StringIO()):
        run_error_corrected(s1=s1, s2=s2, N=N, MBQC_model=m, noise_variance=0.05,
                            noise_type="physical", shots=1, input_logical_basis=inb,
                            output_logical_basis=outb, **kw)
    return m._decoder


def stim_problem(D, scored):
    """Stim circuit with readout flips on the noisy nodes, a DETECTOR per
    check and an OBSERVABLE per scored single-basis readout."""
    qc = D["qc"]
    noisy = {q: 1e-3 for q, _ in D["pattern"] if q not in D["noiseless"]}
    circ, _, rec_clbits, _ = _to_stim(qc, noisy)
    rec_of_mbit = {}
    for k, clbit in enumerate(rec_clbits):
        reg, idx = qc.find_bit(clbit).registers[0]
        if reg.name == "m":
            rec_of_mbit[idx] = k
    n_rec = len(rec_clbits)

    def targets(nodes):
        odd = [v for v, k in Counter(nodes).items() if k % 2]
        return [stim.target_rec(rec_of_mbit[D["node_to_mbit"][v]] - n_rec) for v in odd]

    for support in D["checks"].values():
        circ.append("DETECTOR", targets(support))
    for i in scored:
        if len(D["readouts"][i]) == 1:          # a Ybar readout has two terms
            out, _, bulk, _ = D["readouts"][i][0]
            circ.append("OBSERVABLE_INCLUDE", targets(list(out) + list(bulk)), i)
    return circ


def single_faults(D, scored):
    """(bad, miscorrected): single faults that break the logical readout.
    ``bad`` lists single flips decoded wrongly and single noise sources that
    flip a readout without lighting a check; ``miscorrected`` counts noise
    sources that light checks but decode wrongly."""
    H, ref, evaluate = D["H"], D["ref_outcomes"], D["evaluate"]
    matcher = pymatching.Matching.from_check_matrix(H)
    noisy = [(q, th) for q, th in D["pattern"] if q not in D["noiseless"]]
    sources = readout_map(D["G"], noisy)[0].tocsc()
    faults = [("flip", [q]) for q, _ in noisy]
    faults += [("source", [noisy[j][0] for j in sources[:, k].indices])
               for k in range(sources.shape[1])]
    bad, miscorrected = [], 0
    for kind, nodes in faults:
        b = ref.copy()
        b[nodes] ^= 1
        syndrome = (H @ (b ^ ref)) % 2
        bc = b ^ matcher.decode(syndrome)
        wrong = any(evaluate(D["readouts"][i][0], b, bc)[0]
                    != evaluate(D["readouts"][i][0], ref, ref)[0] for i in scored)
        if wrong and kind == "source" and syndrome.any():
            miscorrected += 1
        elif wrong:
            bad.append((kind, tuple(nodes)))
    return bad, miscorrected


def Id(L, qubits=(0,)):
    return lambda m: [m.Id(q) for _ in range(L) for q in qubits]


def seq(*steps):
    return lambda m: [step(m) for step in steps]


def bothstrands(n):
    return seq(Id(2), *[lambda m: m.Hadamard_dislocation_bothstrands(0, closure="arch")] * n,
               Id(1))


def rebit(dual):
    def build(m):
        m.layer = 0
        if dual:
            m.qubit_basis = ["F", "V"]
            m.S_rebit_dual(qubits_id=1, ir_qubit_id=0, closure="arch")
        else:
            m.qubit_basis = ["V", "F"]
            m.S_rebit(qubits_id=1, ir_qubit_id=0)
    return build


NB = dict(noiseless_input=True, noiseless_output=True, noiseless_boundary_margin=0.5)

# name: (s1, s2, N, build, input, output, scored qubits, expected distance, kwargs)
FAMILIES = {
    "mem XX d9 L10": (9, 9, 1, Id(10), "X", "X", [0], 3, {}),
    "mem ZZ d9 L7": (9, 9, 1, Id(7), "Z", "Z", [0], 3, {}),
    "memar d9 L7 nb": (9, 9, 1, Id(7), "X", "X", [0], 3, NB),
    "sq X d9": (9, 9, 1, seq(Id(1), lambda m: m.X(0), Id(1)), "X", "X", [0], 3, {}),
    "sq Z d9": (9, 9, 1, seq(Id(1), lambda m: m.Z(0), Id(1)), "X", "X", [0], 3, {}),
    "cnot XX d9": (9, 9, 2, seq(Id(1), lambda m: m.CNOT_compact_legacy(0, 1, rail_gap=1), Id(1)),
                   "X", "X", [0, 1], 3, {}),
    "hbs XZ d9": (9, 9, 1, bothstrands(1), "X", "Z", [0], 3, {}),
    "hbs ZX d9": (9, 9, 1, bothstrands(1), "Z", "X", [0], 3, {}),
    "hh XX d9": (9, 9, 1, bothstrands(2), "X", "X", [0], 3, {}),
    "ctrl Id12 XX (12,6)": (12, 6, 2, Id(12), "X", "X", [0, 1], 2, {}),
    "ctrl Id12 ZZ (12,6)": (12, 6, 2, Id(12), "Z", "Z", [0, 1], 2, {}),
    "rebit dual A'": (12, 6, 2, rebit(True), "X", ["Z", "X"], [0, 1], 2, {}),
    "rebit dual B'": (12, 6, 2, rebit(True), "Z", ["X", "X"], [0], 2, {}),
    "rebit orig A": (12, 6, 2, rebit(False), "X", ["Z", "X"], [0, 1], 2, {}),
    "rebit orig B": (12, 6, 2, rebit(False), "Z", ["X", "Z"], [0, 1], 2, {}),
    "inject X": (6, 6, 1, seq(lambda m: m.inject_state(0, "X"), Id(3)), "X", "X", [0], 1, {}),
    "inject Z": (6, 6, 1, seq(lambda m: m.inject_state(0, "Z"), Id(3)), "X", "Z", [0], 1, {}),
    "inject Y": (6, 6, 1, seq(lambda m: m.inject_state(0, "Y"), Id(3)), "X", "Y", [0], 1, {}),
    "midline H XZ d6": (6, 6, 1, seq(Id(2), lambda m: m.Hadamard_dislocation(0), Id(1)),
                        "X", "Z", [0], 2, {}),
    "midline H ZX d6": (6, 6, 1, seq(Id(2), lambda m: m.Hadamard_dislocation(0), Id(1)),
                        "Z", "X", [0], 2, {}),
    "halfcell H XZ d6": (6, 6, 1, seq(Id(4), lambda m: m.Hadamard_global_halfcell()),
                         "X", "Z", [0], 2, {}),
    "halfcell H ZX d6": (6, 6, 1, seq(Id(4), lambda m: m.Hadamard_global_halfcell()),
                         "Z", "X", [0], 2, {}),
    "mesa H(q0) (12,6)": (12, 6, 2, seq(Id(4), lambda m: m.Hadamard_halfcell(0)),
                          "X", ["Z", "X"], [0, 1], 2, {}),
}
QUICK = ["mem XX d9 L10", "mem ZZ d9 L7", "hbs XZ d9", "rebit dual A'", "inject X"]


def main():
    names = QUICK if "--quick" in sys.argv else list(FAMILIES)
    failed = []
    for name in names:
        s1, s2, N, build, inb, outb, scored, d_min, kw = FAMILIES[name]
        D = capture(s1, s2, N, build, inb, outb, **kw)
        circ = stim_problem(D, scored)
        try:
            circ.detector_error_model()
            distance = (len(circ.shortest_graphlike_error())
                        if circ.num_observables else d_min)    # Ybar: detectors only
        except ValueError as e:
            print(f"FAIL {name}: {str(e).splitlines()[0]}")
            failed.append(name)
            continue
        bad, miscorrected = single_faults(D, scored) if d_min >= 3 else ([], 0)
        ok = distance >= d_min and not bad
        print(f"{'PASS' if ok else 'FAIL'} {name:22s} checks={len(D['checks']):5d} "
              f"distance={distance} (need {d_min}) single-fault errors={len(bad)} "
              f"miscorrected hook sources={miscorrected}"
              + (f" e.g. {bad[:3]}" if bad else ""), flush=True)
        if not ok:
            failed.append(name)
    print("ALL PASS" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

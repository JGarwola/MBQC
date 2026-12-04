"""End-to-end error-corrected MBQC pipeline driver.

`run_error_corrected(...)` is the canonical entry point of the repo: build the
RHG graph for the gate model, derive the measurement pattern, construct the
frame-tracked Qiskit circuit, sample it (Stim, or Aer as a fallback) under
the chosen noise model, then per shot: evaluate every cube check
(utils/checks.py), decode with one PyMatching (MWPM) matcher, flip the
corrected outcomes, and read each logical qubit off its correlation surface
(dict with keys error / out_parity / bulk_parity / input_parity).  Fidelity
= fraction of shots with error == 0 on all qubits.

Canonical regression: verification/_dbg_io_matrix.py (run it after ANY change
here or in the modules this driver composes).
"""

import os

import networkx as nx
import numpy as np
import pymatching
from scipy.sparse import csc_matrix
from .checks import basis_of, cube_checks, pos_key
from .circuit_builder import (
    _encoding_at_z,
    get_measurement_pattern_from_MBQC_model,
    ybar_support_bases,
)
from .pauli_frame import build_circuit_3d_with_frame_tracking
from .gf2 import (
    solve_gf2,
    solve_gf2_coset_min_weight,
)
from .rhg_graph import (
    generate_RHG_graph_with_MBQC_circuit,
)

_STIM_GATES = {"h": "H", "cz": "CZ", "s": "S", "sdg": "S_DAG", "x": "X",
               "y": "Y", "z": "Z", "id": "I", "cx": "CX"}


def _stim_rz(theta):
    """Stim gate equal to rz(theta) up to a global phase, or None if rz(theta)
    is not Clifford.  rz(theta) ~ diag(1, e^{i theta})."""
    k = theta / (np.pi / 2)
    if not np.isclose(k, round(k), atol=1e-9):
        return None
    return ("I", "S", "Z", "S_DAG")[int(round(k)) % 4]


def _to_stim(qc, flip_probs=None):
    """``qc`` in Stim: (noisy circuit, noiseless circuit, clbit of each M
    record, qubit of each M record), or None if some instruction has no Stim
    equivalent.  ``flip_probs`` (circuit qubit index -> p) puts an
    ``X_ERROR(p)`` before each measurement of that qubit, which is exactly
    Aer's 'measure' error.  ``rz`` by a multiple of pi/2 maps to S/Z/S_DAG."""
    import stim

    circ, ideal = stim.Circuit(), stim.Circuit()
    rec_clbits, rec_qubits = [], []
    for inst in qc.data:
        name = inst.operation.name
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if name == "measure":
            p = (flip_probs or {}).get(qs[0], 0.0)
            if p > 0:
                circ.append("X_ERROR", qs, min(p, 1.0))
            circ.append("M", qs)
            ideal.append("M", qs)
            rec_clbits.append(inst.clbits[0])
            rec_qubits.append(qs[0])
        elif name == "barrier":
            continue
        elif name in _STIM_GATES and not inst.clbits:
            circ.append(_STIM_GATES[name], qs)
            ideal.append(_STIM_GATES[name], qs)
        elif name == "rz" and _stim_rz(float(inst.operation.params[0])):
            g = _stim_rz(float(inst.operation.params[0]))
            circ.append(g, qs)
            ideal.append(g, qs)
        else:
            return None
    return circ, ideal, rec_clbits, rec_qubits


def _windowed_reference_sample(ideal):
    """A noiseless sample of ``ideal`` from a reordered copy that keeps few
    qubits alive.

    Stim's own reference sample simulates every qubit at once (hours on
    the padded d = 12 lattices). Gates on different qubits commute, so the
    operations may run in any order that keeps each qubit's own sequence.
    Qubits are ranked by a bandwidth-reducing order (reverse Cuthill-McKee
    on the two-qubit gates). CZs commute with each other, so a CZ waits only
    for the last non-CZ operation on its qubits, and a non-CZ operation
    waits for everything before it on its qubit. A qubit then lives from
    its own rank to about that of its last partner, and its slot is reset
    and reused after its last operation. Resetting an unmeasured slot
    traces it out, which leaves the other outcomes' distribution unchanged.
    Any valid sample serves as the frame sampler's reference, because its
    random part is uniform over the same subspace."""
    import stim
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    ops = []
    for inst in ideal:
        t = [x.value for x in inst.targets_copy()]
        k = 2 if inst.name in ("CZ", "CX") else 1
        ops.extend((inst.name, tuple(t[i:i + k])) for i in range(0, len(t), k))
    n = ideal.num_qubits
    pairs = np.array([q for _, q in ops if len(q) == 2], dtype=np.int64).reshape(-1, 2)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    rank = np.empty(n, dtype=np.int64)
    rank[reverse_cuthill_mckee((g + g.T).tocsr(), symmetric_mode=True)] = np.arange(n)
    barrier = np.full(n, -1, dtype=np.int64)    # key of the last non-CZ op
    last = np.full(n, -1, dtype=np.int64)       # key of the last op of any kind
    keys = np.empty(len(ops), dtype=np.int64)
    for i, (name, q) in enumerate(ops):
        if name == "CZ":
            k = max(max(rank[x] for x in q), max(barrier[x] for x in q))
        else:
            k = max(max(rank[x] for x in q), max(last[x] for x in q))
        for x in q:
            last[x] = max(last[x], k)
            if name != "CZ":
                barrier[x] = k
        keys[i] = k
    order = np.argsort(keys, kind="stable")
    final = {}
    for j, i in enumerate(order):
        for x in ops[i][1]:
            final[x] = j
    rec = np.cumsum([name == "M" for name, _ in ops]) - 1
    slot, free, used, back = {}, [], 0, []
    circ = stim.Circuit()
    for j, i in enumerate(order):
        name, q = ops[i]
        for x in q:
            if x not in slot:
                if free:
                    slot[x] = free.pop()
                    circ.append("R", [slot[x]])
                else:
                    slot[x] = used
                    used += 1
        circ.append(name, [slot[x] for x in q])
        if name == "M":
            back.append(rec[i])
        for x in q:
            if final[x] == j:
                free.append(slot.pop(x))
    out = np.empty(ideal.num_measurements, dtype=bool)
    out[np.asarray(back, dtype=np.int64)] = np.asarray(circ.reference_sample(), dtype=bool)
    return out


def _reference_sample(ideal):
    """One noiseless sample of the Stim circuit ``ideal`` (bool per record).

    The tableau simulation takes minutes at d >= 12 and depends only on the
    circuit, so it is cached on disk under ``$MBQC_STIM_CACHE`` (default
    ``~/.cache/mbqc_stim_ref``), keyed by a hash of the circuit."""
    import hashlib

    cache = os.environ.get("MBQC_STIM_CACHE",
                           os.path.join(os.path.expanduser("~"), ".cache", "mbqc_stim_ref"))
    path = os.path.join(cache, hashlib.sha256(str(ideal).encode()).hexdigest() + ".npy")
    try:
        ref = np.load(path)
        if ref.shape != (ideal.num_measurements,):
            raise ValueError("stale reference sample")
        return ref
    except (OSError, ValueError, EOFError):
        pass
    ref = _windowed_reference_sample(ideal)
    try:
        os.makedirs(cache, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp.npy"
        np.save(tmp, ref)
        os.replace(tmp, path)
    except OSError:
        pass
    return ref


def _memory_strings(qc, rec_clbits, recs):
    """Qiskit memory strings, one per row of the record matrix ``recs``:
    registers joined by spaces in reverse order, each written high bit
    first.  A clbit measured twice keeps its later record."""
    pos, offset, seps = {}, 0, []
    for reg in reversed(qc.cregs):
        for i, bit in enumerate(reg):
            pos[bit] = offset + reg.size - 1 - i
        offset += reg.size + 1
        seps.append(offset - 1)
    arr = np.full((len(recs), offset - 1), ord("0"), dtype=np.uint8)
    arr[:, seps[:-1]] = ord(" ")
    for col, clbit in enumerate(rec_clbits):
        arr[:, pos[clbit]] = ord("0") + recs[:, col].astype(np.uint8)
    return [row.tobytes().decode() for row in arr]


def _sample_with_classical_flips(qc, shots, flip_probs=None, rng=None,
                                 readout_flips=None):
    """Counts of ``qc`` sampled by Stim with random readout flips, or None if
    the circuit has no Stim translation (the caller then uses Aer).

    Independent flips: ``flip_probs`` maps circuit qubit index -> flip
    probability.  Correlated flips (the physical GKP model): ``readout_flips
    = (col, F)`` with ``F`` a ``(shots, k)`` boolean matrix and ``col``
    mapping circuit qubit index -> column; every measurement record of that
    qubit is XORed with its column, so a mode read twice gives the same
    outcome twice (one homodyne).  The pipeline reads an output that is
    also in the pattern from its first measurement, as the syndromes do.
    """
    from collections import Counter

    stim_qc = _to_stim(qc, flip_probs)
    if stim_qc is None:
        return None
    circ, ideal, rec_clbits, rec_qubits = stim_qc
    ref = _reference_sample(ideal)
    seed = None if rng is None else int(rng.integers(2**63))
    flips = circ.compile_sampler(skip_reference_sample=True, seed=seed).sample(
        shots, bit_packed=False)
    recs = flips ^ ref[None, :]
    if readout_flips is not None:
        col, F = readout_flips
        for k, q in enumerate(rec_qubits):
            if q in col:
                recs[:, k] ^= F[:, col[q]]
    return Counter(_memory_strings(qc, rec_clbits, recs))


def _reference_memory(qc):
    """One noiseless shot of ``qc`` as a Qiskit memory string, or None if the
    circuit has no Stim translation."""
    stim_qc = _to_stim(qc)
    if stim_qc is None:
        return None
    _, ideal, rec_clbits, _ = stim_qc
    return _memory_strings(qc, rec_clbits, _reference_sample(ideal)[None, :])[0]


def run_error_corrected(
    s1: int, s2: int,
    N: int = 1,
    measurement_pattern=None,
    MBQC_model = None,
    noise_variance: float = 0.0,
    noise_type: str = "measurement",
    shots: int = 1,
    verbose: bool = False,
    output_logical_basis: str = "X",
    input_logical_basis: str = "X",
    noiseless_input: bool = False,
    noiseless_output: bool = False,
    noiseless_boundary_margin: float = 0.0,
    classical_flips: bool = True,
    seed=None,
):
    """
    Build and run the RHG lattice circuit with error correction by cube
    checks and MWPM decoding.

    1. Build the circuit without mid-circuit corrections (frame-tracked).
    2. Sample it, with noise as bit flips on measurement outcomes.
    3. For each shot:
       a. Evaluate every check of utils/checks.py (bulk cubes and the
          truncated cubes at the input/readout planes, side boundaries and
          defect walls) relative to its value on a noiseless shot.
       b. Decode with one PyMatching matcher; its correction flips outcomes.
       c. Read each logical qubit from the corrected outcomes on its output
          support and correlation surface.

    Parameters
    ----------
    s1, s2, s3 : int
        RHG lattice dimensions.
    N : int
        Number of encoded logical qubits (for the 2D surface code decoder).
    measurement_pattern : list of (node_id, angle) or None
        If None, all non-output qubits are measured at angle 0 (X basis).
    noise_variance : float
        Error probability (meaning depends on noise_type).
    noise_type : str
        'measurement', 'depolarizing', or 'physical'.
    shots : int
        Number of shots to simulate.
    verbose : bool
        If True, print a detailed report.
    noiseless_input : bool
        If True, the z=0 input-plane qubits are measured NOISELESSLY
        (phenomenological perfect-boundary convention — isolates the bulk
        error from the d-independent readout floor; cf. the "perfect final
        round" convention in surface-code threshold studies).
    noiseless_output : bool
        If True, the logical readout sites (``outputs``) are measured
        noiselessly. Combine both flags for a fully noiseless boundary.
    seed : int or None
        Seeds the noise sampling (Stim path), so two runs see the same shots.
    noiseless_boundary_margin : float
        Extends the noiseless region beyond the extreme planes: with
        ``noiseless_input`` every qubit at z <= margin is noiseless, with
        ``noiseless_output`` every qubit at z >= s3 - margin. Default 0.0
        = only the z=0 plane / readout sites. Use 0.5 to also silence the
        adjacent fractional planes, whose syndrome cubes are truncated at
        the boundary (part of the readout floor lives there).

    Returns
    -------
    all_shot_results : list of dict
        Per-shot results with keys:
          - ``logical_outcomes``: per qubit, dict with keys error /
            out_parity / bulk_parity / input_parity
          - ``raw_output``: dict[node_id, bit], the uncorrected readout
          - ``syndrome``: check vector (one entry per check)
          - ``correction``: decoder outcome flips, indexed by node id
    """
    if noise_type not in ("measurement", "depolarizing", "physical"):
        raise ValueError(f"unknown noise_type {noise_type!r}; a misspelt type would "
                         "otherwise run without noise")
    from .noise_model import make_noise_model
    from .MBQC_model_with_decoding import (
        build_planar_surface_code, 
        _qubit_id_to_label
    )

    # ── Build graph and circuit ──────────────────────────────────────────────
    s3 = MBQC_model.layer
    N = MBQC_model.N   # always use the model's actual qubit count

    # Per-qubit output basis: `output_logical_basis` may be a list/tuple of
    # length N (e.g. ["Z", "X"] to read qubit 0's Hadamard image while
    # qubit 1 stays in X — the Hadamard_halfcell mixed register). A plain
    # string applies one basis to every qubit.
    def _ob(i):
        if isinstance(output_logical_basis, (list, tuple)):
            return output_logical_basis[i]
        return output_logical_basis
    G = generate_RHG_graph_with_MBQC_circuit(s1, s2, N, MBQC_model)
    vertices = {n: d["pos"] for n, d in G.nodes(data=True)}
    # ``outputs`` are the top-layer qubits used as logical readout sites.
    # If a defect tube doesn't reach z=s3 (e.g. the cap closes earlier), a
    # node in the tube's (x, y) column may survive at z=s3. Such a node
    # is *not* a valid logical readout site — it sits inside the tube
    # column. Filter it out so it's measured as a bulk qubit instead of
    # being treated as an output. This is a no-op when defect tubes
    # extend all the way to z=s3 (the common case).
    from .MBQC_model_with_decoding import _MBQC_arangement_of_qubits
    _defect_xy = {
        (c[0], c[1]) for _, c in _MBQC_arangement_of_qubits(s1, s2, N)
    }
    def _on_defect_column(pos):
        x, y, _ = pos
        return (np.isclose(x % 1, 0) and np.isclose(y % 1, 0)
                and (int(round(x)), int(round(y))) in _defect_xy)
    # Gated output-plane override. A twisted V->F Hadamard moves the logical
    # readout plane up by the paper's half time-step (output_z = s3 + 0.5).
    # No-op unless the model sets `_output_z` (defaults to s3 = top layer).
    _output_z = getattr(MBQC_model, "_output_z", s3)
    # A dislocation shifts part of the top plane by +0.5 in z, so the readout
    # plane can split; accept a list/tuple of z-values as well as a scalar.
    _ozs = _output_z if isinstance(_output_z, (list, tuple)) else [_output_z]
    # Regional half-cell (Hadamard_halfcell): stepped readout surface —
    # z=s3 nodes INSIDE the mesa region are bulk, not outputs (the mesa's
    # dual plane at s3+0.5 is the readout there). Mirrors pick_basis in
    # get_measurement_pattern_from_MBQC_model; no-op when unset.
    _hc_region_out = getattr(MBQC_model, "_half_cell_region", None)

    def _is_output_node(pos):
        if not any(np.isclose(pos[2], oz) for oz in _ozs):
            return False
        if _hc_region_out is not None:
            _xlo, _xhi = _hc_region_out
            inside = _xlo <= pos[0] <= _xhi
            if np.isclose(pos[2], s3):
                return not inside
            return inside
        return True

    # Dislocation Hadamard: the readout surface is the
    # DISPLACED image of the pre-s3 plane — nodes carry their pre-image
    # position ("pre" attr, frame-integer coords); select outputs by
    # pre_z == s3 (post z = s3-1/2 over the displaced region, s3 outside a
    # slab). Mirrors pick_basis in get_measurement_pattern_from_MBQC_model.
    _dl_run = getattr(MBQC_model, "_dislocation", None)
    # Rebit phase gate S (paper §4.2.2): built on the SAME hcut dislocation
    # lattice as the H (nodes carry pre/pre2 attrs), so it reuses every
    # LATTICE-level dislocation hook — output selection by pre_z, pre-frame
    # cube enumeration, pre-coord support matching. Only the readout-support /
    # sign logic is S-specific (below). `_hcut_run` is the shared handle.
    _sr_run = getattr(MBQC_model, "_s_rebit", None)
    _hcut_run = _dl_run if _dl_run is not None else _sr_run
    if _hcut_run is not None:
        # Defect-column filter in PRE coords: both the ORIGINAL arrangement
        # columns and the current (retargeted fresh-pair) columns.
        _defect_xy_dl = set(_defect_xy) | {
            (c[0], c[1]) for _, c in MBQC_model.qubits_index_coordinates}

        def _on_defect_column_pre(pre):
            x, y, _ = pre
            return (np.isclose(x % 1, 0) and np.isclose(y % 1, 0)
                    and (int(round(x)), int(round(y))) in _defect_xy_dl)

        outputs = [
            n for n, d in G.nodes(data=True)
            if d.get("pre") is not None and np.isclose(d["pre"][2], s3)
            and not _on_defect_column_pre(d["pre"])
        ]
    else:
        outputs = [
            n for n, d in G.nodes(data=True)
            if _is_output_node(d["pos"])
            and not _on_defect_column(d["pos"])
        ]
    inputs = [n for n, d in G.nodes(data=True) if np.isclose(d["pos"][2], 0)]

    # ── State injection hooks (paper App. A.1 / Fig. 12; `inject_state`) ──
    # Map each injected qubit to its punctual-qubit node q* (the one-qubit
    # gap of the U-shaped defect). The pattern measures q* in the injection
    # basis; the correlation-surface solve below anchors the injected
    # qubit's readout AT q* — the (q*, logical) Bell pair teleports the
    # state (stim-verified, verification/magic_injection.py), so the
    # surface must transport FROM q*, not from the z=0 boundary (which is
    # vacuum for injection models). A spec with punctual=None is the
    # complete-U control (fullU): vacuum-created |0>, no anchor.
    _inj_specs = getattr(MBQC_model, "_injections", None)
    _inj_run = None
    if _inj_specs:
        _inj_run = {}
        for _qid, _spec in _inj_specs.items():
            if _spec.get("punctual") is None:
                _inj_run[_qid] = None          # fullU control: no gap
                continue
            _pq = _spec["punctual"]
            _qn = None
            for _n, _d in G.nodes(data=True):
                _pp = _d["pos"]
                if (np.isclose(_pp[0], _pq[0]) and np.isclose(_pp[1], _pq[1])
                        and np.isclose(_pp[2], _pq[2])):
                    _qn = _n
                    break
            assert _qn is not None, (
                f"inject_state: punctual qubit q* at {_pq} not in graph")
            _inj_run[_qid] = {"node": _qn, "basis": _spec["basis"]}

    if measurement_pattern is None:
        measurement_pattern = get_measurement_pattern_from_MBQC_model(s1, s2, MBQC_model, input_logical_basis=input_logical_basis, output_logical_basis=output_logical_basis)

    # Map single-qubit gates coordinates to node IDs
    single_qubit_gates = {}
    if hasattr(MBQC_model, "get_gates") and MBQC_model.get_gates():
        for gate_type, coords in MBQC_model.get_gates():
            if gate_type not in ["X", "Z"]:
                continue
            for coord in coords:
                coord_set = {tuple(np.round(coord[0], 5)), tuple(np.round(coord[1], 5))}
                for n, d in G.nodes(data=True):
                    if "link" in d:
                        l = d["link"]
                        link_set = {tuple(np.round(l[:3], 5)), tuple(np.round(l[3:], 5))}
                        #print("COORD:", coord_set, "LINK:", link_set)
                        if coord_set == link_set:
                            if n not in single_qubit_gates:
                                single_qubit_gates[n] = []
                            single_qubit_gates[n].append(gate_type)
                            break

    qc, metadata = build_circuit_3d_with_frame_tracking(
        G, vertices, outputs, measurement_pattern,
        single_qubit_gates=single_qubit_gates,
        inputs=inputs, input_logical_basis=input_logical_basis)

    node_to_mbit = metadata["node_to_mbit"]
    output_to_creg = metadata["output_to_creg"]
    # ── Syndrome checks (utils/checks.py) ───────────────────────────────────
    # Every cube parity that the cluster stabilizers fix: bulk cubes and the
    # truncated cubes at the input and readout planes, the side boundaries
    # and the defect walls.  A dislocation lattice is a standard RHG window
    # in PRE coordinates, where a node on the slit sits at two positions.
    if _hcut_run is not None:
        pos2node = {pos_key(d[a]): n for n, d in G.nodes(data=True)
                    for a in ("pre", "pre2") if d.get(a) is not None}
    else:
        pos2node = {pos_key(p): n for n, p in vertices.items()}
    checks = cube_checks(G, pos2node, {q: basis_of(l) for q, l in measurement_pattern})

    # We still need the 2D logical operators to define the topological boundaries
    _, _, logical_X, logical_Z, _, _, _ = build_planar_surface_code(s1, s2, N)

    # ``n_node_capacity`` sizes arrays indexed by raw graph-node id (e.g.
    # PyMatching decoder columns). ``n_active`` sizes arrays indexed by the
    # enumerate-order ``node_to_idx`` mapping (e.g. ``s_full``). They diverge
    # whenever any graph node has been removed (defect punching), so they
    # must be tracked separately.
    n_node_capacity = max(G.nodes()) + 1
    _rows = [r for r, sup in enumerate(checks.values()) for _ in sup]
    _cols = [v for sup in checks.values() for v in sup]
    H = csc_matrix((np.ones(len(_cols), dtype=np.uint8), (_rows, _cols)),
                   shape=(len(checks), n_node_capacity))
    
    # Decoder edge weights: log((1-p_q)/p_q). Uniform for 'measurement' /
    # 'depolarizing'; per-qubit for 'physical' (where bitflip rate depends on
    # measurement angle and mode via the GKP covariance matrix).
    # W_REF caps the maximum weight at the noiseless limit. Without it,
    # log((1-p)/p) → ∞ as p → 0 (clamped at ~13.8 by p_floor=1e-6) and the
    # decoder gets near-uniform extreme weights that can stall blossom-MWPM
    # on large lattices (d ≥ 8 CNOT_via_ancilla). 12 ≈ log((1-6.1e-6)/6.1e-6).
    W_REF = 12.0
    p_floor = 1e-6
    # Phenomenological perfect boundary: these qubits get no error channel
    # (below), so the decoder must not treat them as noisy either.
    _noiseless = set()
    if noiseless_input:
        _noiseless |= {n for n in G.nodes()
                       if vertices[n][2] <= noiseless_boundary_margin + 1e-9}
    if noiseless_output:
        _noiseless |= set(outputs)
        if noiseless_boundary_margin > 0:
            _noiseless |= {n for n in G.nodes()
                           if vertices[n][2] >= s3 - noiseless_boundary_margin - 1e-9}
    p_eff = max(noise_variance, p_floor)
    if noise_type == 'physical':
        from .noise_model import measurement_error_rates
        w_default = min(np.log((1 - p_eff) / p_eff), W_REF)
        w_vec = np.full(n_node_capacity, w_default, dtype=float)
        # Measured qubits use their pattern label; output qubits are read in
        # their plane's output basis (per-node via the pattern label, which
        # supports per-qubit output bases; unlabelled outputs read X).
        pattern_dict = dict(measurement_pattern)
        labelled = list(measurement_pattern) + [
            (q, pattern_dict.get(q, "X")) for q in outputs]
        rates = measurement_error_rates(G, noise_variance, labelled)
        for q, p_q in rates.items():
            p_q = float(np.clip(p_q, p_floor, 1 - p_floor))
            w_vec[q] = min(np.log((1 - p_q) / p_q), W_REF)
        w = w_vec
    else:
        w = min(np.log((1 - p_eff) / p_eff), W_REF)
    if _noiseless:
        w = np.broadcast_to(np.asarray(w, dtype=float), (n_node_capacity,)).copy()
        w[[q for q in _noiseless if q < n_node_capacity]] = W_REF

    # PyMatching MWPM decoder: ONE matcher for primal and dual checks (on a
    # dislocation lattice a slit node is in one check of each kind).
    # Skip decoder construction entirely at noise_variance ≈ 0: the cluster
    # stabilisers are exactly satisfied so all cube syndromes are zero and
    # the matching would return no correction anyway. This avoids the
    # documented PyMatching hang for large-graph gates (CNOT_via_ancilla)
    # when all per-qubit weights saturate at the cap and the blossom
    # solver enters a pathological branch on the noiseless input.
    NOISE_OFF_EPS = 1e-9
    matcher = (pymatching.Matching.from_check_matrix(H, weights=w)
               if noise_variance > NOISE_OFF_EPS else None)

    # ── F-defect (dual-sublattice) position shift, at outer scope so both
    # ── the correlation-surface decomposition AND the readout (out_parity)
    # ── can use it.
    defect_sublattice = getattr(MBQC_model, "defect_sublattice", "V")
    # Half-cell-extended models (paper §4.1.1 global Hadamard,
    # `Hadamard_global_halfcell`) read the dual PLANE at z=s3+0.5: the
    # logical X/Z roles swap (like "F") but at UNSHIFTED (x,y) supports
    # (the tube column itself becomes a plaquette hole of the dual-plane
    # code). Encoded as readout convention "D".
    _is_halfcell = bool(getattr(MBQC_model, "_half_cell_extension", False))
    # Per-qubit half-cell readout (Hadamard_halfcell): only the listed
    # qubits use the "D" convention; unlisted spectators keep their own
    # encoding. When unset, the global flag applies "D" to every qubit
    # (Hadamard_global_halfcell).
    _halfcell_qubits = getattr(MBQC_model, "_halfcell_qubits", None)

    def _readout_basis_for(i, own_basis):
        if _is_halfcell and (_halfcell_qubits is None or i in _halfcell_qubits):
            return "D"
        return own_basis
    def _pos_for_basis(pos_2d, basis="V"):
        # Shift to the dual sublattice when EITHER the whole model is
        # F-encoded (global `defect_sublattice`, FDefectModel) OR this
        # particular qubit/layer is F-encoded (per-qubit `basis`, e.g. a
        # V-input/F-output Hadamard qubit, whose surface target must sit at
        # the shifted positions). "D" (dual-plane readout) swaps roles
        # WITHOUT the position shift.
        if basis == "D":
            return pos_2d
        if defect_sublattice == "F" or basis == "F":
            return (pos_2d[0] - 0.5, pos_2d[1] - 0.5)
        return pos_2d

    # ── Dislocation-H readout plumbing ──────────────────────────────────────
    # The dislocation target teleports to the FRESH pair (retargeted in
    # `qubits_index_coordinates`), and the displaced-plane readout matches
    # supports in PRE (frame-integer) coordinates — the "S" convention:
    # frame-integer supports appear at post (-1/2,-1/2)-shifted positions,
    # which pre-matching realises automatically. Roles are UNSWAPPED (the
    # fresh pair is V-type in the frame); the H is absorbed as an I/O basis
    # exchange by the caller (X input -> read the target's Z̄ at the fresh
    # chain — the stim-verified weight-|Z̄| image; Z input -> read X̄_ff).
    _dl_supports = None
    # The WALK-BACK completes the braid-back, so the qubit returns to its
    # ORIGINAL columns and reads out as a STANDARD pair with clean X/Z
    # home-column images (stim-verified). The override below serves only the
    # displaced geometry without walk-back (a model that opts in via
    # `_dislocation["legacy_displaced"] = True`), which reads the fresh-pair
    # star ⊗ Z-dressing with a −1 sign. `Hadamard_dislocation` does not set
    # that flag, so its target reads via the default standard-pair path.
    if _dl_run is not None and _dl_run.get("legacy_displaced"):
        _t = _dl_run["target"]
        _tc = [c for i_, c in MBQC_model.qubits_index_coordinates if i_ == _t]
        (_fx1, _fy1), (_fx2, _fy2) = _tc
        assert _fx1 == _fx2, "dislocation fresh pair must share x"
        _ylo_f, _yhi_f = min(_fy1, _fy2), max(_fy1, _fy2)
        # X̄_ff Z-DRESSING (stim-verified): no X-pure representative of the
        # Z̄_in image exists on the readout plane — it carries one Z factor
        # on the link between the ORIGINAL partner hole (x_t, yhi) and the
        # fresh upper hole (x_t+1, yhi), i.e. pre (x_t+0.5, yhi). The
        # X-basis readout of the target is therefore MIXED: star in X ⊗
        # dressing link in Z (membership-verified: star(4,2)+Z(3.5,4) det).
        _px, _py = _dl_run["partner_full"]
        _dl_supports = {
            "target": _t,
            "X": [(_fx1 + 0.5, _ylo_f), (_fx1 - 0.5, _ylo_f),
                  (_fx1, _ylo_f + 0.5), (_fx1, _ylo_f - 0.5)],
            "Z": [(_fx1, y_ + 0.5) for y_ in range(int(_ylo_f), int(_yhi_f))],
            "X_dress": [(_px + 0.5, _py)],
            # The dressed representative's stabilizer-group element is
            # −(star ⊗ dress): the braid-back teleport imprints a fixed
            # −1 on this readout (constant across shots and
            # geometry-independent at p=0).
            # Folded here so the noiseless gate reports error == 0.
            "X_sign": 1,
        }

    # ── Mixed-braid CNOT readout override ───────────────────────────────────
    # The braid moves the F-control's lower hole by +1 in y (input
    # (cx, ylo) -> output (cx, ylo+1)); the pipeline's arrangement-based
    # support would still point at the input hole. Override the control
    # qubit's readout to the moved output pair (analogous to _dl_supports).
    _mc_run = getattr(MBQC_model, "_mixed_cnot", None)
    _mc_supports = None
    if _mc_run is not None:
        cx = _mc_run["out_x"]
        ylo_o, yhi_o = _mc_run["out_ylo"], _mc_run["out_yhi"]
        _mc_supports = {
            "control": _mc_run["control"],
            # X̄ (F effective X) = dual string between the two output holes
            "X": [(cx, ylo_o + 0.5 + k) for k in range(int(round(yhi_o - ylo_o)))],
            # Z̄ (F effective Z) = dual loop around the moved lower hole
            "Z": [(cx, ylo_o - 0.5), (cx, ylo_o + 0.5),
                  (cx - 0.5, ylo_o), (cx + 0.5, ylo_o)],
        }

    # ── Rebit phase gate S readout override ─────────────────────────────────
    # The composite reads the exact stim-verified images, with all
    # output-plane supports in PRE coords. The computational tube j
    # (F-encoded) reads as a STANDARD F-pair at (x_j+.5, ylo-.5)/(x_j+.5,
    # yhi-.5); the S coupling shows in the JOINT image X̄_a -> Z̄_j Z̄_a (the
    # entangling signature — H_a is absorbed into a's readout, so a's X input
    # is read via a Z-type operator that couples to q_j's lower F-hole loop).
    _sr_supports = None
    if _sr_run is not None and _sr_run.get("dual"):
        # DUALIZED rebit S (j primal, I/R dual). Supports are in PRE
        # coords. Both scored operators are SINGLE-Pauli-type (the F-side
        # readout is dressing-free, with no X_dress analog).
        #   run A' (in X, out ["Z","X"] for (ir=0,j=1)): q_a = Zbar_ff
        #     ring@LOWER fresh hole (det {XX}); q_j = Xbar ring@B
        #     (det {XX,ZX}).
        #   run B' (in Z, out ["X","X"]): q_a = the all-X joint image
        #     img(Za) = Xbar_j(ring@A) (x) Xbar_ff(chain), det {ZX,ZZ}
        #     — score q_a ONLY: Zbar_j is in the YY-class (non-product),
        #     so q_j's Z readout is an honest coin in run B'.
        xa, xj = _sr_run["x_a"], _sr_run["x_j"]
        ylo, yhi = _sr_run["ylo"], _sr_run["yhi"]
        j_id, a_id = _sr_run["j"], _sr_run["ir"]
        # closure="arch" (rebit_s_dual_arch_composite.py): the I/R rebit
        # walks back HOME — a-side supports on the home posts (column
        # x_a-1/2) instead of the displaced fresh column.
        if _sr_run.get("closure") == "arch":
            fa1 = xa - 0.5                     # HOME F column (pre)
            srd_chain = [(fa1, ylo + 0.5 * k)
                         for k in range(int(2 * (yhi - ylo)) - 1)]
        else:
            fa1 = xa + 0.5                     # fresh F column (pre)
            srd_chain = [(fa1, ylo)]
        fylo = ylo - 0.5
        srd_ring_lo = [(fa1, ylo - 1), (fa1, ylo),
                       (fa1 - 0.5, fylo), (fa1 + 0.5, fylo)]
        srd_ringB = [(xj, yhi - 0.5), (xj, yhi + 0.5),
                     (xj - 0.5, yhi), (xj + 0.5, yhi)]
        srd_ringA = [(xj, ylo - 0.5), (xj, ylo + 0.5),
                     (xj - 0.5, ylo), (xj + 0.5, ylo)]
        _sr_supports = {
            j_id: {"X": srd_ringB,
                   "Z": [(xj, y + 0.5) for y in range(int(ylo), int(yhi))]},
            a_id: {"Z": srd_ring_lo, "X": srd_ringA + srd_chain},
        }
    elif _sr_run is not None:
        xa = _sr_run["x_a"]
        xh = _sr_run["x_j"] - 0.5              # F-hole column (west shift)
        ylo, yhi = _sr_run["ylo"], _sr_run["yhi"]
        s1_sr = _sr_run["s1"]
        j_id, a_id = _sr_run["j"], _sr_run["ir"]
        # dual Z-loops around q_j's two F-holes (pipeline-standard F Z̄ reps)
        zj_loop_up = [(xh, yhi - 1), (xh, yhi),
                      (xh - 0.5, yhi - 0.5), (xh + 0.5, yhi - 0.5)]
        zj_loop_lo = [(xh, ylo - 1), (xh, ylo),
                      (xh - 0.5, ylo - 0.5), (xh + 0.5, ylo - 0.5)]
        # X̄_j = dual X-string from the upper hole east to the x=s1 boundary
        xj_string = [(x, yhi - 0.5)
                     for x in range(int(xh + 0.5), int(s1_sr) + 1)]
        # a-side of the joint X̄_a image: the fresh-pair chain link (x_a+1,
        # ylo+.5); the j-side is the lower-hole loop.
        xa_aside = [(xa + 1, ylo + 0.5)]
        # run-B mixed Z̄_a image (membership-verified min-weight rep,
        # deterministic iff b_a=Z, independent of b_j):
        #   X-part = q_j's LOWER-hole east string,
        #   Z-part = south-boundary chain up the x_a column + fresh link.
        za_xpart = [(x, ylo - 0.5)
                    for x in range(int(xh + 0.5), int(s1_sr) + 1)]
        za_zpart = ([(x + 0.5, 0) for x in range(1, int(xa))]
                    + [(xa, y + 0.5) for y in range(0, int(yhi))]
                    + [(xa + 1, ylo + 0.5)])
        _sr_supports = {
            j_id: {"X": xj_string, "Z": zj_loop_up},
            # q_a, run A (in X): image = joint Z operator, Z-measured.
            # q_a, run B (in Z): image = mixed X-string ⊗ Z-chain — X-kind
            # readout with Z-dressing (same convention as the displaced
            # dislocation readout's X_dress).
            a_id: {"Z": xa_aside + zj_loop_lo,
                   "X": za_xpart, "X_dress": za_zpart},
        }

    def _out_xy(qidx):
        """(x, y) used to match an output node against 2D support positions:
        pre coords for dislocation lattices, post (=pos) otherwise."""
        if _hcut_run is not None:
            p = G.nodes[qidx].get("pre")
            if p is not None:
                return (p[0], p[1])
        v = vertices[qidx]
        return (v[0], v[1])

    def _readout_support_xy(i, kind):
        """2D positions of qubit i's effective readout operator.
        kind = "X" (X-type: star/loop) or "Z" (Z-type: chain). Encoding
        shifts (V/F/D) applied as before; the dislocation target overrides
        to the fresh-pair supports in pre coordinates."""
        if _dl_supports is not None and i == _dl_supports["target"]:
            return [tuple(p) for p in _dl_supports[kind]]
        if _mc_supports is not None and i == _mc_supports["control"]:
            return [tuple(p) for p in _mc_supports[kind]]
        if _sr_supports is not None and i in _sr_supports \
                and kind in _sr_supports[i]:
            return [tuple(p) for p in _sr_supports[i][kind]]
        qb = MBQC_model.qubit_basis[i] if hasattr(MBQC_model, "qubit_basis") else "V"
        qb = _readout_basis_for(i, qb)
        op = (logical_X if qb == "V" else logical_Z) if kind == "X" else \
             (logical_Z if qb == "V" else logical_X)
        sup = []
        for q in np.nonzero(op[i])[0]:
            p2 = _qubit_id_to_label(q, s1, s2, return_type="p")
            sup.append(tuple(_pos_for_basis(p2, qb)))
        return sup

    # ── Correlation Surface Extraction ───────────────────────────────────────
    n_active = G.number_of_nodes()
    # cast while sparse: the dense int64 intermediate was the 19 GB peak at d = 12
    A = nx.adjacency_matrix(G).astype(np.uint8).toarray() % 2
    _outputs_set = set(outputs)
    non_outputs = [n for n in G.nodes() if n not in _outputs_set]
    node_to_idx = {n: i for i, n in enumerate(G.nodes())}
    non_output_indices = [node_to_idx[v] for v in non_outputs]
    output_indices = [node_to_idx[v] for v in outputs]
    A_non_out = A[:, non_output_indices]

    # Identify which variables are measured in the Z basis
    measurement_dict = dict(measurement_pattern)
    z_measured_nodes = [n for n in non_outputs if measurement_dict.get(n) == "Z"]
    z_measured_indices = [node_to_idx[n] for n in z_measured_nodes]
    _z_set = set(z_measured_nodes)
    keep_cols = [k for k, v in enumerate(non_outputs) if v not in _z_set]

    # Rows we should keep for the primary parity equations
    _zi_set = set(z_measured_indices)
    keep_rows = [i for i in range(n_active) if i not in _zi_set]

    # Injection: a Y-measured q* needs the correlation operator to act as
    # Y = X·Z there (the surface both CONTAINS q* and TERMINATES on it).
    # Its closedness row would force (A·s)[q*] = target[q*] (surface
    # closed at q*), which forbids the Z-leg — drop it; the per-solve
    # anchor rows below re-pin (A·s)[q*] to the wanted value (1 for the
    # injected qubit's own solve, 0 for spectators). X- and Z-injected q*
    # keep the standard row handling (X: closed at q*; Z: row already
    # dropped via z_measured_indices).
    if _inj_run is not None:
        _y_qstar_rows = {node_to_idx[s_["node"]] for s_ in _inj_run.values()
                         if s_ is not None and s_["basis"] == "Y"}
        if _y_qstar_rows:
            keep_rows = [i for i in keep_rows if i not in _y_qstar_rows]

    # Slit-W fusion (physical V->F Hadamard, arXiv:2412.09781v3 §4.1.2): drop
    # the closedness-constraint rows for nodes lying on the dislocation slit W.
    # Each row i enforces that the surface "closes" at node i (even overlap
    # with its neighbours) — which forces the surface to continue on its own
    # sublattice. Removing W from the cell complex ("W is an internal slit that
    # must be removed from the cell complex ... the slit lifts any discrepancy")
    # lets an incoming primal surface terminate on W and fuse to an outgoing
    # dual surface. Used together with the z-link cut applied by `_twist_fn`
    # (the cut forces the primal surface to stop at W; this provides the dual
    # continuation). No-op unless the model sets `_slit_W`, a predicate
    # pos=(x,y,z) -> bool. Every validated gate leaves it unset.
    _slit_W = getattr(MBQC_model, "_slit_W", None)
    if _slit_W is not None:
        idx_to_node = {idx: n for n, idx in node_to_idx.items()}
        w_rows = {i for i in keep_rows
                  if _slit_W(tuple(float(c) for c in vertices[idx_to_node[i]]))}
        keep_rows = [i for i in keep_rows if i not in w_rows]
        if getattr(MBQC_model, "_slit_W_report", False):
            print(f"[slit_W] dropped {len(w_rows)} closedness rows from {n_active} nodes")

    # Slit-W fusion matching rows — the actual fusion operator (+)_W. For each
    # (primal_cell, dual_cell) pair on the slit, drop both individual closedness
    # rows and replace them with ONE matching row (A[v_p] + A[v_d]) . s = 0,
    # i.e. "primal-surface boundary here == dual-surface boundary here"
    # (the discrete dc cap W = dcbar cap W). This FORCES the incoming primal
    # surface to hand off to an outgoing dual surface: a lazy primal-only
    # ("identity") membrane has a primal boundary with no matching dual boundary
    # and is therefore excluded. No-op unless the model sets `_fusion_pairs`
    # (a list of (pos_primal, pos_dual) 3-tuples). Every validated gate leaves
    # it unset.
    fusion_rows = []
    _fusion_pairs = getattr(MBQC_model, "_fusion_pairs", None)
    if _fusion_pairs:
        pos_to_idx = {tuple(round(float(c), 3) for c in vertices[n]): node_to_idx[n]
                      for n in G.nodes()}
        drop = set()
        for (pp, pd) in _fusion_pairs:
            ip = pos_to_idx.get(tuple(round(float(c), 3) for c in pp))
            idd = pos_to_idx.get(tuple(round(float(c), 3) for c in pd))
            if ip is None or idd is None:
                continue
            fusion_rows.append(A_non_out[ip] ^ A_non_out[idd])  # GF(2) matching row
            drop.add(ip); drop.add(idd)
        keep_rows = [i for i in keep_rows if i not in drop]
        if getattr(MBQC_model, "_slit_W_report", False):
            print(f"[fusion] {len(fusion_rows)} matching rows; dropped {len(drop)} paired closedness rows")

    correlation_surfaces = []
    # Per-qubit Z-basis readout representative. None -> default readout
    # (XOR raw bits over the effective operator's own 2D support). The
    # representative-coset retry below may replace it with an equivalent
    # representative Z̄·(output-plane code stabilizers) when the canonical
    # one admits no correlation surface (e.g. the braided CNOT, where a
    # close/reopen wall makes the canonical chain's surface non-closable
    # but a star-deformed representative routes around the reopened hole).
    rep_out_supports = [None] * N
    # Logical-Ȳ readout builds BOTH an X̄ and a Z̄ correlation surface for the
    # qubit and combines them (Ȳ = i·X̄·Z̄); these parallel arrays hold the Z̄
    # piece (None for non-Y qubits). ``_solve_surface(i, ob_i)`` is called
    # once for X/Z readouts and twice for Y.
    correlation_surfaces_Z = [None] * N
    rep_out_supports_Z = [None] * N

    def _solve_surface(i, ob_i):
        # Determine effective logical operators based on final qubit basis
        # ("D" for half-cell-extended models: swap roles, no shift).
        qubit_basis = MBQC_model.qubit_basis[i] if hasattr(MBQC_model, "qubit_basis") else "V"
        qubit_basis = _readout_basis_for(i, qubit_basis)
        effective_Z = logical_Z if qubit_basis == "V" else logical_X
        effective_X = logical_X if qubit_basis == "V" else logical_Z
        rep_support = None

        # Determine which logical operator to use for the constraint
        # (per-qubit output basis, _ob(i); a plain string is global).
        constraint_operator = effective_Z if ob_i == "Z" else effective_X

        if ob_i == "Z":
            target = np.zeros(n_active, dtype=np.uint8)
            for pos_2d in _readout_support_xy(i, "Z"):
                for out in outputs:
                    oxy = _out_xy(out)
                    if np.isclose(oxy[0], pos_2d[0]) and np.isclose(oxy[1], pos_2d[1]):
                        target[node_to_idx[out]] = 1
        else:
            # X basis
            target_out = np.zeros(n_active, dtype=np.uint8)
            for pos_2d in _readout_support_xy(i, "X"):
                for out in outputs:
                    oxy = _out_xy(out)
                    if np.isclose(oxy[0], pos_2d[0]) and np.isclose(oxy[1], pos_2d[1]):
                        target_out[node_to_idx[out]] = 1
            A_out = A[:, output_indices]
            s_out_vec = target_out[output_indices]
            target = (A_out @ s_out_vec) % 2
            # Dislocation target's mixed X-readout: the Z-dressing factor is
            # a surface Z-LEG onto its (Z-measured) output node — same
            # convention as the ob="Z" branch, for that one node.
            if _dl_supports is not None and i == _dl_supports["target"]:
                for pos_2d in _dl_supports["X_dress"]:
                    for out in outputs:
                        oxy = _out_xy(out)
                        if np.isclose(oxy[0], pos_2d[0]) and np.isclose(oxy[1], pos_2d[1]):
                            target[node_to_idx[out]] ^= 1
            # Rebit-S mixed image (run B): the I/R qubit's Z̄_a image is the
            # X-star at the fresh pair DRESSED by a Z-loop on q_j — same
            # surface Z-leg convention as the dislocation X_dress above.
            if (_sr_supports is not None and i in _sr_supports
                    and "X_dress" in _sr_supports[i]):
                for pos_2d in _sr_supports[i]["X_dress"]:
                    for out in outputs:
                        oxy = _out_xy(out)
                        if np.isclose(oxy[0], pos_2d[0]) and np.isclose(oxy[1], pos_2d[1]):
                            target[node_to_idx[out]] ^= 1

        # Anticommutation and Decoupling:
        # 1. Surface must intersect its own logical operator an odd number of
        #    times at EACH integer z-layer (ensures single-qubit gate detection).
        # 2. Surface must intersect ALL OTHER logical operators an even number 
        #    of times at EACH layer (ensures multi-qubit decoupling).
        constraint_rows = []
        constraint_targets = []
        constraint_is_z0 = []

        if ob_i == "X" or ob_i == "Z":
            all_z_layers = sorted(set(int(round(vertices[v][2])) for v in non_outputs
                                      if np.isclose(vertices[v][2] % 1, 0)))

            '''if all_z_layers:
                all_z_layers = [max(all_z_layers)]
            '''
            for z_layer in all_z_layers:
                for j in range(N):
                    # Injection: at z=0 the injected qubit has NO boundary
                    # logical (the plane is vacuum; the state is teleported
                    # from q*). Its z=0 membership row is replaced by the
                    # q* anchor rows below (skipping also covers the
                    # complete-U fullU control, which anchors nowhere).
                    if (_inj_run is not None and j in _inj_run
                            and z_layer == 0):
                        continue
                    # Use the encoding AT THIS z-layer, not the single
                    # final encoding. A Hadamard flips V<->F partway
                    # through, so the per-layer logical operator differs
                    # before vs after the transition. For non-Hadamard gates
                    # _encoding_at_z returns the constant basis (no-op).
                    qb_j = _encoding_at_z(MBQC_model, j, z_layer)
                    c_op_j = logical_X if qb_j == "V" else logical_Z

                    row = np.zeros(len(non_outputs), dtype=np.uint8)
                    for q in np.nonzero(c_op_j[j])[0]:
                        pos_2d = _qubit_id_to_label(q, s1, s2, return_type="p")
                        pos_2d = _pos_for_basis(pos_2d, qb_j)
                        for k, v in enumerate(non_outputs):
                            if (np.isclose(vertices[v][0], pos_2d[0]) and
                                np.isclose(vertices[v][1], pos_2d[1]) and
                                np.isclose(vertices[v][2], z_layer)):
                                row[k] = 1

                    if np.any(row[keep_cols]):
                        constraint_rows.append(row)
                        # Target is 1 for own qubit (odd), 0 for other qubits (even)
                        constraint_targets.append(1 if j == i else 0)
                        constraint_is_z0.append(z_layer == 0)

        # ── Injection anchor rows (q* teleport; see the _inj_run hook) ──
        # The correlation operator must act at q* exactly as its measured
        # basis: X-injection -> the surface CONTAINS q* (s[q*] = 1, read
        # via inclusion); Z-injection -> the surface TERMINATES on q*
        # ((A·s)[q*] = 1, read via the Z-measured boundary accounting);
        # Y-injection -> BOTH (X·Z = -iY, read once via inclusion). For a
        # logical-Ȳ readout (_ob(i)=="Y", two solves) the Y anchor splits:
        # the X̄ piece contains q*, the Z̄ piece terminates on it. Spectator
        # solves anchor 0 at every q* (decoupling). A solve whose anchors
        # are unsatisfiable fails HONESTLY (no surface -> coin flip): e.g.
        # injX read Z̄ needs an X̄->Z̄ transporter, which the plain lattice
        # does not have — this is what makes the conjugate-axis controls
        # sound.
        inj_rows, inj_rhs = [], []
        if _inj_run is not None:
            for j_inj, spec_inj in _inj_run.items():
                if spec_inj is None:
                    continue         # fullU control: no gap, no anchor
                qn_inj = spec_inj["node"]
                B_inj = spec_inj["basis"]
                if j_inj == i:
                    if B_inj == "X":
                        want_x, want_z = 1, 0
                    elif B_inj == "Z":
                        want_x, want_z = 0, 1
                    else:            # "Y"
                        if _ob(i) == "Y":
                            want_x, want_z = (1, 0) if ob_i == "X" else (0, 1)
                        else:
                            want_x, want_z = 1, 1
                else:
                    want_x, want_z = 0, 0
                # X-anchor: s[q*] = want_x (q* is a keep_col for X/Y
                # injections; for a Z-injected q* the column is excluded
                # and the row is all-zero — consistent, since want_x = 0).
                row_x = np.zeros(len(non_outputs), dtype=np.uint8)
                row_x[non_outputs.index(qn_inj)] = 1
                inj_rows.append(row_x)
                inj_rhs.append(want_x)
                # Z-anchor: (A·s)[q*] = want_z. For an X-injected q* the
                # standard closedness row already enforces (A·s)[q*] =
                # target[q*] (= 0 = want_z), so no extra row; for Z (row
                # dropped via z-measurement) and Y (row dropped above)
                # the anchor re-pins it.
                if B_inj != "X":
                    inj_rows.append(A_non_out[node_to_idx[qn_inj]])
                    inj_rhs.append(want_z)

        # Create constrained A and target arrays using ONLY the 'keep_rows' and 'keep_cols'.
        # This structurally excludes Z-measured variables without injecting overconstrained s_v=0 equations.
        extra = ([r[keep_cols].reshape(1, -1) for r in constraint_rows] +
                 [fr[keep_cols].reshape(1, -1) for fr in fusion_rows] +
                 [ir[keep_cols].reshape(1, -1) for ir in inj_rows])
        if extra:
            A_constrained = np.vstack([A_non_out[keep_rows][:, keep_cols]] + extra)
        else:
            A_constrained = A_non_out[keep_rows][:, keep_cols]

        target_constrained = np.append(
            target[keep_rows],
            np.array(constraint_targets + [0] * len(fusion_rows) + inj_rhs,
                     dtype=np.uint8))
        
        s_sub = solve_gf2(A_constrained, target_constrained)

        if s_sub is None:
            # If the extra decoupling/parity constraints conflict (e.g. basis changes or boundary mismatch),
            # fall back to the unconstrained homology class if it exists.
            A_base = A_non_out[keep_rows][:, keep_cols]
            target_base = target[keep_rows]
            if _hcut_run is not None:
                # HONESTY GUARD (dislocation models): the unconstrained
                # fallback can close an input-DECOUPLED surface. Without
                # this guard the capped-arc control, which stim shows to be
                # decohered, would read out deterministically. Keep the z=0
                # INPUT ANCHORS in the fallback:
                #   (a) X-measured input plane: the z_layer==0 membership
                #       rows (odd intersection with the own logical, even
                #       with others);
                #   (b) Z-measured input plane: boundary rows pinning the
                #       surface's z=0 Z-legs to the qubit's own input
                #       chain (the same anchors as the coset retry below).
                # No unconstrained tier: if the anchored system has no
                # solution, fail loudly (empty surface -> coin flip).
                anchor_rows, anchor_rhs = [], []
                for r_, t_, is0 in zip(constraint_rows, constraint_targets,
                                       constraint_is_z0):
                    if is0:
                        anchor_rows.append(r_[keep_cols].reshape(1, -1))
                        anchor_rhs.append(t_)
                own_in = set()
                # F-dualization: an F-encoded qubit's input support lives on
                # the dual sublattice — apply the encoding shift that holds
                # at z=0 (V: none; F: (-0.5,-0.5) via _pos_for_basis).
                _qb0 = _encoding_at_z(MBQC_model, i, 0)
                for q in np.nonzero(effective_Z[i])[0]:
                    p2 = _qubit_id_to_label(q, s1, s2, return_type="p")
                    p2 = _pos_for_basis(p2, _qb0)
                    own_in.add((round(float(p2[0]), 3),
                                round(float(p2[1]), 3)))
                for w_node in z_measured_nodes:
                    if not np.isclose(vertices[w_node][2], 0):
                        continue
                    anchor_rows.append(
                        A_non_out[node_to_idx[w_node]][keep_cols].reshape(1, -1))
                    pw = (round(float(vertices[w_node][0]), 3),
                          round(float(vertices[w_node][1]), 3))
                    anchor_rhs.append(1 if pw in own_in else 0)
                if anchor_rows:
                    A_fb = np.vstack([A_base] + anchor_rows)
                    t_fb = np.append(target_base,
                                     np.array(anchor_rhs, dtype=np.uint8))
                else:
                    A_fb, t_fb = A_base, target_base
                s_sub = solve_gf2(A_fb, t_fb)
            elif inj_rows:
                # HONESTY GUARD (injection models): the unconstrained
                # fallback could close a q*-decoupled bulk surface — a
                # tautological readout that never transports the injected
                # state. Keep the q* anchor rows; if the anchored system
                # has no solution, fail loudly (empty surface -> coin).
                A_fb = np.vstack(
                    [A_base] + [ir[keep_cols].reshape(1, -1)
                                for ir in inj_rows])
                t_fb = np.append(target_base,
                                 np.array(inj_rhs, dtype=np.uint8))
                s_sub = solve_gf2(A_fb, t_fb)
            else:
                # No honesty guard on plain lattices: this solve drops every
                # input-anchoring row, so a surface it finds may be decoupled
                # from the input (how CNOT_compact read as identity). Record it,
                # so a caller can refuse such a readout.
                s_sub = solve_gf2(A_base, target_base)
                if s_sub is not None:
                    import warnings
                    warnings.warn(f"surface {ob_i}_{i}: constrained solve failed, using the "
                                  "unconstrained fallback (may not be tied to the input)",
                                  RuntimeWarning)
                    if MBQC_model is not None:
                        MBQC_model._surface_flags = getattr(MBQC_model, "_surface_flags", [])
                        MBQC_model._surface_flags.append(("fallback", ob_i, i))

        # Representative-coset retry (Z-basis output, V encoding).
        #
        # The canonical Z̄ readout chain is only ONE representative of the
        # logical class: multiplying by output-plane 2D-code Z-stabilizers
        # (vertex stars at non-defect vertices) gives an equally valid
        # readout support whose parity carries the same logical value —
        # the GF(2) system below enforces that the total operator remains
        # an exact product of cluster stabilizers, so its p=0 parity is
        # still deterministic. Needed for gates whose defect surgery
        # (close/reopen walls in the braided CNOTs) makes the canonical
        # chain non-closable while a star-deformed representative closes.
        # Solve [A | U][x; c] = t where U's columns flip the target at
        # each star's output cells; XOR the chosen representative at
        # readout (rep_out_supports). No-op for every case where the
        # canonical solve succeeds.
        #
        # Two honesty guards (a bulk-only closed surface would pass the
        # p=0 parity check tautologically, the failure mode in which
        # CNOT_compact reads as identity):
        #   1. Z-basis INPUT only — with an X-measured input plane no
        #      Z-correlation can reach the input, so a "closing" retry
        #      surface would necessarily be input-decoupled.
        #   2. INPUT-ANCHOR rows — the surface's boundary on the z=0
        #      plane is pinned to the qubit's own input Z̄ chain (1 on
        #      its own support, 0 on every other z=0 input node), so the
        #      readout provably propagates the input logical, not a
        #      freshly-prepared bulk value.
        if (s_sub is None and ob_i == "Z"
                and input_logical_basis == "Z" and qubit_basis == "V"):
            from .MBQC_model_with_decoding import _MBQC_arangement_of_qubits
            _def_vs = {(c[0], c[1])
                       for _, c in _MBQC_arangement_of_qubits(s1, s2, N)}
            _out_by_pos = {
                (round(float(vertices[o][0]), 3),
                 round(float(vertices[o][1]), 3)): o for o in outputs}
            star_cols = []
            for vx in range(0, s1 + 1):
                for vy in range(0, s2 + 1):
                    if (vx, vy) in _def_vs:
                        continue
                    col = np.zeros(n_active, dtype=np.uint8)
                    w = 0
                    for (ex, ey) in ((vx + 0.5, vy), (vx - 0.5, vy),
                                     (vx, vy + 0.5), (vx, vy - 0.5)):
                        o = _out_by_pos.get((round(ex, 3), round(ey, 3)))
                        if o is not None:
                            col[node_to_idx[o]] = 1
                            w += 1
                    if w >= 2:
                        star_cols.append(col)
            if star_cols:
                U_full = np.stack(star_cols, axis=1)  # n_active x n_star
                n_star = U_full.shape[1]
                # Input-anchor rows (guard 2): boundary at every z=0
                # Z-measured input node == own input Z̄ support indicator.
                own_in_support = set()
                _qb0 = _encoding_at_z(MBQC_model, i, 0)
                for q in np.nonzero(effective_Z[i])[0]:
                    pos_2d = _qubit_id_to_label(q, s1, s2, return_type="p")
                    pos_2d = _pos_for_basis(pos_2d, _qb0)
                    own_in_support.add((round(float(pos_2d[0]), 3),
                                        round(float(pos_2d[1]), 3)))
                anchor_rows = []
                anchor_rhs = []
                for w_node in z_measured_nodes:
                    if not np.isclose(vertices[w_node][2], 0):
                        continue
                    row = A_non_out[node_to_idx[w_node]][keep_cols]
                    anchor_rows.append(row.reshape(1, -1))
                    pw = (round(float(vertices[w_node][0]), 3),
                          round(float(vertices[w_node][1]), 3))
                    anchor_rhs.append(1 if pw in own_in_support else 0)
                n_extra = len(constraint_rows) + len(fusion_rows)
                if anchor_rows:
                    A_anch = np.vstack([A_constrained] + anchor_rows)
                    t_anch = np.append(
                        target_constrained,
                        np.array(anchor_rhs, dtype=np.uint8))
                    n_extra_anch = n_extra + len(anchor_rows)
                else:
                    A_anch = A_constrained
                    t_anch = target_constrained
                    n_extra_anch = n_extra
                U_constrained = np.vstack(
                    [U_full[keep_rows],
                     np.zeros((n_extra_anch, n_star), dtype=np.uint8)])
                x_aug, rep = solve_gf2_coset_min_weight(
                    A_anch, U_constrained, t_anch, U_full, target)
                if x_aug is None and anchor_rows:
                    # decoupling-constraint-free variant (keeps anchors)
                    A_base_anch = np.vstack(
                        [A_non_out[keep_rows][:, keep_cols]] + anchor_rows)
                    t_base_anch = np.append(
                        target[keep_rows],
                        np.array(anchor_rhs, dtype=np.uint8))
                    U_base = np.vstack(
                        [U_full[keep_rows],
                         np.zeros((len(anchor_rows), n_star),
                                  dtype=np.uint8)])
                    x_aug, rep = solve_gf2_coset_min_weight(
                        A_base_anch, U_base, t_base_anch, U_full, target)
                if x_aug is not None:
                    s_sub = x_aug
                    rep_support = [
                        o for o in outputs if rep[node_to_idx[o]] == 1]
            
        if getattr(MBQC_model, "_debug_surface", False):
            dbg = getattr(MBQC_model, "_surface_debug", None)
            if dbg is None:
                dbg = []; MBQC_model._surface_debug = dbg
            tk = target[keep_rows]
            # Hypothesis test: does the F-output surface need the EXCLUDED
            # (Z-measured) dual columns? Try solving with ALL non_output
            # columns (no Z-exclusion).
            s_allcol = solve_gf2(A_non_out[keep_rows], target[keep_rows])
            dbg.append({
                "qubit": i,
                "final_basis": (MBQC_model.qubit_basis[i]
                                if hasattr(MBQC_model, "qubit_basis") else "V"),
                "target_nonzero_full": int(np.count_nonzero(target)),
                "target_nonzero_keep": int(np.count_nonzero(tk)),
                "n_keep_cols": int(len(keep_cols)),
                "n_all_cols": int(A_non_out.shape[1]),
                "n_constraints": len(constraint_rows),
                "solved_keepcols": s_sub is not None,
                "solved_allcols": s_allcol is not None,
            })

        if s_sub is None:
            print(f"Warning: Topological correlation surface for logical {ob_i}_{i} could not be closed. Returning empty surface.")
            # The readout is then a coin flip. Record it, so sweep workers
            # can tell a coin from data (honesty regressions expect the coin).
            if MBQC_model is not None:
                MBQC_model._surface_flags = getattr(MBQC_model, "_surface_flags", [])
                MBQC_model._surface_flags.append(("unclosed", ob_i, i))
            return [], rep_support

        # Map the restricted solution back to the full non_outputs list (Z-measured = 0)
        s_full = np.zeros(len(non_outputs), dtype=np.uint8)
        for idx, k in enumerate(keep_cols):
            s_full[k] = s_sub[idx]

        return ([non_outputs[j] for j in range(len(non_outputs)) if s_full[j] == 1],
                rep_support)

    for i in range(N):
        ob_i = _ob(i)
        if ob_i == "Y":
            # Ȳ = i·X̄·Z̄: solve both surfaces; the per-shot readout combines
            # them with the crossing-qubit fix (see the Y branch below).
            sx, repx = _solve_surface(i, "X")
            sz, repz = _solve_surface(i, "Z")
            correlation_surfaces.append(sx)
            rep_out_supports[i] = repx
            correlation_surfaces_Z[i] = sz
            rep_out_supports_Z[i] = repz
        else:
            s, rep = _solve_surface(i, ob_i)
            correlation_surfaces.append(s)
            rep_out_supports[i] = rep

    if getattr(MBQC_model, "_capture_surfaces", False):
        cap = {"surfaces": [], "outX": []}
        for surf in correlation_surfaces:
            cap["surfaces"].append([tuple(float(c) for c in vertices[v]) for v in surf])
        for k in range(N):
            pts = []
            for q in np.nonzero(logical_X[k])[0]:
                p2 = _qubit_id_to_label(q, s1, s2, return_type="p")
                pts.append(tuple(float(c) for c in p2))
            cap["outX"].append(pts)
        # Richer capture for offline constraint audit:
        # all integer z-layers used in the constraint loop, plus the
        # set of non-Z-measured non_output (x,y,z) coordinates at each
        # z-layer (the universe over which constraint rows are built),
        # plus per-qubit logical_X 2D shifted-position sets.
        all_z_layers = sorted(set(int(round(vertices[v][2])) for v in non_outputs
                                  if np.isclose(vertices[v][2] % 1, 0)))
        keep_set = set(non_outputs[k] for k in keep_cols)
        layer_keep_xyz = {}
        for z_layer in all_z_layers:
            pts = set()
            for v in non_outputs:
                if v not in keep_set:
                    continue
                if not np.isclose(vertices[v][2], z_layer):
                    continue
                pts.add((float(vertices[v][0]), float(vertices[v][1]), float(vertices[v][2])))
            layer_keep_xyz[z_layer] = pts
        # per-qubit logical_X 2D positions, basis-shifted (same logic as
        # the constraint construction in _solve_surface)
        per_qubit_xl_xy = []
        per_qubit_basis = []
        for j in range(N):
            qb_j = MBQC_model.qubit_basis[j] if hasattr(MBQC_model, "qubit_basis") else "V"
            c_op_j = logical_X if qb_j == "V" else logical_Z
            xy_set = set()
            for q in np.nonzero(c_op_j[j])[0]:
                p2 = _qubit_id_to_label(q, s1, s2, return_type="p")
                p2 = _pos_for_basis(p2, qb_j)
                xy_set.add((float(p2[0]), float(p2[1])))
            per_qubit_xl_xy.append(xy_set)
            per_qubit_basis.append(qb_j)
        cap["audit"] = {
            "all_z_layers": all_z_layers,
            "layer_keep_xyz": layer_keep_xyz,   # {z: set of (x,y,z) tuples}
            "per_qubit_xl_xy": per_qubit_xl_xy, # list[set of (x,y)] basis-shifted
            "per_qubit_basis": per_qubit_basis,
        }
        # Input-side logical operator supports (z=0, unshifted V positions),
        # used to tell whether the output-X surface anchors to input-X
        # (identity) or input-Z (Hadamard).
        cap["inX"] = []
        cap["inZ"] = []
        for k in range(N):
            xpos = set()
            for q in np.nonzero(logical_X[k])[0]:
                p2 = _qubit_id_to_label(q, s1, s2, return_type="p")
                xpos.add((round(float(p2[0]), 3), round(float(p2[1]), 3)))
            cap["inX"].append(xpos)
            zpos = set()
            for q in np.nonzero(logical_Z[k])[0]:
                p2 = _qubit_id_to_label(q, s1, s2, return_type="p")
                zpos.add((round(float(p2[0]), 3), round(float(p2[1]), 3)))
            cap["inZ"].append(zpos)
        MBQC_model._captured = cap

    # ── Noise model ──────────────────────────────────────────────────────────
    # 'measurement' and 'physical' noise are bit flips on measurement
    # outcomes.  With ``classical_flips`` (default) the circuit is sampled by
    # Stim and the flips are applied to its records; Aer's noisy stabilizer
    # simulation re-runs the circuit for every shot and is orders of
    # magnitude slower.  Physical (v2) noise is sampled exactly: the
    # Gaussian displacement of every read quadrature, correlations between
    # modes included, then GKP binning.  The decoder weights use the
    # marginal flip rates.
    nm = None
    flip_probs = None
    readout_flips = None
    rng = np.random.default_rng(seed)
    if noise_variance > 0:
        if classical_flips and noise_type in ("physical", "measurement"):
            _noisy = [(q, th) for q, th in measurement_pattern
                      if q not in _noiseless and q in G]
            if noise_type == "physical":
                from .noise_model import (NOISE_MODEL_VERSION, measurement_error_rates,
                                          readout_map, sample_readout_flips)
                flip_probs = measurement_error_rates(G, noise_variance, _noisy)
                if NOISE_MODEL_VERSION == "v2":
                    read_map, read_ells = readout_map(G, _noisy)
                    readout_flips = ({q: k for k, (q, _) in enumerate(_noisy)},
                                     sample_readout_flips(read_map, read_ells,
                                                          noise_variance, shots, rng=rng))
            else:
                flip_probs = {q: noise_variance for q, _ in _noisy}
        else:
            nm = make_noise_model(
                measurement_pattern, Graph=G,
                variance=noise_variance, noise_type=noise_type,
                noiseless_nodes=_noiseless or None)

    # ── Simulate ─────────────────────────────────────────────────────────────
    counts = None
    if flip_probs is not None:
        counts = _sample_with_classical_flips(
            qc, shots, None if readout_flips else flip_probs, rng=rng,
            readout_flips=readout_flips)
        if counts is None:
            import warnings
            warnings.warn("circuit has a gate Stim cannot express; sampling with "
                          "Aer instead (slow, independent flips)", RuntimeWarning)
            # noise_model.SAMPLING still says "correlated" for v2; record the
            # path actually taken so a worker can store the right provenance.
            if MBQC_model is not None:
                MBQC_model._sampling_used = "independent (Aer fallback)"
    if counts is None:
        # Aer with the stabilizer method: every gate is Clifford and the
        # noise is Pauli.  Without it Aer's automatic dispatch can fall back
        # to a dense simulator and silently OOM at d >= 10.
        from qiskit_aer import AerSimulator
        simulator = AerSimulator(method='stabilizer')
        run_kwargs = {"shots": shots}
        if seed is not None:
            run_kwargs["seed_simulator"] = int(seed)
        if nm is not None:
            run_kwargs["noise_model"] = nm
        elif flip_probs is not None:
            nm = make_noise_model(
                measurement_pattern, Graph=G,
                variance=noise_variance, noise_type=noise_type,
                noiseless_nodes=_noiseless or None)
            run_kwargs["noise_model"] = nm
        result = simulator.run(qc, **run_kwargs).result()
        counts = result.get_counts(qc)

    # ── Outcome vector of one shot ───────────────────────────────────────────
    # Every node's outcome indexed by node id.  An output that is also in
    # the pattern is read from its first (m_reg) measurement, the one the
    # syndromes use: physically the mode is read by ONE homodyne, and the
    # c_reg copy carries a second, independent error that no check sees.
    _m_nodes = np.fromiter(node_to_mbit, dtype=np.int64)
    _m_bits = np.fromiter(node_to_mbit.values(), dtype=np.int64)
    _c_only = [(q, c) for q, c in output_to_creg.items() if q not in node_to_mbit]

    def _outcomes(bitstring):
        parts = bitstring.split(" ")
        c_bits, m_bits = (parts if len(parts) == 2
                          else (parts[0][:len(outputs)], parts[0][len(outputs):]))
        b = np.zeros(n_node_capacity, dtype=np.uint8)
        b[_m_nodes] = np.frombuffer(m_bits.encode(), dtype=np.uint8)[len(m_bits) - 1 - _m_bits] - 48
        for q, c in _c_only:
            b[q] = int(c_bits[len(c_bits) - 1 - c])
        return b

    # Check values on a noiseless shot (a teleportation sign or an
    # intentional Pauli gate can fix a check to 1); syndromes are changes.
    check_sign = np.zeros(len(checks), dtype=np.uint8)
    ref_outcomes = None
    if matcher is not None:
        ref = _reference_memory(qc)
        if ref is None:
            # A check fixed to 1 (teleport sign, physical Pauli) would then be a
            # permanent syndrome and the decoder would miscorrect every shot.
            raise RuntimeError("no Stim reference shot, so the check signs are "
                               "unknown; refusing to decode with all signs 0")
        else:
            ref_outcomes = _outcomes(ref)
            check_sign = (H @ ref_outcomes) % 2

    # ── Readout terms (shot-independent) ─────────────────────────────────────
    # The logical outcome of qubit i is the XOR of the outcomes on its output
    # support ("out") and on its correlation surface plus the Z-measured
    # nodes where the surface ends ("bulk"), times a fixed sign.  At p=0 it
    # equals the input value, because the outcomes are raw and the
    # correlation operator is a product of cluster stabilizers.  The
    # decoder's correction flips
    # outcomes, so the error bit reads the corrected outcomes of exactly
    # these nodes.
    def _nodes_at(xys):
        out = []
        for pos_2d in xys:
            for qidx in outputs:
                oxy = _out_xy(qidx)
                if np.isclose(oxy[0], pos_2d[0]) and np.isclose(oxy[1], pos_2d[1]):
                    out.append(qidx)
                    break
        return out

    def _readout_terms(i, ob_i, surf, rep):
        """(out nodes, sign, bulk nodes, input-plane bulk nodes) of qubit i's
        X- or Z-type readout."""
        sign = 0
        if rep is not None:
            # Star-deformed Z̄ representative chosen by the coset retry (same
            # logical value; support differs by output-plane stabilizers).
            out = list(rep)
        else:
            out = _nodes_at(_readout_support_xy(i, "X" if ob_i == "X" else "Z"))
            # Dislocation target's X-basis readout: the braid-back teleport
            # imprints a FIXED −1 on X̄. The displaced geometry without
            # walk-back also carries a Z-dressing link. In the BOTH-STRANDS
            # variant the second teleport cancels the sign, so no fold.
            if (ob_i == "X" and _dl_run is not None
                    and i == _dl_run["target"]
                    and _dl_run.get("n_gates", 1) % 2 == 1
                    and _dl_run.get("variant") != "bothstrands"):
                sign ^= 1
                if _dl_supports is not None:
                    out += _nodes_at(_dl_supports["X_dress"])
            # Rebit-S run B: q_a's X̄-string readout carries a Z-measured
            # dressing chain and a FIXED −1 (template-verified).
            if (ob_i == "X" and _sr_supports is not None
                    and i in _sr_supports and "X_dress" in _sr_supports[i]):
                sign ^= 1
                out += _nodes_at(_sr_supports[i]["X_dress"])
        # Stacked midline H·H: the net braid-back byproduct is Ȳ-class and
        # flips BOTH readouts (without the fold the p=0 error is
        # deterministically 1). Each both-strands gate is +1, so no fold
        # there.
        if (_dl_run is not None and i == _dl_run["target"]
                and _dl_run.get("n_gates", 1) == 2
                and _dl_run.get("variant") != "bothstrands"
                and ob_i in ("X", "Z")):
            sign ^= 1
        s_full = np.zeros(n_active, dtype=np.uint8)
        s_full[[node_to_idx[v] for v in surf]] = 1
        As = (A @ s_full) % 2
        ends = [z for z in z_measured_nodes if As[node_to_idx[z]]]
        bulk = list(surf) + ends
        inp = [v for v in bulk if np.isclose(vertices[v][2], 0)]
        as_arr = lambda xs: np.asarray(xs, dtype=np.int64)
        return as_arr(out), sign, as_arr(bulk), as_arr(inp)

    readouts = []
    for i in range(N):
        if _ob(i) == "Y":
            readouts.append([
                _readout_terms(i, "X", correlation_surfaces[i], rep_out_supports[i]),
                _readout_terms(i, "Z", correlation_surfaces_Z[i], rep_out_supports_Z[i])])
        else:
            readouts.append([_readout_terms(i, _ob(i), correlation_surfaces[i],
                                            rep_out_supports[i])])

    def _evaluate(terms, b, bc):
        """(error, out parity, bulk parity, input parity) of one readout:
        raw outcomes ``b`` for the reported parities, corrected outcomes
        ``bc`` for the error bit."""
        out, sign, bulk, inp = terms
        par = lambda x, nodes: int(x[nodes].sum() & 1)
        return (sign ^ par(bc, out) ^ par(bc, bulk),
                sign ^ par(b, out), par(b, bulk), par(b, inp))

    # Logical-Ȳ crossing qubits q* (X̄ and Z̄ cross there; measured in Y).
    # q* is double-counted when the X̄ and Z̄ readouts are XOR-ed, so its
    # outcome is added back once per terminated plane (output z=s3, and
    # input z=0 when the input is Ȳ).
    y_cross_out = [None] * N
    y_cross_in = [None] * N
    if any(_ob(i) == "Y" for i in range(N)):
        _pos_index = {pos_key(vertices[v]): v for v in G.nodes()}
        for i in range(N):
            if _ob(i) != "Y":
                continue
            _qb = (MBQC_model.qubit_basis[i]
                   if hasattr(MBQC_model, "qubit_basis") else "V")
            _b, _cross = ybar_support_bases(s1, s2, N, i, _qb)
            for (_cx, _cy) in _cross:
                _px, _py = ((_cx, _cy) if _qb != "F" else (_cx - 0.5, _cy - 0.5))
                y_cross_out[i] = _pos_index.get(pos_key((_px, _py, s3)))
                y_cross_in[i] = _pos_index.get(pos_key((_px, _py, 0.0)))

    if getattr(MBQC_model, "_capture_decoder", False):
        # Test hook (verification/test_cube_checks.py): the decoding problem
        # at matrix level.
        MBQC_model._decoder = dict(
            qc=qc, G=G, pattern=measurement_pattern, noiseless=_noiseless,
            H=H, checks=checks, check_sign=check_sign, weights=w,
            readouts=readouts, evaluate=_evaluate, ref_outcomes=ref_outcomes,
            node_to_mbit=node_to_mbit)

    # Marker fold (gated by physical_pauli_chain): physical-support
    # compilation (a chain of physical Paulis on cluster qubits) flips the
    # output eigenvalue without the readout formula knowing; the
    # X_logical / Z_logical markers fold that expected flip back in.
    # Frame-tracked compilation (the default) needs no fold.
    #   gate     out_basis="X"     out_basis="Z"
    #   X̄          0 (no flip)       1 (flips Z-eigenvalue)
    #   Z̄          1 (flips X)       0
    chain_emitted = bool(getattr(MBQC_model, 'physical_pauli_chain', True))
    gates_hist = MBQC_model.get_gates() if hasattr(MBQC_model, "get_gates") else []
    marker_flip = np.zeros(N, dtype=np.uint8)
    if chain_emitted:
        for gname, gdata in gates_hist:
            qid = gdata[0] if gname in ("Z_logical", "X_logical") else None
            if qid is not None and 0 <= qid < N:
                if (gname, _ob(qid)) in (("Z_logical", "X"), ("X_logical", "Z")):
                    marker_flip[qid] ^= 1

    # ── Process each shot ────────────────────────────────────────────────────
    all_shot_results = []
    no_correction = np.zeros(n_node_capacity, dtype=np.uint8)
    for bitstring, count in counts.items():
        b = _outcomes(bitstring)
        syndrome = (H @ b + check_sign) % 2
        correction = (matcher.decode(syndrome) if matcher is not None
                      else no_correction)
        bc = b ^ correction

        logical_outcomes = []
        for i in range(N):
            if _ob(i) == "Y":
                # Ȳ = i·X̄·Z̄ read off ONE mixed-basis shot record: XOR the X̄
                # and Z̄ readouts, then add q* back once per terminated plane.
                ex, ox, spx, ipx = _evaluate(readouts[i][0], b, bc)
                ez, oz, spz, ipz = _evaluate(readouts[i][1], b, bc)
                err, out_p, in_p = ex ^ ez, ox ^ oz, ipx ^ ipz
                bulk = (spx ^ ipx) ^ (spz ^ ipz)
                qo, qi = y_cross_out[i], y_cross_in[i]
                if qo is not None and qo in output_to_creg:
                    err ^= int(bc[qo])
                    out_p ^= int(b[qo])
                if qi is not None and qi in node_to_mbit:
                    err ^= int(bc[qi])
                    in_p ^= int(b[qi])
                    bulk ^= int(b[qi])
                # Injection: (X_q* X̄)(Z_q* Z̄) = −Y_q* Ȳ, a FIXED −1 on the Ȳ
                # readout of a Y-injected qubit (validated det at L∈{3,5}).
                if (_inj_run is not None and _inj_run.get(i) is not None
                        and _inj_run[i]["basis"] == "Y"):
                    err ^= 1
                    out_p ^= 1
                outcome = {"error": err, "out_parity": out_p,
                           "bulk_parity": bulk, "input_parity": in_p}
            else:
                e, o, sp, ip = _evaluate(readouts[i][0], b, bc)
                outcome = {"error": e, "out_parity": o,
                           "bulk_parity": sp ^ ip, "input_parity": ip}
            outcome["error"] ^= int(marker_flip[i])
            logical_outcomes.append(outcome)

        # CNOT Heisenberg propagation on the classical readout parities.
        # Correlation surfaces are built per-logical-qubit with decoupling that
        # forbids cross-qubit intersection, so inter-qubit gate action must be
        # reintroduced here. Applied in gate order; XOR is linear so each
        # stored parity (out/bulk/input) and the error bit propagate together.
        for gname, gdata in gates_hist:
            if gname != "CNOT":
                continue
            c_id, t_id = gdata[0], gdata[1]
            if _ob(t_id) == "Z":
                src, dst = c_id, t_id   # Z_t -> Z_c Z_t
            else:
                src, dst = t_id, c_id   # X_c -> X_c X_t
            for key in ("out_parity", "bulk_parity", "input_parity", "error"):
                logical_outcomes[dst][key] ^= logical_outcomes[src][key]

        shot_result = {
            "logical_outcomes": logical_outcomes,
            "raw_output": {q: int(b[q]) for q in outputs},
            "syndrome": syndrome,
            "correction": correction,
        }
        all_shot_results.extend([shot_result] * count)

    if verbose:
        print(f"  {len(checks)} checks; one MWPM matcher over {n_node_capacity} nodes")
        for k, r in enumerate(all_shot_results[:5]):
            print(f"  shot {k}: syndrome weight {int(r['syndrome'].sum())}, "
                  f"{int(r['correction'].sum())} corrections, "
                  f"logical outcomes {r['logical_outcomes']}")

    return all_shot_results


if __name__ == "__main__":
    # Smoke-test entry point. ``run_error_corrected`` reads ``.layer`` and
    # ``.N`` from ``MBQC_model``, so the example builds a real model.
    from .MBQC_model_with_decoding import MBQC_3D_cluster_state

    print("=" * 60)
    print("Example 1: No-noise error correction (Logical X Basis)")
    print("=" * 60)
    s1, s2 = 4, 4
    model = MBQC_3D_cluster_state(s1, s2, N=1)
    model.Id(0)
    model.Id(0)
    results_x = run_error_corrected(
        s1=s1, s2=s2, N=model.N, MBQC_model=model,
        noise_variance=0.0, shots=2,
        input_logical_basis="X", output_logical_basis="X",
    )
    print(f"\nLogical X Outcomes (Zero Noise):")
    for shot, r in enumerate(results_x):
        print(f"  Shot {shot}: {r['logical_outcomes']}")

    print("\n\n" + "=" * 60)
    print("Example 2: Error correction with measurement noise (p=0.05)")
    print("=" * 60)
    model_n = MBQC_3D_cluster_state(s1, s2, N=1)
    model_n.Id(0)
    model_n.Id(0)
    results_noisy = run_error_corrected(
        s1=s1, s2=s2, N=model_n.N, MBQC_model=model_n,
        noise_variance=0.05, noise_type='measurement', shots=2,
        input_logical_basis="X", output_logical_basis="X",
    )
    print(f"\nLogical X Outcomes (With Noise):")
    for i, r in enumerate(results_noisy):
        print(f"  Shot {i}: {r['logical_outcomes']}")

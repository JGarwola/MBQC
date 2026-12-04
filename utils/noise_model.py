"""GKP/CV measurement-noise model for the RHG cluster state.

Two versions of the physical (GKP) noise model live here:

* ``"v2"`` (default) -- the corrected model of the paper's Appendix A
  ("Noisy photonic circuit error model"):
    - every mode is prepared as GKP |0> with isotropic displacement noise
      sigma_0^2 and rotated to |+> by a noisy phase shift R(pi/2)
      (isotropic noise sigma_0^2);
    - every edge (i, j) is ONE noisy controlled-phase gate
      CZ = exp(i x_i x_j) (p_i += x_j, p_j += x_i).  Trotterizing photon
      loss/gain over the gate gives the error covariance
      sigma_0^2 [[1, 1/2], [1/2, 4/3]] on each of the pairs
      (xi_x^i, xi_p^j) and (xi_x^j, xi_p^i);
    - every gate's error is propagated through all LATER gates, in the
      order of a CZ schedule (a proper edge colouring = parallel rounds;
      four rounds for the RHG lattice);
    - homodyne detection adds isotropic noise sigma_0^2;
    - a Pauli measurement reads the GKP quadrature of Eq. (pauli_errors):
      X -> p (theta = pi/2), Z -> x (theta = 0), Y -> u_{pi/4}, with
      opposite-value peak spacing ell = sqrt(pi) (X, Z) or sqrt(pi/2) (Y).
  The per-mode 2x2 covariance has a closed form (Appendix A,
  Eq. mode_variances), so the per-qubit error rates cost O(E) instead of
  a dense 2N x 2N covariance.  ``total_Sigma(..., version="v2")`` builds
  the full matrix by explicit propagation and is kept for verification.

* ``"v1"`` -- the model used for the results published before the
  2026-10 correction (beam-splitter T_B' per edge, no gate-noise
  propagation, no homodyne noise, X measured on x).  Kept so that the old
  data stay reproducible.

The default version is taken from the environment variable
``MBQC_NOISE_MODEL`` (``v1`` or ``v2``) and falls back to ``v2``.
"""
import os

import networkx as nx
import numpy as np
from scipy.stats import norm

try:  # only make_noise_model needs Aer; the covariance code does not
    from qiskit_aer.noise import NoiseModel, errors, pauli_error
except ImportError:  # pragma: no cover - analysis-only environments
    NoiseModel = errors = pauli_error = None

NOISE_MODEL_VERSION = os.environ.get("MBQC_NOISE_MODEL", "v2")
# how run_error_corrected samples physical noise (recorded in every chunk):
# v2 draws the correlated Gaussian displacements exactly (readout_map)
SAMPLING = "correlated" if NOISE_MODEL_VERSION == "v2" else "independent"

SQRT_PI = np.sqrt(np.pi)

# Pauli measurement -> (homodyne angle theta, opposite-value peak spacing)
GKP_QUADRATURE = {
    "X": (np.pi / 2, SQRT_PI),
    "Y": (np.pi / 4, np.sqrt(np.pi / 2)),
    "Z": (0.0, SQRT_PI),
}

# swapped-out mode: squeezed vacuum |0>_p, Sigma_p = diag(1/epsilon, delta)
FAILED_SITE_EPSILON = 1e-6
FAILED_SITE_DELTA = 0.0

# Trotter limit of a noisy CZ = exp(i x1 x2), order (x1, x2, p1, p2), units
# of sigma_CZ^2 (Appendix A, "Controlled-phase gate error")
CZ_NOISE = np.array([[1.0, 0.0, 0.0, 0.5],
                     [0.0, 1.0, 0.5, 0.0],
                     [0.0, 0.5, 4 / 3, 0.0],
                     [0.5, 0.0, 0.0, 4 / 3]])


def _version(version):
    v = version or NOISE_MODEL_VERSION
    if v not in ("v1", "v2"):
        raise ValueError(f"unknown noise model version {v!r} (use 'v1' or 'v2')")
    return v


def gkp_quadrature(label, version=None):
    """Homodyne angle and bin spacing ``(theta, ell)`` for a measurement label.

    ``label`` is a Pauli label ("X", "Y", "Z") or a qubit-MBQC XY-plane angle
    (0 and pi measure X, pi/2 and 3pi/2 measure Y), as found in the
    measurement patterns.  Other angles are not GKP-Pauli measurements and
    raise ``ValueError``.
    """
    if _version(version) == "v1":
        return ((np.pi / 2) if (isinstance(label, str) and label == "Z") else 0.0,
                SQRT_PI)
    if isinstance(label, str):
        key = label.upper()
        if key not in GKP_QUADRATURE:
            raise ValueError(f"no GKP homodyne quadrature for label {label!r}")
        return GKP_QUADRATURE[key]
    phi = float(label) % (2 * np.pi)
    for target, key in ((0.0, "X"), (np.pi / 2, "Y"), (np.pi, "X"),
                        (3 * np.pi / 2, "Y"), (2 * np.pi, "X")):
        if np.isclose(phi, target):
            return GKP_QUADRATURE[key]
    raise ValueError(f"angle {label!r} is not a Pauli measurement")


def cz_schedule(Graph):
    """Parallel CZ schedule: ``{frozenset(edge): round}``.

    A proper edge colouring, so no mode takes part in two gates of one
    round.  Edges are coloured one by one with max-degree colours, freeing
    a colour by Kempe-chain recolouring when needed.  On bipartite graphs
    (the RHG lattice and its defect-punctured versions) this always
    succeeds and gives the optimal max-degree schedule (Koenig's theorem),
    i.e. four rounds.  Lattices with odd cycles (dislocations) get an
    extra colour only for the few edges whose chain closes an odd cycle,
    so their bulk keeps the four-round schedule.  The result is
    deterministic for a given graph.
    """
    edges = list(Graph.edges())
    at = {v: {} for v in Graph.nodes()}          # node -> {colour: neighbour}
    colour = {}
    n_col = max((d for _, d in Graph.degree()), default=0)

    def put(u, v, c):
        colour[frozenset((u, v))] = c
        at[u][c] = v
        at[v][c] = u

    def free(x):
        return next(c for c in range(n_col + len(at[x]) + 1) if c not in at[x])

    for u, v in edges:
        a, b = free(u), free(v)
        if a in at[v]:
            # flip the a/b chain starting at v, unless it ends on u
            path, x, c = [], v, a
            while c in at[x]:
                y = at[x][c]
                path.append((x, y, c))
                x, c = y, (b if c == a else a)
            if any(y == u for _, y, _ in path):
                a = next(c for c in range(n_col + len(at[u]) + len(at[v]) + 1)
                         if c not in at[u] and c not in at[v])
            else:
                for x, y, c in path:
                    del at[x][c], at[y][c]
                for x, y, c in path:
                    put(x, y, b if c == a else a)
        put(u, v, a)
    return colour


def _prep_variances(nodes_list, sig_prep, failed_sites):
    """Per-mode (x, p) variances of the prepared states.

    A GKP site is |0> with isotropic noise; the ideal R(pi/2) that turns it
    into |+> leaves isotropic noise unchanged.  A failed site is the
    p-squeezed vacuum |0_p> of the paper, Sigma_p = diag(1/epsilon, delta),
    which is already the CV analogue of |+>.  Both pass through the noisy
    phase shifter, whose noise s_R^2 is added separately."""
    failed = set(failed_sites or ())
    a = np.full(len(nodes_list), sig_prep ** 2)
    b = np.full(len(nodes_list), sig_prep ** 2)
    for i, n in enumerate(nodes_list):
        if n in failed:
            a[i] = 1.0 / FAILED_SITE_EPSILON
            b[i] = FAILED_SITE_DELTA
    return a, b


def mode_covariances(Graph, sig_0, failed_sites=(), schedule=None,
                     sig_prep=None, sig_R=None, sig_CZ=None, sig_m=None):
    """Closed-form per-mode 2x2 covariance blocks of the v2 model.

    Returns ``(covs, node_to_idx)`` with ``covs[i]`` the (x, p) covariance of
    mode ``i`` seen by its homodyne detector.  Each elementary variance
    defaults to ``sig_0``.  With diagonal per-mode preparation covariances
    (a_v, b_v) (Appendix A, Eq. mode_variances):

        Var x_v = a_v + s_R^2 + deg(v) s_CZ^2 + s_m^2
        Var p_v = b_v + s_R^2 + sum_{w ~ v} (a_w + s_R^2)
                  + (4/3 deg(v) + n_v) s_CZ^2 + s_m^2
        Cov(x_v, p_v) = 0

    where n_v counts the gates on each neighbour w that act before the gate
    joining w to v.  The result is exact for any schedule.
    """
    sig_prep = sig_0 if sig_prep is None else sig_prep
    sig_R = sig_0 if sig_R is None else sig_R
    sig_CZ = sig_0 if sig_CZ is None else sig_CZ
    sig_m = sig_0 if sig_m is None else sig_m
    nodes_list = list(Graph.nodes)
    node_to_idx = {n: i for i, n in enumerate(nodes_list)}
    if schedule is None:
        schedule = cz_schedule(Graph)

    a, b = _prep_variances(nodes_list, sig_prep, failed_sites)
    a += sig_R ** 2
    b += sig_R ** 2

    rounds_at = {v: sorted(schedule[frozenset((v, w))] for w in Graph[v])
                 for v in nodes_list}
    deg = np.zeros(len(nodes_list))
    nbr_x = np.zeros(len(nodes_list))
    n_v = np.zeros(len(nodes_list))
    for v in nodes_list:
        i = node_to_idx[v]
        deg[i] = Graph.degree(v)
        for w in Graph[v]:
            nbr_x[i] += a[node_to_idx[w]]
            n_v[i] += np.searchsorted(rounds_at[w], schedule[frozenset((v, w))])

    covs = np.zeros((len(nodes_list), 2, 2))
    covs[:, 0, 0] = a + deg * sig_CZ ** 2 + sig_m ** 2
    covs[:, 1, 1] = b + nbr_x + (4.0 / 3.0 * deg + n_v) * sig_CZ ** 2 + sig_m ** 2
    return covs, node_to_idx


def _total_Sigma_v2(Graph, sig_0, failed_sites=(), schedule=None):
    """Full 2N x 2N covariance of the v2 model by explicit propagation.

    Dense, O(N^2) memory: meant for verification on small graphs.  The
    per-mode blocks agree with ``mode_covariances``.
    """
    nodes_list = list(Graph.nodes)
    n = len(nodes_list)
    node_to_idx = {v: i for i, v in enumerate(nodes_list)}
    if schedule is None:
        schedule = cz_schedule(Graph)
    a, b = _prep_variances(nodes_list, sig_0, failed_sites)
    S = np.diag(np.concatenate([a, b])) + sig_0 ** 2 * np.eye(2 * n)   # + R(pi/2)
    order = sorted(Graph.edges(), key=lambda e: schedule[frozenset(e)])
    for u_raw, v_raw in order:
        i, j = node_to_idx[u_raw], node_to_idx[v_raw]
        # ideal CZ: p_i += x_j, p_j += x_i (x rows are unchanged)
        S[n + i] += S[j]
        S[n + j] += S[i]
        S[:, n + i] += S[:, j]
        S[:, n + j] += S[:, i]
        idx = [i, j, n + i, n + j]
        S[np.ix_(idx, idx)] += sig_0 ** 2 * CZ_NOISE
    return S + sig_0 ** 2 * np.eye(2 * n), node_to_idx


def total_Sigma(Graph, sig_0, macronodes=None, failed_sites=[], version=None,
                schedule=None):
    """Total quadrature covariance ``(Sigma, node_to_idx)``.

    Ordering ``[x_0..x_{N-1}, p_0..p_{N-1}]`` with mode ``i`` the i-th node of
    ``Graph.nodes``.  ``version="v1"`` reproduces the pre-correction model
    (and is the only one supporting ``macronodes``).
    """
    if _version(version) == "v1":
        return _total_Sigma_v1(Graph, sig_0, macronodes, failed_sites)
    if macronodes is not None:
        raise NotImplementedError("the v2 model has no macronode architecture")
    return _total_Sigma_v2(Graph, sig_0, failed_sites, schedule)


def same_macronode(u, v, macronodes):
    """
    Checks if vertices u and v are in the same macronode
    """
    if not macronodes == None:
        mapping = {
            vertex: macro_id
            for macro_id, nodes in enumerate(macronodes)
            for vertex in nodes
        }
        return mapping.get(u) == mapping.get(v)

    else:
        return False

def _total_Sigma_v1(Graph, sig_0, macronodes, failed_sites=[]):
    """
    LEGACY (v1) covariance, kept to reproduce the pre-correction results.

    num_sites: number of modes
    failed_sites: list of indices where GKB generation failed
    sig_0: gkp preparation variance
    macronodes: dict of indices for macronodes e.g. [ {0,1}, {2,3} ]

    Note: in Xanadu they sample sig_0 from a normal dist. for each mode

    Characteristic matrices for reference:

    T_B = np.array([[np.sqrt(2), 0.0, 0.0, 2*np.sqrt(2)],
                    [0.0, 1.0/np.sqrt(2), 1.0/np.sqrt(2), 0.0],
                    [0.0, 0.0, np.sqrt(2), 0.0],
                    [0.0, 0.0, 0.0, 1.0/np.sqrt(2)]])

    T_Bp = np.array([[1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 1.0, 1.0, 0.0],
                    [1.0, 0.0, 1.0, 0.0]])/ np.sqrt(2)
    """

    s = 1
    sig_S = sig_0
    sig_CX = sig_0

    epsilon = 1e6
    delta = 0.0

    # Bug fix: previously this function used raw networkx node IDs as
    # matrix indices (e.g. ``temp[u, u]``). When ``Graph`` is the RHG
    # cluster after defect punching, node IDs have gaps from
    # ``G.remove_nodes_from(...)`` and the assumption that node IDs run
    # 0..Ns-1 fails, raising ``IndexError`` at any node ID >= Ns.
    # Fix: build a node→index map at the start, use indices internally,
    # and return the mapping so callers can translate their qubit IDs.
    nodes_list = list(Graph.nodes)
    Ns = len(nodes_list)
    node_to_idx = {n: i for i, n in enumerate(nodes_list)}
    edges = Graph.edges()

    # ─── Optimization vs the original implementation ─────────────────
    # The original code allocated full (2Ns x 2Ns) dense matrices
    # ``temp`` and ``temp2`` per edge and performed dense matrix
    # multiplications ``T_CS = temp @ T_CS``. That cost O(E * N^3)
    # operations (and O(E * N^2) memory traffic), making total_Sigma
    # take ~10 minutes for d=6 N=1 and effectively unrunnable for d=10
    # CNOT-via-ancilla.
    #
    # Sparsity observation:
    #   - ``temp`` is the identity plus a handful of overrides on rows
    #     {u, v, Ns+u, Ns+v}, so ``temp @ T_CS`` only modifies those
    #     four rows of T_CS. The per-edge update is O(N) row arithmetic.
    #   - ``temp2`` has at most 12 non-zero entries (also on the same
    #     four index pairs), so the per-edge ``Sigma_CS += temp2`` is
    #     O(1) once we update entries in place.
    # Total cost drops from O(E * N^3) to O(E * N) plus a single
    # O(N^3) matmul at the end (``T_CS @ result @ T_CS.T``).

    # ``result`` is block-diagonal with sig_0^2 * I per 2x2 block →
    # it is just (sig_0^2) * I_{2Ns}, so the final matmul reduces to
    # sig_0^2 * T_CS @ T_CS.T. We still keep the explicit form below
    # so that ``failed_sites`` semantics are preserved (those rows
    # have different diagonal blocks).
    has_failed_sites = bool(failed_sites)
    if has_failed_sites:
        blocks = []
        for i in range(Ns):
            node_i = nodes_list[i]
            if node_i in failed_sites:
                Sigma_i = np.diag([1/epsilon, delta])
            else:
                Sigma_i = np.eye(2) * sig_0**2
            blocks.append(Sigma_i)
        result = np.block([
            [blocks[i] if i == j else np.zeros((2, 2)) for j in range(Ns)]
            for i in range(Ns)
        ])

    sqrt2 = np.sqrt(2.0)
    inv_sqrt2 = 1.0 / sqrt2

    T_CS = np.eye(2 * Ns)
    Sigma_CS = np.zeros((2 * Ns, 2 * Ns))

    cx2 = sig_CX ** 2
    s2 = sig_S ** 2

    for u_raw, v_raw in edges:
        u = node_to_idx[u_raw]
        v = node_to_idx[v_raw]
        Nu = Ns + u
        Nv = Ns + v

        # ── T_CS update (sparse, in-place on 4 rows) ────────────────
        # Snapshot the affected rows since the new values depend on
        # the OLD values of multiple rows.
        old_u = T_CS[u].copy()
        old_v = T_CS[v].copy()
        old_Nu = T_CS[Nu].copy()
        old_Nv = T_CS[Nv].copy()

        if same_macronode(u_raw, v_raw, macronodes):
            # T_B macronode (matches the dense original):
            #   row u   →  sqrt(2) * old u  +  2*sqrt(2) * old Ns+v
            #   row v   →  1/sqrt(2) * old v + sqrt(2) * old Ns+u
            #   row Nu  →  sqrt(2) * old Ns+u
            #   row Nv  →  1/sqrt(2) * old Ns+v
            T_CS[u]  = sqrt2 * old_u + 2.0 * sqrt2 * old_Nv
            T_CS[v]  = inv_sqrt2 * old_v + sqrt2 * old_Nu
            T_CS[Nu] = sqrt2 * old_Nu
            T_CS[Nv] = inv_sqrt2 * old_Nv
        else:
            # T_B' inter-macronode:
            #   row u   →  1/sqrt(2) * old u
            #   row v   →  1/sqrt(2) * old v
            #   row Nu  →  1/sqrt(2) * old Ns+u + 1/sqrt(2) * old v
            #   row Nv  →  1/sqrt(2) * old Ns+v + 1/sqrt(2) * old u
            T_CS[u]  = inv_sqrt2 * old_u
            T_CS[v]  = inv_sqrt2 * old_v
            T_CS[Nu] = inv_sqrt2 * old_Nu + inv_sqrt2 * old_v
            T_CS[Nv] = inv_sqrt2 * old_Nv + inv_sqrt2 * old_u

        # ── Sigma_CS update (sparse, in-place at 12 entries) ────────
        # 2 CX (per edge), absorbed factor of 2.
        Sigma_CS[u, u]  += 2.0 * cx2
        Sigma_CS[v, v]  += 2.0 * cx2
        Sigma_CS[Nv, Nv] += 2.0 * cx2 * 4.0 / 3.0
        Sigma_CS[Nu, Nu] += 2.0 * cx2 * 4.0 / 3.0
        half_cx2 = cx2  # 2 * cx2 / 2  =>  the factor of 2 cancels the /2
        Sigma_CS[u, Nv]  += half_cx2
        Sigma_CS[Nv, u]  += half_cx2
        Sigma_CS[v, Nu]  += half_cx2
        Sigma_CS[Nu, v]  += half_cx2

        # S contribution (per edge), with s=1 in the original.
        Sigma_CS[u, u]   += s2 / s
        Sigma_CS[v, v]   += s2 / s
        Sigma_CS[Nv, Nv] += s2 * s
        Sigma_CS[Nu, Nu] += s2 * s

    # R, they cancell to zero in our example

    # Final assembly. If there are no failed sites, ``result`` is just
    # sig_0^2 * I, so we skip building the dense block-diagonal matrix.
    if has_failed_sites:
        total_Sigma_matrix = T_CS @ result @ T_CS.T + Sigma_CS
    else:
        # T_CS @ (sig_0^2 * I) @ T_CS.T  =  sig_0^2 * T_CS @ T_CS.T
        total_Sigma_matrix = (sig_0 ** 2) * (T_CS @ T_CS.T) + Sigma_CS

    # Return both the covariance matrix and the node→index map so
    # callers can translate their raw qubit IDs into matrix indices
    # for ``bitflip_error``. Keeping the function name's old
    # one-return signature would silently break the new ``node_to_idx``
    # path; explicit tuple-unpacking forces callers to update.
    return total_Sigma_matrix, node_to_idx


def gkp_flip_probability(cov2, theta, ell=SQRT_PI, N=200, eps=1e-12):
    """Probability that a GKP readout along ``u_theta`` lands in a wrong bin.

    ``cov2`` is the (x, p) covariance of the measured mode.  Wrong bins run
    from (2n + 1/2) ell to (2n + 3/2) ell (Eq. p_theta of the paper).
    """
    v = np.array([np.cos(theta), np.sin(theta)])
    var_theta = float(v @ np.asarray(cov2) @ v)
    if var_theta < -1e-12:
        raise ValueError("Computed variance is negative (covariance matrix may be invalid).")
    sig_theta = np.sqrt(max(var_theta, eps))
    # the bin sum must cover several standard deviations (failed sites carry
    # variance 1/epsilon = 1e6, far beyond the default +-2N ell)
    N = max(N, int(np.ceil(6 * sig_theta / (2 * ell))) + 2)
    n_vals = np.arange(-N, N)
    a = (2 * n_vals + 1/2.0) * ell
    b = (2 * n_vals + 3/2.0) * ell
    return float(np.sum(norm.cdf(b / sig_theta) - norm.cdf(a / sig_theta)))


def bitflip_error(theta, Sigma_total, mode_id, N=200, eps=1e-12, ell=SQRT_PI):
    """
    Bit-flip error probability for a GKP qubit measurement at angle `theta`,
    due to quadrature displacement noise described by Sigma_total.

    Parameters
    ----------
    theta : float
        Homodyne angle (radians): 0 reads x, pi/2 reads p.
    Sigma_total : 2M x 2M ndarray
        Total covariance matrix. Assumed ordering: [q0, q1, ..., q_{M-1}, p0, p1, ..., p_{M-1}].
    mode_id : int
        Index of the mode (0..M-1).
    N : int
        Number of odd-cell intervals to sum on each side (sum from -N..N-1).
    eps : float
        Small floor for sigma to avoid division by zero.
    ell : float
        Spacing of opposite-value GKP peaks along the measured quadrature
        (sqrt(pi) for X and Z, sqrt(pi/2) for Y; see ``gkp_quadrature``).

    Returns
    -------
    p : float
        Probability of landing in the odd GKP bins (bit-flip probability).
    """
    Sigma_total = np.asarray(Sigma_total)
    if Sigma_total.ndim != 2 or Sigma_total.shape[0] != Sigma_total.shape[1]:
        raise ValueError("Sigma_total must be a square matrix.")
    dim = Sigma_total.shape[0]
    if dim % 2 != 0:
        raise ValueError("Sigma_total dimension must be even (2*M).")
    M = dim // 2

    if not (0 <= mode_id < M):
        raise IndexError(f"mode_id must be in [0, {M-1}]")

    q_idx = mode_id
    p_idx = mode_id + M
    Sigma = np.array([
        [Sigma_total[q_idx, q_idx], Sigma_total[q_idx, p_idx]],
        [Sigma_total[p_idx, q_idx], Sigma_total[p_idx, p_idx]],
    ])
    return gkp_flip_probability(Sigma, theta, ell=ell, N=N, eps=eps)


def measurement_error_rates(Graph, sig_0, labelled_nodes, version=None,
                            failed_sites=()):
    """GKP bit-flip probability of every ``(node, label)`` measurement.

    Nodes absent from ``Graph`` are skipped.  Returns ``{node: p}``.
    """
    rates = {}
    if _version(version) == "v1":
        Sigma_total, node_to_idx = _total_Sigma_v1(
            Graph, sig_0, macronodes=None, failed_sites=list(failed_sites))
        for q, label in labelled_nodes:
            if q in node_to_idx:
                theta, ell = gkp_quadrature(label, "v1")
                rates[q] = bitflip_error(theta, Sigma_total,
                                         mode_id=node_to_idx[q], ell=ell)
        return rates
    covs, node_to_idx = mode_covariances(Graph, sig_0, failed_sites=failed_sites)
    for q, label in labelled_nodes:
        if q in node_to_idx:
            theta, ell = gkp_quadrature(label, "v2")
            rates[q] = gkp_flip_probability(covs[node_to_idx[q]], theta, ell)
    return rates


def readout_map(Graph, labelled_nodes, failed_sites=(), schedule=None):
    """Exact linear map from independent noise sources to the read quadratures.

    Every noise source of the v2 model is an independent unit Gaussian:
    per mode the preparation, phase-shift and homodyne (x, p) noise, and per
    CZ the two correlated pairs (xi_x^i, xi_p^j), (xi_x^j, xi_p^i), written
    through the Cholesky factor of [[1, 1/2], [1/2, 4/3]].  Through the gate
    schedule, x_v collects its own x noise, and p_v collects its own p noise
    plus x_w at the moment of each gate (v, w).  Row k of the returned
    sparse matrix ``A`` gives the quadrature read by ``labelled_nodes[k]``
    in units of sigma_0, so ``A @ A.T`` is the read-quadrature covariance,
    correlations between modes included.  Also returns the bin spacing of
    each row.  Nodes absent from ``Graph`` must not be listed.
    """
    from scipy.sparse import csr_matrix
    if schedule is None:
        schedule = cz_schedule(Graph)
    nodes = list(Graph.nodes)
    i_of = {n: i for i, n in enumerate(nodes)}
    a, b = _prep_variances(nodes, 1.0, failed_sites)
    n_modes = len(nodes)
    # source columns: 6 per mode (prep x, prep p, R x, R p, m x, m p),
    # then 4 per edge (z1..z4 of the two CZ noise pairs)
    edge_col = {frozenset(e): 6 * n_modes + 4 * k for k, e in enumerate(Graph.edges())}
    L = np.linalg.cholesky(CZ_NOISE[np.ix_([0, 3], [0, 3])])   # [[1,.5],[.5,4/3]]

    def x_terms(v, before=None):
        """(column, coefficient) of x_v, using only gates of round < before."""
        i = i_of[v]
        out = [(6 * i, np.sqrt(a[i])), (6 * i + 2, 1.0)]
        for w in Graph[v]:
            g = frozenset((v, w))
            if before is None or schedule[g] < before:
                first = min(g, key=lambda n: i_of[n]) == v   # v plays "i" in (i, j)
                out.append((edge_col[g] + (0 if first else 2), L[0, 0]))
        return out

    def p_terms(v):
        i = i_of[v]
        out = [(6 * i + 1, np.sqrt(b[i])), (6 * i + 3, 1.0)]
        for w in Graph[v]:
            g = frozenset((v, w))
            out += x_terms(w, before=schedule[g])
            first = min(g, key=lambda n: i_of[n]) == v
            c = edge_col[g] + (2 if first else 0)            # pair holding xi_p^v
            out += [(c, L[1, 0]), (c + 1, L[1, 1])]
        return out

    rows, cols, vals, ells = [], [], [], []
    for k, (v, label) in enumerate(labelled_nodes):
        theta, ell = gkp_quadrature(label, "v2")
        i = i_of[v]
        terms = ([(col, np.cos(theta) * c) for col, c in x_terms(v) + [(6 * i + 4, 1.0)]]
                 + [(col, np.sin(theta) * c) for col, c in p_terms(v) + [(6 * i + 5, 1.0)]])
        for col, c in terms:
            rows.append(k); cols.append(col); vals.append(c)
        ells.append(ell)
    A = csr_matrix((vals, (rows, cols)),
                   shape=(len(labelled_nodes), 6 * n_modes + 4 * len(edge_col)))
    A.sum_duplicates()
    return A, np.array(ells)


def sample_readout_flips(A, ells, sig_0, shots, rng=None, batch=64):
    """GKP readout flips ``(shots, rows)``: sample all noise sources, take the
    read quadrature ``u = sig_0 A z`` and flag u in a wrong bin, i.e. u/ell
    nearest to an odd integer."""
    rng = np.random.default_rng() if rng is None else rng
    flips = np.empty((shots, A.shape[0]), dtype=bool)
    for start in range(0, shots, batch):
        z = rng.standard_normal((A.shape[1], min(batch, shots - start)))
        u = sig_0 * (A @ z).T / ells
        flips[start:start + z.shape[1]] = np.floor(u + 0.5) % 2 == 1
    return flips


def make_noise_model(meas_pattern, Graph, variance, noise_type,
                     noiseless_nodes=None, version=None):
    """
    Create a Qiskit-Aer NoiseModel that injects measurement bit-flip error
    for each (qubit, theta) in the measurement pattern.

    ``noiseless_nodes`` (optional set of graph node ids): qubits whose
    measurement is taken to be NOISELESS — no error channel is attached to
    them (phenomenological perfect-boundary convention, cf. the "perfect
    final round" convention in surface-code threshold studies). In
    'physical' mode the covariance is still built on the whole graph, so a
    noiseless node's squeezing noise still propagates into its neighbours'
    homodyne outcomes; only its OWN measurement outcome is exact.

    ``version`` selects the physical noise model (see the module docstring).
    """

    noise_model = NoiseModel()

    if noiseless_nodes:
        meas_pattern = [(q, th) for q, th in meas_pattern
                        if q not in noiseless_nodes]

    if noise_type == 'depolarizing':

        # Single-qubit depolarizing channel applied to each measurement.
        for qubit_index, _ in meas_pattern:
            depol_error = errors.depolarizing_error(variance, 1)
            noise_model.add_quantum_error(depol_error, 'measure', [qubit_index])

    if noise_type == 'measurement':

        for qubit_index, theta in meas_pattern:

            p = variance
            meas_error = pauli_error([('I', 1 - p), ('X', p)])
            noise_model.add_quantum_error(meas_error, 'measure', [qubit_index])

    if noise_type == 'physical':

        # Qubits removed from the graph (defect punctures) get no channel.
        rates = measurement_error_rates(Graph, variance, meas_pattern,
                                        version=version)
        for qubit_index, p in rates.items():
            p = max(0, min(1, p))
            meas_error = pauli_error([('I', 1 - p), ('X', p)])
            noise_model.add_quantum_error(meas_error, 'measure', [qubit_index])

    return noise_model

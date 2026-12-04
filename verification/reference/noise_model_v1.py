import numpy as np
from scipy.stats import norm
from qiskit_aer.noise import NoiseModel, errors, pauli_error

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

def total_Sigma(Graph, sig_0, macronodes, failed_sites=[]):
    """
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

def bitflip_error(theta, Sigma_total, mode_id, N=200, eps=1e-12):
    """
    Bit-flip error probability for a GKP qubit measurement at angle `theta`,
    due to quadrature displacement noise described by Sigma_total.

    Parameters
    ----------
    theta : float
        Measurement angle (radians).
    Sigma_total : 2M x 2M ndarray
        Total covariance matrix. Assumed ordering: [q0, q1, ..., q_{M-1}, p0, p1, ..., p_{M-1}].
    mode_id : int
        Index of the mode (0..M-1).
    N : int
        Number of odd-cell intervals to sum on each side (sum from -N..N-1).
    eps : float
        Small floor for sigma to avoid division by zero.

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

    # measurement direction vector in (q,p) plane
    v = np.array([np.cos(theta), np.sin(theta)])

    # extract 2x2 covariance for this mode assuming ordering [q0...q_{M-1}, p0...p_{M-1}]
    q_idx = mode_id
    p_idx = mode_id + M
    Sigma = np.array([
        [Sigma_total[q_idx, q_idx], Sigma_total[q_idx, p_idx]],
        [Sigma_total[p_idx, q_idx], Sigma_total[p_idx, p_idx]],
    ])

    # variance along measurement direction and corresponding std dev
    var_theta = float(v.T @ Sigma @ v)
    if var_theta < 0 and abs(var_theta) < 1e-12:
        var_theta = 0.0
    if var_theta < 0:
        raise ValueError("Computed variance is negative (covariance matrix may be invalid).")

    sig_theta = np.sqrt(max(var_theta, eps))

    # Probability of being in each odd interval [(2n+1)√π, (2n+3)√π]
    # For Gaussian(0, sig_theta^2), the probability is Phi(b/sig) - Phi(a/sig).
    sqrt_pi = np.sqrt(np.pi)
    n_vals = np.arange(-N, N)  # will sum N*2 intervals total
    a = (2 * n_vals + 1/2.0) * sqrt_pi
    b = (2 * n_vals + 3/2.0) * sqrt_pi

    # use standard normal cdf
    p_intervals = norm.cdf(b / sig_theta) - norm.cdf(a / sig_theta)
    p = float(np.sum(p_intervals))

    return p

def make_noise_model(meas_pattern, Graph, variance, noise_type,
                     noiseless_nodes=None):
    """
    Create a Qiskit-Aer NoiseModel that injects measurement bit-flip error
    for each (qubit, theta) in the measurement pattern.

    ``noiseless_nodes`` (optional set of graph node ids): qubits whose
    measurement is taken to be NOISELESS — no error channel is attached to
    them (phenomenological perfect-boundary convention, cf. the "perfect
    final round" convention in surface-code threshold studies). In
    'physical' mode the full covariance ``total_Sigma`` is still built on
    the whole graph, so a noiseless node's squeezing noise still propagates
    into its neighbours' homodyne outcomes; only its OWN measurement
    outcome is exact.


    # Add measurement error for qubit 0
    meas_error_q0 = pauli_error([('I', 1 - p_error_q0), ('X', p_error_q0)])
    noise_model.add_quantum_error(meas_error_q0, 'measure', [0])

    # Add measurement error for qubit 1
    meas_error_q1 = pauli_error([('I', 1 - p_error_q1), ('X', p_error_q1)])
    noise_model.add_quantum_error(meas_error_q1, 'measure', [1])
    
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

        Sigma_total, node_to_idx = total_Sigma(
            Graph, variance, macronodes=None, failed_sites=[])

        for qubit_index, theta in meas_pattern:
            # Translate raw qubit (graph node id) → matrix index, since
            # total_Sigma now returns a (Ns x Ns) matrix indexed by the
            # position of each node in ``list(Graph.nodes)`` rather than
            # by the raw node id (graphs after defect-puncturing have
            # gaps in their node IDs).
            if qubit_index not in node_to_idx:
                # Qubit was removed from the graph (e.g. defect puncture).
                # Skip: no measurement will land on it.
                continue
            mode_idx = node_to_idx[qubit_index]
            theta_f = (np.pi / 2) if (isinstance(theta, str) and theta == "Z") else 0.0
            p = bitflip_error(theta_f, Sigma_total, mode_id=mode_idx)
            p = max(0, min(1, p))

            meas_error = pauli_error([('I', 1 - p), ('X', p)])
            noise_model.add_quantum_error(meas_error, 'measure', [qubit_index])

    return noise_model
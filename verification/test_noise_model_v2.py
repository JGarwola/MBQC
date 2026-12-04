"""Regression tests for the corrected (v2) GKP noise model, utils/noise_model.py.

Checks, in order:
  1. Trotter limits: the noisy CZ = exp(i x1 x2) and the squeezer S(s) give
     the closed-form error covariances of the paper's Appendix A.
  2. cz_schedule is a proper edge colouring with max-degree rounds on RHG
     graphs (four rounds), deterministic.
  3. mode_covariances (closed form) == explicit propagation of the full
     2N x 2N covariance, for every mode, with and without failed sites and
     for several gate orders.
  4. Bulk values with a four-round schedule: Var x = 7, Var p = 67/3
     (units of sigma_0^2), Cov = 0.
  5. The model is exactly quadratic in sigma_0.
  6. gkp_quadrature maps X -> p, Z -> x, Y -> pi/4 with ell = sqrt(pi/2),
     and measurement_error_rates reads that quadrature of the right mode:
     each rate equals the wrong-bin probability written out by hand from
     the mode's covariance.  A failed site reads 1/2.
  7. readout_map (the exact correlated sampler): A A^T equals the full
     propagated covariance of all read quadratures, cross-mode terms and
     failed sites included, and sampled flip rates match the marginals.
  8. The Stim translation maps rz(k pi/2) to I / S / Z / S_DAG.
  9. version="v1" reproduces the original (pre-correction) total_Sigma
     exactly. The reference is the original implementation, kept in
     verification/reference/noise_model_v1.py.

Run this file directly with python3 from the repo root.
"""
# --- repo path setup ------------------------------------------------------
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if REPO_ROOT not in _sys.path:
    _sys.path.insert(0, REPO_ROOT)
# --------------------------------------------------------------------------

import types

import networkx as nx
import numpy as np

import utils.noise_model as nmod
from utils.plotting3d import primal_dual_G1_nearest_graph

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def trotter_limits():
    J = np.array([[0, 1], [1, 0]]); I2 = np.eye(2); Z = np.zeros((2, 2))
    Nt = 4000
    acc = sum(np.block([[I2, Z], [k / Nt * J, I2]]) @ np.block([[I2, Z], [k / Nt * J, I2]]).T
              for k in range(Nt)) / Nt
    check("CZ Trotter limit", np.allclose(acc, nmod.CZ_NOISE, atol=1e-3),
          f"max dev {np.abs(acc - nmod.CZ_NOISE).max():.1e}")
    T = np.block([[I2, Z], [J, I2]])
    Om = np.block([[Z, I2], [-I2, Z]])
    check("CZ characteristic matrix is symplectic", np.allclose(T @ Om @ T.T, Om))
    s = np.sqrt(2)
    acc = sum(np.diag([s ** (-2 * k / Nt), s ** (2 * k / Nt)]) for k in range(Nt)) / Nt
    ref = np.sinh(np.log(s)) / np.log(s) * np.diag([1 / s, s])
    check("squeezer Trotter limit", np.allclose(acc, ref, atol=1e-3))


def rhg(n):
    return nx.convert_node_labels_to_integers(primal_dual_G1_nearest_graph(n, n, n))


def pipeline_graph(d=6, layers=3):
    from utils.MBQC_model_with_decoding import MBQC_3D_cluster_state
    from utils.rhg_graph import generate_RHG_graph_with_MBQC_circuit
    m = MBQC_3D_cluster_state(s1=d, s2=d, N=1)
    for _ in range(layers):
        m.Id(0)
    return generate_RHG_graph_with_MBQC_circuit(d, d, 1, m)


def schedule_checks(G, label):
    sch = nmod.cz_schedule(G)
    proper = all(len({sch[frozenset((v, w))] for w in G[v]}) == G.degree(v) for v in G)
    n_rounds = len(set(sch.values()))
    check(f"{label}: proper colouring with max-degree rounds",
          proper and n_rounds == max(d for _, d in G.degree()),
          f"{n_rounds} rounds, bipartite={nx.is_bipartite(G)}")
    check(f"{label}: schedule deterministic", sch == nmod.cz_schedule(G))
    return sch


def closed_vs_full(G, label, sch, failed=()):
    covs, idx = nmod.mode_covariances(G, 0.7, failed_sites=failed, schedule=sch)
    S, idx2 = nmod.total_Sigma(G, 0.7, failed_sites=list(failed), version="v2",
                               schedule=sch)
    n = len(idx)
    full = np.array([[[S[i, i], S[i, n + i]], [S[n + i, i], S[n + i, n + i]]]
                     for i in range(n)])
    err = np.abs(full - covs).max() / max(1.0, np.abs(full).max())
    check(f"{label}: closed form == full propagation", idx == idx2 and err < 1e-12,
          f"rel err {err:.1e}")


def wrong_bin(var, ell):
    """Wrong-bin probability of a centred Gaussian of variance ``var``."""
    from scipy.stats import norm
    n, s = np.arange(-400, 400), np.sqrt(var)
    return float(np.sum(norm.cdf((2 * n + 1.5) * ell / s)
                        - norm.cdf((2 * n + 0.5) * ell / s)))


def rate_checks(G):
    sig = 0.07
    covs, idx = nmod.mode_covariances(G, sig)
    q = max(idx, key=lambda n: covs[idx[n]][1, 1])          # a bulk mode
    V = covs[idx[q]]
    expect = {"X": wrong_bin(V[1, 1], np.sqrt(np.pi)),       # X reads p
              "Z": wrong_bin(V[0, 0], np.sqrt(np.pi)),       # Z reads x
              "Y": wrong_bin((V[0, 0] + V[1, 1]) / 2 + V[0, 1],  # (x+p)/sqrt2
                             np.sqrt(np.pi / 2))}
    got = {b: nmod.measurement_error_rates(G, sig, [(q, b)])[q] for b in "XYZ"}
    check("measurement_error_rates: X reads p, Z reads x, Y reads (x+p)/sqrt2",
          all(np.isclose(got[b], expect[b], rtol=1e-9) for b in "XYZ"),
          f"{got} vs {expect}")
    p_fail = nmod.measurement_error_rates(G, sig, [(q, "Z")], failed_sites=[q])[q]
    check("failed site (squeezed vacuum) reads 1/2", np.isclose(p_fail, 0.5),
          f"{p_fail:.4f}")


def readout_map_checks(G):
    nodes = list(G.nodes)
    failed = nodes[::37]
    S, idx = nmod._total_Sigma_v2(G, 1.0, failed_sites=failed)
    n = len(idx)
    A, _ = nmod.readout_map(G, [(v, "Z") for v in nodes] + [(v, "X") for v in nodes],
                            failed_sites=failed)
    order = [idx[v] for v in nodes]
    order += [n + i for i in order]                         # x block, then p block
    err = np.abs((A @ A.T).toarray() - S[np.ix_(order, order)]).max() / np.abs(S).max()
    check("readout_map: A A^T == full covariance (cross-mode, failed sites)",
          err < 1e-12, f"rel err {err:.1e}")
    sig, shots = 0.08, 20000
    lab = [(v, "X") for v in nodes]
    AX, ells = nmod.readout_map(G, lab)
    rate = nmod.sample_readout_flips(AX, ells, sig, shots, np.random.default_rng(7)).mean(0)
    p = np.array([nmod.measurement_error_rates(G, sig, [q])[q[0]] for q in lab])
    z = np.abs(rate - p) / np.sqrt(p * (1 - p) / shots + 1e-12)
    check("sampled flip rates match the marginal rates", z.max() < 4.5,
          f"max |z| = {z.max():.2f} over {len(p)} modes")


def main():
    trotter_limits()

    G = rhg(4)
    sch = schedule_checks(G, "unit-cell RHG 4x4x4")
    closed_vs_full(G, "unit-cell RHG 4x4x4", sch)
    closed_vs_full(G, "unit-cell RHG 4x4x4, failed sites", sch,
                   failed=list(G.nodes)[::17])
    rng = np.random.default_rng(3)
    order = list(G.edges()); rng.shuffle(order)
    closed_vs_full(G, "unit-cell RHG 4x4x4, random order", sch=
                   {frozenset(e): t for t, e in enumerate(order)})

    covs, idx = nmod.mode_covariances(G, 1.0, schedule=sch)
    bulk = [v for v in G if G.degree(v) == 4 and all(G.degree(w) == 4 for w in G[v])]
    vx = {round(covs[idx[v]][0, 0], 9) for v in bulk}
    vp = {round(covs[idx[v]][1, 1], 9) for v in bulk}
    check("bulk Var x = 7, Var p = 67/3, Cov = 0",
          vx == {7.0} and vp == {round(67 / 3, 9)} and
          np.abs(covs[:, 0, 1]).max() == 0,
          f"{len(bulk)} bulk modes, Var x {vx}, Var p {vp}")
    allmax = covs[:, 1, 1].max()
    check("four-round schedule: bulk p variance is the lattice maximum",
          np.isclose(allmax, 67 / 3), f"max {allmax:.4f}")

    c2, _ = nmod.mode_covariances(G, 0.3, schedule=sch)
    check("quadratic in sigma_0", np.allclose(c2, 0.09 * covs))

    Gp = pipeline_graph()
    schp = schedule_checks(Gp, "pipeline Id x3 d=6")
    closed_vs_full(Gp, "pipeline Id x3 d=6", schp)

    q = nmod.gkp_quadrature
    ok = (q("X") == (np.pi / 2, np.sqrt(np.pi)) and q("Z") == (0.0, np.sqrt(np.pi))
          and q("Y") == (np.pi / 4, np.sqrt(np.pi / 2)) and q(0.0) == q("X")
          and q(np.pi) == q("X") and q(np.pi / 2) == q("Y"))
    try:
        q("A"); ok = False
    except ValueError:
        pass
    try:
        q(np.pi / 8); ok = False
    except ValueError:
        pass
    check("gkp_quadrature mapping (X->p, Z->x, Y->pi/4; non-Pauli raises)", ok)
    check("v1 mapping unchanged (Z->pi/2, else 0)",
          q("Z", "v1") == (np.pi / 2, np.sqrt(np.pi)) and q("X", "v1")[0] == 0.0)
    rate_checks(Gp)
    readout_map_checks(Gp)
    try:
        from utils.pipeline import _stim_rz
        check("Stim rz(k pi/2) -> I, S, Z, S_DAG; other angles rejected",
              [_stim_rz(k * np.pi / 2) for k in (0, 1, 2, -1, 3)]
              == ["I", "S", "Z", "S_DAG", "S_DAG"] and _stim_rz(0.3) is None)
    except ImportError as e:
        print(f"  [skip] Stim rz mapping ({e})")

    # v1 == the original implementation, kept in verification/reference/
    ref = _os.path.join(REPO_ROOT, "verification", "reference", "noise_model_v1.py")
    try:
        with open(ref) as fh:
            src = fh.read()
        src = src.replace("from qiskit_aer.noise import NoiseModel, errors, pauli_error", "")
        old = types.ModuleType("old_noise_model"); exec(src, old.__dict__)
        S_old, i_old = old.total_Sigma(Gp, 0.08, macronodes=None, failed_sites=[])
        S_new, i_new = nmod.total_Sigma(Gp, 0.08, version="v1")
        check("v1 == original implementation (verification/reference/noise_model_v1.py)",
              i_old == i_new and np.array_equal(S_old, S_new))
    except OSError as e:
        check("v1 == original implementation", False, str(e))

    print()
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())

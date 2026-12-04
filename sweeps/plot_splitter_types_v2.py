"""Splitter-type comparison for one RHG macronode (paper Appendix B,
Fig. splitter_types) under the corrected element noise model.

Rebuilds the four intra-macronode splitter graphs of notebooks/macronodes.ipynb
(star, cascade, tree, 2^j; n = 4 modes per macronode, the central mode 0
also coupled to n single modes of neighbouring macronodes) and propagates
the Gaussian noise of every optical element through the circuit:

  * every mode starts with isotropic preparation noise sigma_0^2;
  * every beam splitter (intra-macronode B, and the inter-macronode
    B' = R(-pi/2)_w B R(pi/2)_w) is passive, so its photon loss/gain adds
    isotropic noise sigma_0^2 on each of its two modes (Appendix A, the
    phase-shift argument), and each phase shift adds sigma_0^2 on its mode;
  * the errors are propagated through all later elements, in the graph's
    edge order (as in the previous notebook);
  * homodyne detection adds sigma_0^2.

Beam-splitter convention: x_v -> (x_v + x_w)/sqrt2, x_w -> (x_w - x_v)/sqrt2,
the same on p.  Output: figures/splitter_types_n4.pdf (+ the paper copy), house style.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
import sys
sys.path.insert(0, ROOT)
from utils.noise_model import GKP_QUADRATURE, gkp_flip_probability
sys.path.insert(0, HERE)
import paper_style as ps

ps.use_house_style()


def create_graph(n=4, type="star"):
    """Graph and macronode list of notebooks/macronodes.ipynb (unchanged)."""
    macronodes = []
    G = nx.Graph()
    G.add_nodes_from(range(2 * n))
    for k in range(n, 2 * n):
        G.add_edge(0, k)
    if type == "star":
        for k in range(1, n):
            G.add_edge(0, k)
    elif type == "cascade":
        for k in range(1, n):
            G.add_edge(n - k, n - k - 1)
    elif type == "tree":
        for l in np.linspace(1, np.ceil(np.log2(n)), dtype=int):
            for k in np.linspace(0, np.floor((n - 1) / 2 ** l + 1 / 2) - 1, dtype=int):
                G.add_edge(int(2 ** l * k), int(2 ** l * (k + 1 / 2)))
    elif type == "2^j":
        for l in np.linspace(1, np.ceil(np.log2(n)), dtype=int):
            for kp in np.linspace(1, int(2 ** (l - 1)), dtype=int):
                for k in np.linspace(0, int(n / (2 ** l)) - 1, dtype=int):
                    G.add_edge(int(2 ** l * k + kp - 1), int(2 ** l * (k + 1 / 2) + kp - 1))
    macronodes.append(list(range(n)))
    for k in range(n, 2 * n):
        macronodes.append([k])
    return G, macronodes


def unit_covariance(G, macronodes):
    """Covariance per unit sigma_0^2, ordering [x_0..x_{M-1}, p_0..p_{M-1}]."""
    M = G.number_of_nodes()
    which = {v: i for i, mn in enumerate(macronodes) for v in mn}
    S = np.eye(2 * M)                                   # preparation

    def apply(T, modes):
        nonlocal S
        S = T @ S @ T.T
        for m in modes:                                 # element noise
            S[m, m] += 1.0
            S[M + m, M + m] += 1.0

    def bs(v, w):
        T = np.eye(2 * M)
        c = 1 / np.sqrt(2)
        for off in (0, M):
            T[off + v, off + v], T[off + v, off + w] = c, c
            T[off + w, off + v], T[off + w, off + w] = -c, c
        return T

    def rot(th, w):
        T = np.eye(2 * M)
        T[w, w], T[w, M + w] = np.cos(th), -np.sin(th)
        T[M + w, w], T[M + w, M + w] = np.sin(th), np.cos(th)
        return T

    for u, v in G.edges():
        if which[u] == which[v]:
            apply(bs(u, v), (u, v))
        else:
            w = v if len(macronodes[which[v]]) == 1 else u
            apply(rot(np.pi / 2, w), (w,))              # B' = R(-pi/2) B R(pi/2)
            apply(bs(u, v), (u, v))
            apply(rot(-np.pi / 2, w), (w,))
    return S + np.eye(2 * M)                            # homodyne


BASIS_STYLE = (("X", "-"), ("Y", "--"), ("Z", ":"))


def main():
    n = 4
    types = ["star", "cascade", "tree", "2^j"]
    titles = {"star": "star", "cascade": "cascade", "tree": "tree", "2^j": r"$2^j$"}
    cmap = plt.get_cmap("tab10")
    sig = np.linspace(0, 1.2, 241)
    fig, axes = plt.subplots(2, 4, figsize=(ps.TEXTWIDTH, 3.4),
                             gridspec_kw={"height_ratios": [1, 1.25]})
    print("unit-noise variance per macronode mode (x = p):")
    for i, t in enumerate(types):
        G, macronodes = create_graph(n, t)
        colors = [cmap(k) for k in range(n)] + ["black"] * n
        ax = axes[0, i]
        nx.draw(G, pos=nx.spring_layout(G, seed=42), ax=ax, node_color=colors,
                node_size=70, width=0.6, with_labels=False)
        ax.set_title(f"Splitter type: {titles[t]}")
        S = unit_covariance(G, macronodes)
        M = G.number_of_nodes()
        print(f"  {t:8s} " + "  ".join(f"m{k}={S[k, k]:.2f}" for k in range(n)))
        ax2 = axes[1, i]
        for basis, ls in BASIS_STYLE:
            th, ell = GKP_QUADRATURE[basis]
            for k in range(n):
                cov = np.array([[S[k, k], S[k, M + k]], [S[M + k, k], S[M + k, M + k]]])
                p = [gkp_flip_probability(cov * s * s, th, ell) for s in sig]
                ax2.plot(sig, p, ls=ls, color=colors[k], lw=0.9, alpha=0.85)
        ax2.set_xlabel(r"$\sigma_0$")
        ax2.set_ylim(-0.01, 0.52)
        ps.style(ax2)
    # one legend for the mode colours and one for the bases
    axes[1, 0].set_ylabel(r"$p_{\mathrm{err}}$")
    axes[1, 0].legend([Line2D([], [], color=cmap(k), lw=1.2) for k in range(n)],
                      [f"mode {k}" for k in range(n)],
                      loc="lower right", frameon=False)
    axes[1, 1].legend([Line2D([], [], color="0.3", ls=ls, lw=0.9) for _, ls in BASIS_STYLE],
                      [f"{b} basis" for b, _ in BASIS_STYLE],
                      loc="lower right", frameon=False)
    fig.tight_layout()
    ps.save(fig, "splitter_types_n4", paper=True)


if __name__ == "__main__":
    main()

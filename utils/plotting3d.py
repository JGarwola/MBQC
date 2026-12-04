"""3D lattice visualization helpers (matplotlib).

Plot helpers for the infinite-lattice cutout view plus the small geometric
predicates they share. Importing this module applies the project matplotlib
rcParams (LaTeX text, fig size) exactly as the legacy module did.
"""

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from .cell_complex import generate_cells

fsize = 24
tsize = 24

tdir = 'in'
major = 7.5
minor = 4.5

style = 'default'

plt.style.use(style)
plt.rcParams['text.usetex'] = False
plt.rcParams['font.size'] = fsize
plt.rcParams['legend.fontsize'] = tsize
plt.rcParams['xtick.direction'] = tdir
plt.rcParams['ytick.direction'] = tdir
plt.rcParams['xtick.major.size'] = major
plt.rcParams['xtick.minor.size'] = minor
plt.rcParams['ytick.major.size'] = major
plt.rcParams['ytick.minor.size'] = minor
plt.rcParams["figure.figsize"] = (16,9)
plt.rcParams['axes.grid']=False
plt.rcParams['grid.alpha'] = 0.25
#mpl.rcParams.update({"axes.grid" : True, "grid.alpha": 0.25})
plt.rcParams['figure.dpi'] = 400
plt.rcParams['text.usetex'] = True

def link_midpoint(link):
    x1, y1, z1, x2, y2, z2 = link
    return ((x1 + x2) / 2,
            (y1 + y2) / 2,
            (z1 + z2) / 2)

def in_window(p, s1, s2, s3, eps=1e-9):
    x, y, z = p
    return (
        -eps <= x <= s1 + eps and
        -eps <= y <= s2 + eps and
        -eps <= z <= s3 + eps
    )

def draw_cube_edges_infinite(ax, s1, s2, s3, shift, color):
    sites = generate_cells(dim=0, s1=s1, s2=s2, s3=s3, shift=shift, pad=1)
    site_set = set(sites)

    for x, y, z in sites:
        for dx, dy, dz in [(1,0,0), (0,1,0), (0,0,1)]:
            nbr = (x + dx, y + dy, z + dz)
            if nbr in site_set:
                mid = ((x + nbr[0]) / 2,
                       (y + nbr[1]) / 2,
                       (z + nbr[2]) / 2)
                if in_window(mid, s1, s2, s3):
                    ax.plot(
                        [x, nbr[0]],
                        [y, nbr[1]],
                        [z, nbr[2]],
                        linestyle="dashed",
                        color=color,
                        alpha=0.6,
                        linewidth=1
                    )

def primal_dual_G1_nearest_graph(s1, s2, s3):
    G = nx.Graph()

    # Primal links
    p_sites = generate_cells(dim=0,s1=s1, s2=s2, s3=s3, pad=1, shift=(0, 0, 0))
    p_links = generate_cells(dim=1, points=p_sites)

    for i, link in enumerate(p_links):
        mp = link_midpoint(link)
        if in_window(mp, s1, s2, s3):
            G.add_node(
                ("p", i),
                pos=mp,
                kind="primal",
                link=link
            )

    # Dual links (shifted by (0.5,0.5,0.5))
    d_sites = generate_cells(dim=0, s1=s1, s2=s2, s3=s3, pad=1, shift=(0.5, 0.5, 0.5))
    d_links = generate_cells(dim=1, points=d_sites)

    for i, link in enumerate(d_links):
        mp = link_midpoint(link)
        if in_window(mp, s1, s2, s3):
            G.add_node(
                ("d", i),
                pos=mp,
                kind="dual",
                link=link
            )

    # Nearest-neighbour edges among all nodes
    nodes = list(G.nodes(data=True))
    pos = {n: d["pos"] for n, d in nodes}

    for i, (u, _) in enumerate(nodes):
        for v, _ in nodes[i + 1:]:
            if np.linalg.norm(
                np.array(pos[u]) - np.array(pos[v])
            ) <= 0.51:
                G.add_edge(u, v)

    return G

def plot_3d_graph_infinite_cutout(G, s1, s2, s3, edges=True, outline=True):
    pos = nx.get_node_attributes(G, "pos")
    kind = nx.get_node_attributes(G, "kind")

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    # graph edges
    if edges:
        for u, v in G.edges():
            ax.plot(
                [pos[u][0], pos[v][0]],
                [pos[u][1], pos[v][1]],
                [pos[u][2], pos[v][2]],
                color="blue",
                alpha=0.5,
            )

    primal = [n for n in G if kind[n] == "primal"]
    dual   = [n for n in G if kind[n] == "dual"]

    ax.scatter(*zip(*[pos[n] for n in primal]), color="black", s=30, label="Primal")
    ax.scatter(*zip(*[pos[n] for n in dual]),   color="red",   s=30, label="Dual")

    if outline:
        draw_cube_edges_infinite(ax, s1, s2, s3, shift=(0,0,0), color="black")
        draw_cube_edges_infinite(ax, s1, s2, s3, shift=(0.5,0.5,0.5), color="red")

    ax.set_xlim(0, s1)
    ax.set_ylim(0, s2)
    ax.set_zlim(0, s3)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    ax.set_title("RHG lattice unit cell")
    ax.legend()
    ax.grid(False)
    plt.tight_layout()
    plt.show()

def _get_dual_node_coordinates(G):
    dual_nodes = [(n, G.nodes[n]["pos"]) for n in G if G.nodes[n].get("kind") == "dual"]
    return dual_nodes

def _get_dual_node_coordinates_with_links(G):
    # If you also want the underlying dual link endpoints you stored:
    dual_nodes_with_links = [(n, G.nodes[n]["pos"], G.nodes[n]["link"])
                            for n in G if G.nodes[n].get("kind") == "dual"]
    return dual_nodes_with_links



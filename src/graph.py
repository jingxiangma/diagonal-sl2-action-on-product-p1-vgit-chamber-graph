"""
graph.py — NetworkX graph construction for the VGIT chamber structure of the
diagonal SL(2) action on (P^1)^n.

Relies on geometry.py and search.py (same package) for wall generation and
chamber discovery.
"""

import networkx as nx

from geometry import generate_walls
from search import find_all_chambers_with_adjacency, _starting_chamber, StateStore


# ---------------------------------------------------------------------------
# build_graph
# ---------------------------------------------------------------------------

def build_graph(n: int, **kwargs) -> nx.Graph:
    """Build a NetworkX graph representing the VGIT chamber adjacency structure.

    Each node is a chamber sign tuple (one +1 or -1 per internal wall).
    Two nodes are connected by an edge if the corresponding chambers are
    adjacent (differ in exactly one wall sign and are both non-empty).

    Parameters
    ----------
    n : int
        Number of points (>= 4 for non-trivial chamber structure).
    **kwargs
        Forwarded to find_all_chambers_with_adjacency (e.g. store,
        initial_visited, initial_edges, initial_queue for resume support).

    Returns
    -------
    networkx.Graph
        Undirected graph with:
          - nodes: chamber tuples of +1 / -1 values
          - edges: adjacency between chambers
          - graph["n"]: the value of n
          - graph["num_walls"]: number of internal walls for this n
    """
    chambers, edges = find_all_chambers_with_adjacency(n, **kwargs)

    G = nx.Graph()

    for chamber in sorted(chambers):
        G.add_node(chamber)

    for edge in sorted(tuple(sorted(edge)) for edge in edges):
        a, b = edge
        G.add_edge(a, b)

    walls = generate_walls(n)
    G.graph["n"] = n
    G.graph["num_walls"] = len(walls)

    return G


# ---------------------------------------------------------------------------
# get_center_chamber
# ---------------------------------------------------------------------------

def get_center_chamber(n: int, walls: list) -> tuple:
    """Return the deterministic starting chamber used as the graph reference.

    The literal symmetric point [1/n, ..., 1/n] can lie on internal walls for
    some values of n, so this delegates to _starting_chamber from search.py
    instead of recomputing a chamber from the symmetric point.

    Parameters
    ----------
    n : int
        Number of points.
    walls : list[frozenset]
        Ordered list of wall subsets as returned by generate_walls(n).

    Returns
    -------
    tuple
        The starting chamber sign vector used for distance summaries.
    """
    return _starting_chamber(n, walls)


# ---------------------------------------------------------------------------
# max_distance_from_center
# ---------------------------------------------------------------------------

def max_distance_from_center(G: nx.Graph, center: tuple) -> int:
    """Compute the maximum shortest-path distance from center to any other node.

    Parameters
    ----------
    G : networkx.Graph
        The chamber adjacency graph.
    center : tuple
        The center chamber node (must be present in G).

    Returns
    -------
    int
        Maximum shortest-path distance from center to any reachable node in G.
    """
    lengths = nx.single_source_shortest_path_length(G, center)
    return max(lengths.values())


# ---------------------------------------------------------------------------
# graph_summary
# ---------------------------------------------------------------------------

def graph_summary(G: nx.Graph, center: tuple) -> dict:
    """Return a summary statistics dictionary for the chamber graph.

    Parameters
    ----------
    G : networkx.Graph
        The chamber adjacency graph built by build_graph.
    center : tuple
        The center chamber node used as the reference for distance computation.

    Returns
    -------
    dict with keys:
        "num_chambers"            : int — number of chambers (nodes)
        "num_edges"               : int — number of adjacency edges
        "max_distance_from_center": int — eccentricity of the center node
        "n"                       : int — number of points (from G.graph["n"])
    """
    return {
        "num_chambers": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "max_distance_from_center": max_distance_from_center(G, center),
        "n": G.graph["n"],
    }


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    n = 5
    G = build_graph(n)
    walls = generate_walls(n)
    center = get_center_chamber(n, walls)
    summary = graph_summary(G, center)
    print(summary)

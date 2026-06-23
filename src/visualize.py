"""
visualize.py — Visualization utilities for the VGIT chamber graph.

Provides matplotlib-based graph plotting and GraphML export.
"""

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend; must be set before importing pyplot
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import networkx as nx


# ---------------------------------------------------------------------------
# plot_chamber_graph
# ---------------------------------------------------------------------------

def plot_chamber_graph(G, center, n, output_path):
    """Create and save a matplotlib figure of the chamber adjacency graph.

    Parameters
    ----------
    G : networkx.Graph
        The chamber adjacency graph (nodes are sign-vector tuples).
    center : tuple
        The center chamber node, drawn in a distinct color (red).
    n : int
        Number of points; used in the figure title.
    output_path : str or Path
        File path where the PNG image will be saved.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Compute layout
    pos = nx.spring_layout(G, seed=42)

    # Compute shortest-path distances from center for all nodes
    lengths = nx.single_source_shortest_path_length(G, center)
    max_dist = max(lengths.values()) if lengths else 1

    # Build ordered node lists and color arrays
    nodes = list(G.nodes())
    non_center_nodes = [node for node in nodes if node != center]

    # Colors for non-center nodes based on distance
    colormap = plt.cm.viridis
    non_center_colors = [colormap(lengths[node] / max(max_dist, 1)) for node in non_center_nodes]

    # Draw edges first (behind nodes)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.4, edge_color="gray", width=0.8)

    # Draw non-center nodes colored by distance
    if non_center_nodes:
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=non_center_nodes,
            node_color=non_center_colors,
            node_size=80,
            ax=ax,
        )

    # Draw center node in red, on top
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=[center],
        node_color=["red"],
        node_size=150,
        ax=ax,
    )

    # No labels (tuples are too long)
    ax.set_title(
        f"VGIT Chamber Graph (n={n}): "
        f"{G.number_of_nodes()} chambers, {G.number_of_edges()} edges"
    )
    ax.axis("off")

    # Colorbar for distance from center
    sm = plt.cm.ScalarMappable(
        cmap=colormap,
        norm=mcolors.Normalize(vmin=0, vmax=max_dist),
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("Distance from center")

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# export_graphml
# ---------------------------------------------------------------------------

def export_graphml(G, output_path):
    """Export the chamber graph to GraphML format with Gephi-compatible node attributes.

    Each node receives three attributes so Gephi can use them directly:
      - 'id'        : string representation of the sign tuple (also the node id)
      - 'signature' : same sign tuple as a human-readable string for node labels
      - 'n'         : number of points (copied from G.graph["n"])
      - 'num_walls' : number of internal walls (copied from G.graph["num_walls"])

    Global graph attributes ('n', 'num_walls') are intentionally promoted to
    node-level because Gephi ignores GraphML <data> elements on the <graph>
    element itself.

    Parameters
    ----------
    G : networkx.Graph
        The chamber adjacency graph built by build_graph.
    output_path : str or Path
        File path where the GraphML file will be written.
    """
    n         = G.graph.get("n", None)
    num_walls = G.graph.get("num_walls", None)

    G_copy = nx.relabel_nodes(G, {node: str(node) for node in G.nodes()})

    for node in G_copy.nodes():
        G_copy.nodes[node]["signature"]  = node          # already a string after relabel
        G_copy.nodes[node]["n"]          = n
        G_copy.nodes[node]["num_walls"]  = num_walls

    nx.write_graphml(G_copy, str(output_path))

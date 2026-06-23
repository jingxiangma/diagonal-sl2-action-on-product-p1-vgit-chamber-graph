"""
main.py — CLI entry point for VGIT chamber analysis.

Usage:
  python main.py --n 5            # Run for a single value of n
  python main.py --n 6 --resume   # Resume n=6 from checkpoint if one exists
  python main.py --all            # Run for n=5 and n=6 sequentially
"""

import argparse
import logging
import time
from pathlib import Path

from geometry import generate_walls
from graph import build_graph, get_center_chamber, graph_summary
from search import StateStore
from visualize import plot_chamber_graph, export_graphml

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"

logger = logging.getLogger("vgit")


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(n: int) -> None:
    """Configure the 'vgit' logger to write to console and a per-n log file.

    Clears any existing handlers so that successive calls (e.g. --all) do not
    accumulate duplicate handlers.
    """
    root = logging.getLogger("vgit")
    root.setLevel(logging.INFO)
    root.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
    )

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root.addHandler(ch)

    fh = logging.FileHandler(OUTPUTS_DIR / f"vgit_n{n}.log")
    fh.setFormatter(fmt)
    root.addHandler(fh)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_for_n(n: int, resume: bool = False) -> None:
    """Run the full chamber analysis pipeline for a given n."""
    if n < 4:
        raise ValueError("n must be at least 4 for a non-trivial chamber structure.")

    OUTPUTS_DIR.mkdir(exist_ok=True)
    setup_logging(n)

    logger.info(f"=== VGIT chamber analysis: n={n} ===")
    t_start = time.perf_counter()

    # --- Checkpointing / resume ---
    store = StateStore(OUTPUTS_DIR / f"checkpoint_n{n}.json")
    initial_visited = initial_edges = initial_queue = None

    if resume and store.exists():
        initial_visited, initial_edges, initial_queue = store.load()
        logger.info(
            f"Loaded checkpoint: {len(initial_visited):,} chambers, "
            f"{len(initial_edges):,} edges, "
            f"{len(initial_queue):,} chambers in queue."
        )
    elif resume:
        logger.info("No checkpoint found — starting fresh.")

    # --- Build chamber graph ---
    G = build_graph(
        n,
        store=store,
        initial_visited=initial_visited,
        initial_edges=initial_edges,
        initial_queue=initial_queue,
    )

    # --- Summary ---
    walls  = generate_walls(n)
    center = get_center_chamber(n, walls)
    summary = graph_summary(G, center)
    logger.info(str(summary))

    elapsed = time.perf_counter() - t_start
    logger.info(f"Total wall-clock time: {elapsed:.1f}s")

    # --- Outputs ---
    png_path = OUTPUTS_DIR / f"chamber_graph_n{n}.png"
    plot_chamber_graph(G, center, n, png_path)
    logger.info(f"Chamber graph image saved to: {png_path}")

    graphml_path = OUTPUTS_DIR / f"chamber_graph_n{n}.graphml"
    export_graphml(G, graphml_path)
    logger.info(f"Chamber graph GraphML saved to: {graphml_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "VGIT chamber graph generator for the diagonal SL(2) action on (P^1)^n."
        ),
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--n",
        type=int,
        metavar="N",
        help="Run the pipeline for a single value of n (e.g. --n 5).",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Run the pipeline for n=5 and n=6 sequentially.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "If a checkpoint file outputs/checkpoint_n{n}.json exists, "
            "resume BFS from where the previous run left off."
        ),
    )

    args = parser.parse_args()

    if args.all:
        for n in (5, 6):
            run_for_n(n, resume=args.resume)
    else:
        if args.n < 4:
            parser.error("--n must be at least 4")
        run_for_n(args.n, resume=args.resume)


if __name__ == "__main__":
    main()

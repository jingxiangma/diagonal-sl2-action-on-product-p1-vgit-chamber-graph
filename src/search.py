"""
search.py — Chamber discovery for the VGIT chamber structure of the diagonal
SL(2) action on (P^1)^n.

Relies on geometry.py (same package) for wall generation and LP constraint
construction.
"""

import json
import logging
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from scipy.optimize import linprog
from tqdm import tqdm

from geometry import generate_walls, build_lp_constraints, get_symmetric_point

logger = logging.getLogger("vgit")

_LOG_INTERVAL  = 500
_CKPT_INTERVAL = 1000


# ---------------------------------------------------------------------------
# Worker-process globals (set once per worker via _init_worker)
# ---------------------------------------------------------------------------

_worker_n: Optional[int] = None
_worker_walls: Optional[list] = None


def _init_worker(n: int, walls: list) -> None:
    """Initialise per-process globals so walls are not re-pickled per task."""
    global _worker_n, _worker_walls
    _worker_n = n
    _worker_walls = walls


def _check_candidate(candidate: tuple) -> tuple:
    """Worker task: test feasibility of one candidate chamber.

    Returns
    -------
    tuple
        (candidate, is_feasible_bool, elapsed_seconds)
    """
    t0 = time.perf_counter()
    feasible = is_feasible(_worker_n, _worker_walls, candidate)
    return candidate, feasible, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# StateStore
# ---------------------------------------------------------------------------

class StateStore:
    """Persist and restore BFS state (visited, edges, queue) as JSON.

    Writes are atomic: data goes to a .tmp file first, then replaced, so an
    interrupted save never corrupts the checkpoint.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def exists(self) -> bool:
        return self.path.exists()

    def save(self, visited: set, edges: set, queue: deque) -> None:
        """Serialise BFS state to JSON."""
        def _edge_to_list(e):
            a, b = tuple(e)
            return sorted([list(a), list(b)])

        data = {
            "visited": [list(t) for t in visited],
            "edges":   [_edge_to_list(e) for e in edges],
            "queue":   [list(t) for t in queue],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(data, f)
        tmp.replace(self.path)

    def load(self) -> tuple[set, set, deque]:
        """Deserialise BFS state from JSON.

        Returns
        -------
        tuple
            (visited: set[tuple], edges: set[frozenset], queue: deque[tuple])
        """
        with open(self.path) as f:
            data = json.load(f)
        visited = {tuple(t) for t in data["visited"]}
        edges   = {frozenset(tuple(t) for t in pair) for pair in data["edges"]}
        queue   = deque(tuple(t) for t in data["queue"])
        return visited, edges, queue


# ---------------------------------------------------------------------------
# determine_chamber
# ---------------------------------------------------------------------------

def determine_chamber(n: int, walls: list, point: list) -> tuple:
    """Determine which chamber a point belongs to.

    For each wall I in *walls*, compute sum_{i in I} point[i] and compare to
    0.5:
      - If sum > 0.5  → sign = +1
      - If sum < 0.5  → sign = -1
      - If sum == 0.5 → raise ValueError (point is on a wall)

    Parameters
    ----------
    n : int
        Number of weights.
    walls : list[frozenset]
        Ordered list of wall subsets as returned by generate_walls(n).
    point : list[float]
        Weight vector of length n, satisfying sum(point) == 1 and each
        component in (0, 0.5).

    Returns
    -------
    tuple
        Tuple of +1 / -1 values, one per wall.

    Raises
    ------
    ValueError
        If the point lies exactly on any wall (wall sum equals 0.5).
    """
    signs = []
    for wall in walls:
        wall_sum = sum(point[i] for i in wall)
        if abs(wall_sum - 0.5) < 1e-14:
            raise ValueError(
                f"Point lies exactly on wall {sorted(wall)}: "
                f"sum = {wall_sum}. The point is not in the interior of any "
                f"chamber."
            )
        signs.append(1 if wall_sum > 0.5 else -1)
    return tuple(signs)


# ---------------------------------------------------------------------------
# is_feasible
# ---------------------------------------------------------------------------

def is_feasible(n: int, walls: list, chamber_tuple: tuple) -> bool:
    """Check whether a chamber sign vector corresponds to a non-empty chamber.

    Uses a Phase 1 slack-maximization LP via scipy.optimize.linprog (HiGHS).
    The state vector is x = [w_0, ..., w_{n-1}, s]; we minimize -s (maximize s).

    A chamber has a non-empty interior iff the solver succeeds AND the
    optimized slack s > 1e-7.  Checking s > 0 strictly (with solver-safe
    threshold) prevents degenerate boundary-only solutions from being counted
    as valid chambers.

    Parameters
    ----------
    n : int
        Number of weights.
    walls : list[frozenset]
        Ordered list of wall subsets as returned by generate_walls(n).
    chamber_tuple : tuple
        Tuple of +1 / -1 values, one per entry in *walls*.

    Returns
    -------
    bool
        True if the chamber interior is non-empty, False otherwise.
    """
    constraints = build_lp_constraints(n, walls, chamber_tuple)
    result = linprog(
        constraints["c"],
        A_ub=constraints["A_ub"],
        b_ub=constraints["b_ub"],
        A_eq=constraints["A_eq"],
        b_eq=constraints["b_eq"],
        bounds=constraints["bounds"],
        method="highs",
    )
    if result.status != 0:
        return False
    # result.x[-1] is the optimized slack s; chamber is non-empty iff s > 1e-7
    return result.x[-1] > 1e-7


# ---------------------------------------------------------------------------
# _starting_chamber
# ---------------------------------------------------------------------------

def _starting_chamber(n: int, walls: list) -> tuple:
    """Compute a feasible starting chamber for the BFS.

    Uses an arithmetic-sequence interior point w_i = (i+1) / (n*(n+1)/2).
    This point is guaranteed to lie strictly inside the G-ample cone and is
    generically off all walls. If it happens to land on a wall (possible when
    n ≡ 0 or 3 mod 4), small alternating perturbations are tried.

    Returns
    -------
    tuple
        A feasible sign vector suitable for seeding BFS.
    """
    total = n * (n + 1) / 2
    point = [(i + 1) / total for i in range(n)]

    candidates = [point]
    for delta in [1e-3, 2e-3, 5e-3, 1e-2]:
        perturbed = [(i + 1 + delta * ((-1) ** i)) / total for i in range(n)]
        s = sum(perturbed)
        candidates.append([w / s for w in perturbed])

    for pt in candidates:
        try:
            return determine_chamber(n, walls, pt)
        except ValueError:
            continue

    raise RuntimeError(
        f"Could not find a feasible starting chamber for n={n}. "
        "This is unexpected; please check the wall definitions."
    )


# ---------------------------------------------------------------------------
# find_all_chambers  (serial, used by tests and quick checks)
# ---------------------------------------------------------------------------

def find_all_chambers(n: int) -> set:
    """Discover all non-empty chambers via serial BFS on the chamber graph.

    Parameters
    ----------
    n : int
        Number of points (>= 4 for non-trivial chamber structure).

    Returns
    -------
    set[tuple]
        Set of all feasible chamber sign vectors.
    """
    walls = generate_walls(n)
    num_walls = len(walls)

    starting_tuple = _starting_chamber(n, walls)

    visited = {starting_tuple}
    queue = deque([starting_tuple])

    with tqdm(desc="Discovering Chambers", unit="chamber", dynamic_ncols=True) as pbar:
        while queue:
            current = queue.popleft()
            current_list = list(current)
            for j in range(num_walls):
                flipped = current_list[:]
                flipped[j] = -current_list[j]
                candidate = tuple(flipped)
                if candidate not in visited:
                    if is_feasible(n, walls, candidate):
                        visited.add(candidate)
                        queue.append(candidate)
            pbar.update(1)
            pbar.set_postfix(found=len(visited), queued=len(queue))

    return visited


# ---------------------------------------------------------------------------
# find_all_chambers_with_adjacency  (parallel, checkpointed, logged)
# ---------------------------------------------------------------------------

def find_all_chambers_with_adjacency(
    n: int,
    store: Optional[StateStore] = None,
    initial_visited: Optional[set] = None,
    initial_edges: Optional[set] = None,
    initial_queue: Optional[deque] = None,
) -> tuple[set, set]:
    """Discover all non-empty chambers and adjacency edges via BFS.

    Neighbour feasibility checks for each chamber are parallelised across
    available CPU cores via ProcessPoolExecutor.  State is checkpointed to
    *store* every _CKPT_INTERVAL newly discovered chambers, and progress is
    logged every _LOG_INTERVAL chambers.

    Parameters
    ----------
    n : int
        Number of points (>= 4 for non-trivial chamber structure).
    store : StateStore | None
        If provided, checkpoint BFS state every _CKPT_INTERVAL chambers.
    initial_visited : set | None
        Pre-loaded visited set for resuming a previous run.
    initial_edges : set | None
        Pre-loaded edge set for resuming a previous run.
    initial_queue : deque | None
        Pre-loaded BFS queue for resuming a previous run.

    Returns
    -------
    tuple[set[tuple], set[frozenset]]
        (chambers, edges) — all feasible chamber sign vectors and their
        adjacency pairs.
    """
    walls = generate_walls(n)
    num_walls = len(walls)
    logger.info(f"BFS starting: n={n}, {num_walls} walls.")

    if initial_visited is not None:
        visited = initial_visited
        edges   = initial_edges if initial_edges is not None else set()
        queue   = initial_queue if initial_queue is not None else deque(initial_visited)
        logger.info(f"Resuming from checkpoint: {len(visited)} chambers already found.")
    else:
        starting_tuple = _starting_chamber(n, walls)
        visited = {starting_tuple}
        edges   = set()
        queue   = deque([starting_tuple])

    initial_count = len(visited)
    next_log  = (initial_count // _LOG_INTERVAL  + 1) * _LOG_INTERVAL
    next_ckpt = (initial_count // _CKPT_INTERVAL + 1) * _CKPT_INTERVAL

    total_lp_calls = 0
    total_lp_time  = 0.0

    with ProcessPoolExecutor(
        initializer=_init_worker, initargs=(n, walls)
    ) as executor:
        with tqdm(
            desc="Discovering Chambers",
            unit="chamber",
            dynamic_ncols=True,
            initial=initial_count,
        ) as pbar:
            while queue:
                current      = queue.popleft()
                current_list = list(current)

                # Partition neighbours: already-visited (record edge) vs unvisited
                unvisited = []
                for j in range(num_walls):
                    flipped = current_list[:]
                    flipped[j] = -flipped[j]
                    candidate = tuple(flipped)
                    if candidate in visited:
                        if candidate != current:
                            edges.add(frozenset({current, candidate}))
                    else:
                        unvisited.append(candidate)

                # Parallel feasibility checks for unvisited neighbours
                if unvisited:
                    futures = {
                        executor.submit(_check_candidate, c): c
                        for c in unvisited
                    }
                    for future in as_completed(futures):
                        candidate, feasible, elapsed = future.result()
                        total_lp_time  += elapsed
                        total_lp_calls += 1
                        if feasible:
                            visited.add(candidate)
                            queue.append(candidate)
                            edges.add(frozenset({current, candidate}))

                pbar.update(1)
                pbar.set_postfix(found=len(visited), queued=len(queue))

                # Log every _LOG_INTERVAL chambers
                while len(visited) >= next_log:
                    avg_ms = (
                        total_lp_time / total_lp_calls * 1000
                        if total_lp_calls > 0 else 0.0
                    )
                    logger.info(
                        f"Chambers discovered: {next_log:,}, "
                        f"avg LP solve: {avg_ms:.2f}ms"
                    )
                    next_log += _LOG_INTERVAL

                # Checkpoint every _CKPT_INTERVAL chambers
                while store is not None and len(visited) >= next_ckpt:
                    store.save(visited, edges, queue)
                    logger.info(
                        f"Checkpoint saved at {next_ckpt:,} chambers "
                        f"→ {store.path}"
                    )
                    next_ckpt += _CKPT_INTERVAL

    avg_ms = total_lp_time / total_lp_calls * 1000 if total_lp_calls > 0 else 0.0
    logger.info(
        f"BFS complete: {len(visited):,} chambers, {len(edges):,} edges. "
        f"LP solves: {total_lp_calls:,}, avg: {avg_ms:.2f}ms"
    )
    return visited, edges


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    n = 5
    chambers = find_all_chambers(n)
    print(f"n={n}: {len(chambers)} chamber(s) found.")
    for ch in sorted(chambers)[:5]:
        print(" ", ch)

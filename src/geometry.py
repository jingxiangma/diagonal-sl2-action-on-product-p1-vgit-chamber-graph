"""
geometry.py — Core geometric primitives for the VGIT chamber structure of
the diagonal SL(2) action on (P^1)^n.

Mathematical conventions (from CLAUDE.md):
  - G-Ample Cone:  sum(w_i) = 1  AND  0 < w_i < 0.5  for all i.
  - Internal Walls: subsets I of {0,...,n-1} with sum_{i in I} w_i = 0.5,
    where 2 <= |I| <= floor(n/2).
  - Single-element subsets (w_i = 0.5) are outer boundaries, NOT internal walls.
"""

from itertools import combinations
import math


# ---------------------------------------------------------------------------
# generate_walls
# ---------------------------------------------------------------------------

def generate_walls(n: int) -> list:
    """Return a deterministically sorted list of internal wall subsets.

    Each wall is a frozenset of 0-based indices I ⊆ {0, ..., n-1} such that
    the hyperplane  sum_{i in I} w_i = 0.5  is an internal wall of the
    G-ample cone.  Only subsets of size 2 <= |I| <= floor(n/2) are included.

    Sort order: ascending by subset size, then lexicographically by the
    sorted tuple of elements within each size class.

    Parameters
    ----------
    n : int
        Number of points (>= 4 for non-trivial chamber structure).

    Returns
    -------
    list[frozenset]
        Sorted list of wall subsets.
    """
    max_size = math.floor(n / 2)
    walls = []
    for size in range(2, max_size + 1):
        for combo in combinations(range(n), size):
            if size == n / 2:
                # I and its complement define the same hyperplane (sum_I w_i = 0.5
                # iff sum_{I^c} w_i = 0.5 because sum(w_i) = 1).  Keep only the
                # representative that contains index 0 to avoid duplicates.
                if 0 not in combo:
                    continue
            walls.append(frozenset(combo))
    return walls


# ---------------------------------------------------------------------------
# build_lp_constraints
# ---------------------------------------------------------------------------

def build_lp_constraints(n: int, walls: list, chamber_tuple: tuple) -> dict:
    """Build scipy.optimize.linprog-compatible constraint matrices for a chamber.

    Uses a Phase 1 slack-maximization formulation.  The state vector is
    x = [w_0, ..., w_{n-1}, s] where s is a slack variable to be maximized.
    linprog minimizes, so the objective is c = [0, ..., 0, -1].

    A chamber has a non-empty interior iff the optimized s > 0 (the caller
    checks s > 1e-7 to account for solver tolerance).

    Wall sign constraints (one per wall):
      +1  →  -(sum_{i in I} w_i) + s <= -0.5
      -1  →   (sum_{i in I} w_i) + s <=  0.5

    Base cone constraints (one per weight):
      w_i > 0   encoded as  -w_i + s <= 0
      w_i < 0.5 encoded as   w_i + s <= 0.5

    Parameters
    ----------
    n : int
        Number of weights.
    walls : list[frozenset]
        Ordered list of walls as returned by generate_walls(n).
    chamber_tuple : tuple
        Tuple of +1 / -1 values, one per entry in *walls*.

    Returns
    -------
    dict with keys:
        "c"     : list[float]        — objective (minimize -s)
        "A_ub"  : list[list[float]]  — inequality coefficient matrix
        "b_ub"  : list[float]        — RHS of inequality constraints
        "A_eq"  : list[list[float]]  — equality coefficient matrix
        "b_eq"  : list[float]        — RHS of equality constraint
        "bounds": list[tuple]        — per-variable (lower, upper) bounds
    """
    if len(chamber_tuple) != len(walls):
        raise ValueError(
            f"chamber_tuple length ({len(chamber_tuple)}) must match "
            f"number of walls ({len(walls)})."
        )

    # State vector: [w_0, ..., w_{n-1}, s]
    # Objective: minimize -s  (i.e., maximize s)
    c = [0.0] * n + [-1.0]

    A_ub = []
    b_ub = []

    # Wall sign constraints
    for wall, sign in zip(walls, chamber_tuple):
        row = [0.0] * (n + 1)  # +1 for s
        if sign == 1:
            # -(sum_{i in I} w_i) + s <= -0.5
            for idx in wall:
                row[idx] = -1.0
            row[n] = 1.0  # coefficient of s
            A_ub.append(row)
            b_ub.append(-0.5)
        else:
            # (sum_{i in I} w_i) + s <= 0.5
            for idx in wall:
                row[idx] = 1.0
            row[n] = 1.0  # coefficient of s
            A_ub.append(row)
            b_ub.append(0.5)

    # Base cone constraints: w_i > 0  →  -w_i + s <= 0
    for i in range(n):
        row = [0.0] * (n + 1)
        row[i] = -1.0
        row[n] = 1.0
        A_ub.append(row)
        b_ub.append(0.0)

    # Base cone constraints: w_i < 0.5  →  w_i + s <= 0.5
    for i in range(n):
        row = [0.0] * (n + 1)
        row[i] = 1.0
        row[n] = 1.0
        A_ub.append(row)
        b_ub.append(0.5)

    # Equality constraint: sum(w_i) = 1  (s is not included)
    A_eq = [[1.0] * n + [0.0]]
    b_eq = [1.0]

    # Bounds: w_i >= 0 (no upper bound), s >= 0
    bounds = [(0.0, None)] * n + [(0.0, None)]

    return {
        "c": c,
        "A_ub": A_ub,
        "b_ub": b_ub,
        "A_eq": A_eq,
        "b_eq": b_eq,
        "bounds": bounds,
    }


# ---------------------------------------------------------------------------
# get_symmetric_point
# ---------------------------------------------------------------------------

def get_symmetric_point(n: int) -> list:
    """Return the symmetric point [1/n, 1/n, ..., 1/n].

    This is the centroid of the G-ample cone simplex. It can lie on internal
    walls for some n, so callers that need a chamber interior should use the
    deterministic starting chamber in search.py instead.

    Parameters
    ----------
    n : int
        Number of weights.

    Returns
    -------
    list[float]
        A list of n equal weights summing to 1.
    """
    return [1.0 / n] * n


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    for n in (5, 6):
        walls = generate_walls(n)
        print(f"n={n}: {len(walls)} internal wall(s)")
        for w in walls:
            print(f"  {sorted(w)}")

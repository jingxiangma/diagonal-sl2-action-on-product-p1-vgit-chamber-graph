"""
tests.py — Unit tests for the VGIT chamber structure generator.

Run with:
  python src/tests.py
  python -m pytest src/tests.py -v
"""

import unittest
import subprocess
import sys
from pathlib import Path

from scipy.optimize import linprog

from geometry import generate_walls, build_lp_constraints
from search import determine_chamber, find_all_chambers, is_feasible


class TestWallGeneration(unittest.TestCase):
    """Tests for geometry.generate_walls."""

    def test_n6_wall_count(self):
        """n=6 must have exactly 25 internal walls (15 size-2 + 10 size-3).

        Size-3 walls come in complementary pairs that define the same
        hyperplane; only one representative per pair is kept.
        """
        walls = generate_walls(6)
        self.assertEqual(len(walls), 25)

    def test_n5_wall_count(self):
        """n=5 must have exactly 10 internal walls (all size-2 subsets of 5 elements)."""
        walls = generate_walls(5)
        self.assertEqual(len(walls), 10)

    def test_walls_are_frozensets(self):
        """Every wall must be a frozenset for hashability."""
        for wall in generate_walls(5):
            self.assertIsInstance(wall, frozenset)

    def test_no_singleton_walls(self):
        """Single-element subsets are outer boundaries, not internal walls."""
        for n in (4, 5, 6, 7, 8):
            for wall in generate_walls(n):
                self.assertGreater(len(wall), 1, f"Singleton wall found for n={n}: {wall}")


class TestSlackMaximization(unittest.TestCase):
    """Tests for the Phase 1 slack-maximization LP in geometry.build_lp_constraints."""

    def test_slack_positive_for_symmetric_interior_point(self):
        """The symmetric point [1/n, ...] is strictly interior for n=5.

        The LP must return status=0 and the optimised slack s > 1e-7.
        """
        n = 5
        walls = generate_walls(n)
        point = [1.0 / n] * n
        chamber = determine_chamber(n, walls, point)
        constraints = build_lp_constraints(n, walls, chamber)

        result = linprog(
            constraints["c"],
            A_ub=constraints["A_ub"],
            b_ub=constraints["b_ub"],
            A_eq=constraints["A_eq"],
            b_eq=constraints["b_eq"],
            bounds=constraints["bounds"],
            method="highs",
        )

        self.assertEqual(result.status, 0, "LP should be feasible for an interior point.")
        self.assertGreater(
            result.x[-1], 1e-7,
            f"Slack s = {result.x[-1]:.2e} should be > 1e-7 for an interior point.",
        )

    def test_is_feasible_true_for_interior_chamber(self):
        """is_feasible returns True for the chamber containing the symmetric point."""
        n = 5
        walls = generate_walls(n)
        point = [1.0 / n] * n
        chamber = determine_chamber(n, walls, point)
        self.assertTrue(is_feasible(n, walls, chamber))

    def test_is_feasible_false_for_contradictory_signs(self):
        """A sign vector requiring w_I > 0.5 and w_I + w_j < 0.5 is infeasible.

        For n=5, walls[0] = {0,1}.  Requiring sign +1 for {0,1} means
        w_0 + w_1 > 0.5.  Simultaneously requiring sign -1 for all other
        walls including {0,1,2,...} creates a contradiction that the LP
        must detect.

        We construct a provably infeasible vector by taking the feasible
        starting chamber and flipping a sign that puts two constraints in
        direct contradiction.
        """
        n = 5
        walls = generate_walls(n)
        # All-negative is infeasible for n=5: requires every pair sum < 0.5,
        # but with sum(w)=1 and n=5 weights the average pair sum is 2/5 < 0.5,
        # so in principle most pairs can be < 0.5.  Use a known contradiction:
        # demand sign(walls[0]) = +1 AND sign(walls[1]) = +1 where walls[0]
        # and walls[1] together with the sum constraint force a third wall
        # to be violated.  The simplest provably empty chamber is all +1:
        # every pair sum > 0.5 is impossible when sum(w) = 1 and n >= 3.
        all_plus = tuple(1 for _ in walls)
        self.assertFalse(is_feasible(n, walls, all_plus))


class TestChamberCount(unittest.TestCase):
    """End-to-end regression test for chamber enumeration."""

    def test_n5_chamber_count(self):
        """n=5 must yield exactly 76 chambers (known mathematical result)."""
        chambers = find_all_chambers(5)
        self.assertEqual(len(chambers), 76)


class TestCliValidation(unittest.TestCase):
    """Tests for user-facing CLI validation."""

    def test_rejects_n_below_four(self):
        """The CLI should reject values with no non-trivial chamber structure."""
        project_root = Path(__file__).resolve().parent.parent
        result = subprocess.run(
            [sys.executable, "src/main.py", "--n", "3"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--n must be at least 4", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)

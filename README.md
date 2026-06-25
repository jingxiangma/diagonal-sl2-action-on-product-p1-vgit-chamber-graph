# VGIT Chamber Graph Generator

A Python tool for enumerating VGIT chambers and wall-crossings for the diagonal
$\mathrm{SL}(2)$ action on $(\mathbb{P}^1)^n$.

The program builds the chamber adjacency graph of the G-ample cone, verifies
candidate chambers with linear programming, and exports the graph as PNG and
GraphML for visualization and further analysis.

## Overview

The G-ample cone for $n$ weighted points on $\mathbb{P}^1$ decomposes into finitely many open chambers, separated by *walls* where the GIT quotient changes. This tool:

- Enumerates every chamber via a parallel breadth-first search in weight space.
- Records adjacency (wall-crossings) between chambers as a graph.
- Exports the graph (`.graphml`, `.png`) for downstream analysis in tools such as Gephi.

Validated chamber counts:

| n | Chambers |
|---|----------|
| 5 | 76 |
| 6 | 1,678 |

Values $n \ge 7$ can be substantially more expensive because the number of
wall signatures grows exponentially.

## Mathematical Setting

### Normalized G-ample region

Linearizations are represented by positive weights
$w = (w_1, \dots, w_n)$, up to positive scaling. We fix that scaling by
normalizing

$$\sum_{i=1}^{n} w_i = 1.$$

In this normalized slice, the G-ample region — the linearizations with
non-empty semistable locus — is

$$w_i > 0, \qquad w_i \le \tfrac{1}{2}.$$

The chamber search is restricted to its interior,

$$w_i > 0, \qquad w_i < \tfrac{1}{2},$$

where stable configurations can occur.

### Internal walls

Inside this normalized region, VGIT walls are given by subset-sum equalities

$$\sum_{i \in I} w_i = \tfrac{1}{2}, \qquad 2 \le |I| \le \lfloor n/2 \rfloor.$$

The equations $w_i = \tfrac{1}{2}$ define boundary faces of the G-ample
region and are excluded from the list of internal walls. Semistable
configurations may still exist on these faces, but the stable locus is empty.

### Slack maximization

To test whether a sign vector represents a chamber with non-empty interior, the
code solves a linear program that maximizes a slack variable $s$. Because linear
programming solvers handle non-strict inequalities, strictness is enforced by
accepting only solutions with optimal slack $s > 10^{-7}$.

For a sign vector $\sigma$, the feasibility problem is:

$$ \begin{aligned} \text{Maximize } & s \\ \text{subject to } & \sigma_j \cdot \left(\sum_{i \in I_j} w_i - 0.5\right) \ge s, \quad \forall j \\ & \sum_{i=0}^{n-1} w_i = 1 \\ & w_i \ge s, \quad \forall i \\ & w_i + s \le 0.5, \quad \forall i \end{aligned} $$ 

The final two constraints keep the solution strictly inside the normalized
G-ample region. In particular, the boundary faces $w_i = 0.5$ are not treated
as internal wall-crossings.

### Graph data

The exported graph uses subsets and sign vectors to encode chambers and
wall-crossings.

**Walls.** An internal wall is a subset
$I \subset \{0, \dots, n-1\}$ satisfying
$2 \le |I| \le \lfloor n/2 \rfloor$ and
$\sum_{i \in I} w_i = 0.5$. In code, walls are stored as `frozenset`
instances. Since $I$ and its complement define the same hyperplane when
$\sum_i w_i = 1$, subsets of size exactly $n/2$ are deduplicated by keeping the
representative that contains index `0`.

**Chambers.** A chamber is represented by a signature: a tuple of signs
$(\pm 1)$, one for each internal wall. For the wall $I_k$, the sign is `-1`
when $\sum_{i \in I_k} w_i < 0.5$ and `+1` when
$\sum_{i \in I_k} w_i > 0.5$. In GraphML exports, this tuple is stored as the
node `signature` attribute.

**Wall-crossings.** Two chambers are connected by an undirected edge when their
signatures differ in exactly one position and both signatures are feasible.
Geometrically, the two chamber closures share a facet along that wall.

## Quick Start

These commands assume Linux, macOS, or Windows Subsystem for Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest src/tests.py -q
python3 src/main.py --n 5
```

The `n=5` run is the recommended smoke test. It should discover **76 chambers** and write a PNG plus GraphML file under `outputs/`.

## Environment

This project is intended to run on Linux, macOS, and Windows with Python 3.9+.
It uses pure Python project code plus standard scientific Python packages
(`scipy`, `networkx`, `matplotlib`, `tqdm`, `pytest`) and does not depend on
OS-specific shell scripts at runtime.

The repository has been developed on Linux. Before publishing a release, verify
the smoke test below on each target operating system, especially Windows, where
Python is commonly invoked as `python` rather than `python3`.

Install a supported Python version first:

- Linux: use your distribution package manager, `pyenv`, or Conda.
- macOS: use Homebrew, `pyenv`, or Conda.
- Windows: use the installer from python.org, Conda, or Windows Subsystem for Linux.

## Installation

Create and activate a virtual environment, then install the dependencies.

Linux, macOS, or Windows Subsystem for Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Dependencies: `scipy`, `networkx`, `matplotlib`, `tqdm`, and `pytest` for the regression suite.

## Platform Smoke Test

Run this once after installation on each supported operating system. The test
suite should pass, and the `n=5` run should report **76 chambers** and produce
`outputs/chamber_graph_n5.png` plus `outputs/chamber_graph_n5.graphml`.

Linux, macOS, or Windows Subsystem for Linux:

```bash
python3 -m pytest src/tests.py -q
python3 src/main.py --n 5
```

Windows PowerShell:

```powershell
python -m pytest src/tests.py -q
python src/main.py --n 5
```

## Usage

All operations are driven through `src/main.py`:

```bash
# Enumerate chambers for n = 5 (76 chambers)
python3 src/main.py --n 5

# Enumerate chambers for n = 6 (1,678 chambers)
python3 src/main.py --n 6

# Run both sequentially
python3 src/main.py --all

# Resume an interrupted n = 7 run from the latest checkpoint
python3 src/main.py --n 7 --resume
```

Outputs (logs, checkpoints, graph files) are written to `outputs/`.

On Windows PowerShell, use `python` in place of `python3` in the commands above.

## Output Policy

The repository includes small `n=5` sample outputs so users can inspect the exported formats immediately:

- `outputs/chamber_graph_n5.png`
- `outputs/chamber_graph_n5.graphml`

Runtime logs, checkpoints, and heavier generated graph/image outputs are ignored by Git. Regenerate them locally with `src/main.py` when needed.

## Architecture

The pipeline separates the mathematical model, chamber search, graph
construction, and export steps.

**Geometry** (`src/geometry.py`)
- Generates the internal wall list.
- Builds the slack-maximization LP constraints passed to `scipy.optimize.linprog`.

**Search** (`src/search.py`)
- Uses `ProcessPoolExecutor` to check neighbor candidates across all CPU cores.
- Wall data is sent to each worker once at init to minimize IPC overhead.

**Checkpointing** (`src/search.py`)
- Saves state every 1,000 discovered chambers.
- Uses atomic writes through a temporary file followed by rename.
- Persists the `visited` set, `edges` list, and BFS `queue`.

**Graph and export** (`src/graph.py`, `src/visualize.py`)
- Builds a NetworkX adjacency graph.
- Exports PNG and GraphML files under `outputs/`.

## Visualization

Export a `.graphml` file and open it in [Gephi](https://gephi.org/) for interactive exploration.

**1. Layout — ForceAtlas 2**
- Scaling: `50.0` ($n=6$) or `100.0` ($n=7$)
- Gravity: `5.0`
- Enable *Prevent Overlap*
- Run until the graph layout stabilizes.

**2. Community detection**
- Run *Modularity* in the Statistics panel.
- *Appearance → Nodes → Partition → Modularity Class* to color by community — these correspond to stability strata and symmetry orbits.

**3. Analysis**
- *Node size*: rank by **Degree**. The most connected chambers are the most balanced GIT quotients.
- *Labels*: use the `signature` attribute to inspect wall-crossings at each node.

## Project Structure

```
src/
  main.py         # CLI entry point
  geometry.py     # LP setup and slack maximization
  search.py       # Parallel BFS and checkpoint management
  graph.py        # NetworkX graph construction
  visualize.py    # PNG and GraphML export
  tests.py        # Mathematical regression suite
outputs/          # Logs, checkpoints, and generated graphs
requirements.txt
```

## Testing

Run the regression suite before any major computation to verify the mathematical invariants:

```bash
python3 -m pytest src/tests.py -q
```

On Windows PowerShell, use `python -m pytest src/tests.py -q`.

The current test suite checks wall generation, LP feasibility behavior, the
known $n=5$ chamber count, and CLI validation.

## License

This project is licensed under the Apache License 2.0. See `LICENSE`.

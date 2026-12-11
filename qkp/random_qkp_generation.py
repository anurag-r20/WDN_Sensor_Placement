"""Random quadratic knapsack (QKP) instances with general integer weights.

The sensor-placement instances from ``qkp/qkp_generation.py`` and
``qkp/synthetic_wdn_generation.py`` all have unit weights, so their
constraint only counts items. The instances here have integer weights, drawn
with the generator of Gallo, Hammer and Simeone (1980) that most of the QKP
literature uses (the Billionnet and Soutif instances, for example).

For ``n`` items and a density of ``d`` percent, each profit ``p_ij`` with
``i <= j`` is nonzero with probability ``d / 100``, and a nonzero profit is a
uniform integer in [1, 100]. Each weight is a uniform integer in [1, 50], and
the capacity ``c`` is a uniform integer in [50, sum of weights]. The problem is

    max  sum_i p_ii x_i + sum_(i<j) p_ij x_i x_j
    s.t. sum_i w_i x_i <= c,   x in {0, 1}^n.

Every profit is nonnegative, so the constraint binds unless every item fits.
How tight it is varies a lot, because the capacity is drawn uniformly.

Run ``python -m qkp.random_qkp_generation --solve`` to rewrite the instances
in ``qkp/instances``. ``--solve`` records Gurobi-proven optima and needs
``gurobipy``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from qkp.qkp_generation import qkp_objective, solve_qkp_with_gurobi

DEFAULT_SIZES = (10, 20, 30, 40, 50)
DEFAULT_DENSITIES = (25, 50, 75, 100)
DEFAULT_SEEDS = (0, 1, 2)

QkpSolver = Callable[[dict[str, Any]], list[int]]


def random_qkp_instance(num_items: int, density: int, seed: int) -> dict[str, Any]:
    """Draw a QKP instance with the generator of Gallo, Hammer and Simeone (1980).

    Args:
        num_items: Number of items, at least 1.
        density: Chance in percent, from 1 to 100, that a profit is nonzero.
        seed: Seed for the random generator. The same arguments always give the
            same instance.

    Returns:
        A JSON-serializable QKP instance to maximize. Its ``generator`` entry
        holds the arguments that rebuild it.

    Raises:
        ValueError: If ``num_items`` or ``density`` is out of range.
    """
    if num_items < 1 or not 1 <= density <= 100:
        raise ValueError(
            f"Need num_items >= 1 and 1 <= density <= 100, got {num_items} and {density}"
        )

    rng = np.random.default_rng(seed)
    upper = np.triu(rng.random((num_items, num_items)) < density / 100)
    profits = np.where(upper, rng.integers(1, 101, (num_items, num_items)), 0)
    weights = [int(w) for w in rng.integers(1, 51, num_items)]
    capacity = int(rng.integers(min(50, sum(weights)), sum(weights) + 1))
    quadratic = [
        {"items": [i, j], "value": int(profits[i, j])}
        for i in range(num_items)
        for j in range(i + 1, num_items)
        if profits[i, j]
    ]

    return {
        "Description": (
            f"Random quadratic knapsack instance with {num_items} items and {density}% "
            "profit density, from the generator of Gallo, Hammer and Simeone (1980). "
            "Maximize sum_i p_ii x_i + sum_(i<j) p_ij x_i x_j subject to "
            f"sum_i w_i x_i <= {capacity}, with integer profits in [1, 100] and "
            "weights in [1, 50]."
        ),
        "family": "random_qkp",
        "sense": "maximize",
        "values": [int(profits[i, i]) for i in range(num_items)],
        "quadratic_values": quadratic,
        "constant": 0,
        "weights": weights,
        "capacity": capacity,
        "num_items": num_items,
        "generator": {
            "module": "qkp.random_qkp_generation",
            "num_items": num_items,
            "density": density,
            "seed": seed,
        },
    }


def write_random_instances(
    sizes: Iterable[int],
    densities: Iterable[int],
    seeds: Iterable[int],
    out_dir: Path,
    solver: QkpSolver | None = None,
) -> list[Path]:
    """Write one random QKP instance per size, density and seed.

    Args:
        sizes: Item counts.
        densities: Profit densities in percent.
        seeds: Seeds.
        out_dir: Folder to write the ``.json`` instances to.
        solver: Function returning the chosen items of an optimal solution.
            When given, each instance records ``optimal_objective`` and
            ``optimal_solution``.

    Returns:
        Paths of the written files.
    """
    paths = []
    for seed in seeds:
        for n in sizes:
            for density in densities:
                instance = random_qkp_instance(n, density, seed)
                if solver is not None:
                    solution = solver(instance)
                    instance["optimal_objective"] = qkp_objective(instance, solution)
                    instance["optimal_solution"] = solution
                path = out_dir / f"random_qkp_{n:03d}items_{density}pct_seed{seed}.json"
                path.write_text(json.dumps(instance, indent=2) + "\n", encoding="utf-8")
                paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    """Write random QKP instances from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    parser.add_argument("--densities", type=int, nargs="+", default=list(DEFAULT_DENSITIES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--out", type=Path, default=Path("qkp/instances"))
    parser.add_argument("--solve", action="store_true", help="record Gurobi-proven optima")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    solver = solve_qkp_with_gurobi if args.solve else None
    paths = write_random_instances(args.sizes, args.densities, args.seeds, args.out, solver)
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

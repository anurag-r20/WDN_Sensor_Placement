"""Synthetic water distribution networks (WDNs) for sensor-placement QKP instances.

The real networks in ``qkp/qkp_generation.py`` come in fixed sizes. This
module builds random networks of any size, with any number of seeds, that have
the same kind of topology and demand, then turns them into the same
sensor-placement QKP with ``wdn_qkp_instance``.

A network is built in three steps.

1. Junctions are drawn uniformly in the unit square.
2. Their Euclidean minimum spanning tree connects them, so every junction is
   reachable and the network is planar.
3. Random Delaunay edges close loops, ``loops_per_junction * n`` of them. A
   loop edge is only added between junctions of degree below ``max_degree``.

The defaults are set from the five networks converted by hand (Apulia,
Fossolo, ZJ, Modena and Kentucky). Their average degree is 2.3 to 3.1, and the default 0.3 loops per
junction gives about 2.6. Their largest degree is 4 or 5. Their demands are
skewed, with a coefficient of variation of 0.7 to 1.3, and up to a tenth of
their junctions have no demand. So demands here are lognormal with
``sigma = 0.9`` (a coefficient of variation of about 1.1), and 5% of junctions
get zero demand.

Run ``python -m qkp.synthetic_wdn_generation`` to write the instances in
``qkp/instances``. Like the real networks, each one gets two budgets.
One is the sensor count of the unbudgeted optimum, so it does not bind, and the
other is half of that, so it does. Finding that count needs ``gurobipy``.
``synthetic_wdn_instance`` needs no solver if you pick the budget yourself.
"""

from __future__ import annotations

import argparse
import inspect
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from scipy.spatial import Delaunay

from qkp.qkp_generation import qkp_objective, solve_qkp_with_gurobi, wdn_qkp_instance

DEFAULT_SIZES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
DEFAULT_SEEDS = (0, 1, 2, 3, 4)

# Credit written into every instance file, so it stays with a file copied on its own.
SYNTHETIC_SOURCE = (
    "Synthetic sensor-placement QKP instances by Anurag Ramesh, "
    "built with qkp/synthetic_wdn_generation.py."
)

QkpSolver = Callable[[dict[str, Any]], list[int]]


def _delaunay_graph(points: np.ndarray) -> nx.Graph:
    """Return the Delaunay triangulation of ``points``, with Euclidean edge lengths."""
    graph = nx.Graph()
    graph.add_nodes_from(range(len(points)))
    for simplex in Delaunay(points).simplices:
        for a, b in ((0, 1), (1, 2), (0, 2)):
            u, v = int(simplex[a]), int(simplex[b])
            graph.add_edge(u, v, length=float(np.linalg.norm(points[u] - points[v])))
    return graph


def synthetic_wdn_network(
    num_junctions: int,
    seed: int,
    loops_per_junction: float = 0.3,
    max_degree: int = 4,
    demand_sigma: float = 0.9,
    zero_demand_fraction: float = 0.05,
) -> tuple[nx.Graph, dict[str, float]]:
    """Build a random connected, planar WDN and its junction demands.

    Args:
        num_junctions: Number of junctions, at least 3.
        seed: Seed for the random generator. The same arguments always give the
            same network.
        loops_per_junction: Loop edges to add per junction on top of the
            spanning tree. Fewer are added if the degree cap or the
            triangulation runs out of edges.
        max_degree: Largest degree a loop edge may create. Spanning tree edges
            are not capped.
        demand_sigma: Shape of the lognormal demand distribution.
        zero_demand_fraction: Chance that a junction has no demand.

    Returns:
        The network, with junctions named ``J-1`` to ``J-n`` like the real
        networks, and the demand of each junction.

    Raises:
        ValueError: If an argument is out of range.
    """
    if num_junctions < 3:
        raise ValueError(f"num_junctions must be at least 3, got {num_junctions}")
    if loops_per_junction < 0 or not 0 <= zero_demand_fraction < 1:
        raise ValueError("loops_per_junction must be >= 0 and zero_demand_fraction in [0, 1)")

    rng = np.random.default_rng(seed)
    candidates = _delaunay_graph(rng.random((num_junctions, 2)))
    graph = nx.Graph()
    graph.add_nodes_from(range(num_junctions))
    graph.add_edges_from(nx.minimum_spanning_edges(candidates, weight="length", data=False))

    spare = sorted(tuple(sorted(e)) for e in candidates.edges if not graph.has_edge(*e))
    loops = round(loops_per_junction * num_junctions)
    for k in rng.permutation(len(spare)):
        if loops == 0:
            break
        u, v = spare[k]
        if graph.degree[u] < max_degree and graph.degree[v] < max_degree:
            graph.add_edge(u, v)
            loops -= 1

    demand = rng.lognormal(0.0, demand_sigma, num_junctions)
    demand[rng.random(num_junctions) < zero_demand_fraction] = 0.0
    names = {i: f"J-{i + 1}" for i in range(num_junctions)}
    return nx.relabel_nodes(graph, names), {names[i]: float(d) for i, d in enumerate(demand)}


def synthetic_wdn_instance(
    num_junctions: int,
    seed: int,
    capacity: int,
    **network_options: Any,
) -> dict[str, Any]:
    """Build the sensor-placement QKP instance of a synthetic WDN.

    Args:
        num_junctions: Number of junctions.
        seed: Seed passed to ``synthetic_wdn_network``.
        capacity: Sensor budget.
        **network_options: Other keyword arguments of ``synthetic_wdn_network``.

    Returns:
        A JSON-serializable QKP instance. Its ``generator`` entry holds every
        argument needed to rebuild the network.
    """
    graph, demand = synthetic_wdn_network(num_junctions, seed, **network_options)
    instance = wdn_qkp_instance(graph, demand, capacity, f"synthetic (seed {seed})")
    instance["source"] = SYNTHETIC_SOURCE
    instance["family"] = "synthetic_wdn_sensor_placement"
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(synthetic_wdn_network).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    instance["generator"] = {
        "module": "qkp.synthetic_wdn_generation",
        "num_junctions": num_junctions,
        "seed": seed,
        **defaults,
        **network_options,
    }
    return instance


def write_synthetic_instances(
    sizes: Iterable[int],
    seeds: Iterable[int],
    out_dir: Path,
    solver: QkpSolver = solve_qkp_with_gurobi,
) -> list[Path]:
    """Write two sensor-budget instances per synthetic network.

    One budget is the sensor count of the unbudgeted optimum, so it does not
    bind. The other is half of that, so it binds. A network whose unbudgeted
    optimum places a single sensor only gets the first.

    Args:
        sizes: Junction counts.
        seeds: Seeds. Every size is built with every seed.
        out_dir: Folder to write the ``.json`` instances to.
        solver: Function returning the chosen items of an optimal solution.

    Returns:
        Paths of the written files.

    Raises:
        ValueError: If a network's unbudgeted optimum places no sensor.
    """
    paths = []
    for seed in seeds:
        for n in sizes:
            unbudgeted = len(solver(synthetic_wdn_instance(n, seed, capacity=n)))
            if unbudgeted == 0:
                raise ValueError(f"The unbudgeted optimum of size {n}, seed {seed} is empty")
            for capacity in sorted({max(1, unbudgeted // 2), unbudgeted}):
                instance = synthetic_wdn_instance(n, seed, capacity)
                binds = "binds" if capacity < unbudgeted else "does not bind"
                instance["Description"] += (
                    " It was generated by qkp/synthetic_wdn_generation.py with the arguments"
                    f" in generator. The unbudgeted optimum places {unbudgeted} sensors, so"
                    f" this budget {binds}."
                )
                solution = solver(instance)
                instance["optimal_objective"] = qkp_objective(instance, solution)
                instance["optimal_solution"] = solution
                path = out_dir / f"synthetic_wdn_{n:03d}nodes_seed{seed}_{capacity}cap.json"
                path.write_text(json.dumps(instance, indent=2) + "\n", encoding="utf-8")
                paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    """Write synthetic WDN QKP instances from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--out", type=Path, default=Path("qkp/instances"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in write_synthetic_instances(args.sizes, args.seeds, args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

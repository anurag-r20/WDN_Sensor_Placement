"""Quadratic knapsack (QKP) instances from water distribution network (WDN) sensor placement.

Sensor placement on a WDN (Speziali et al., 2021) is a quadratic knapsack
problem. A sensor at junction ``i`` costs ``c_i``, and a pipe ``(i, j)`` with no
sensor at either end costs ``w_ij``, so with a budget of ``s`` sensors the
problem is

    min  sum_i c_i x_i + sum_(i,j) w_ij (1 - x_i)(1 - x_j)
    s.t. sum_i x_i <= s,   x in {0, 1}^n.

``c_i`` is the junction's demand divided by the largest demand, plus its degree
centrality divided by ``n - 1`` (so the degree term is ``deg_i / (n - 1)^2``).
``w_ij`` is the pipe's edge betweenness centrality. Both follow the
sensor-placement code in this repository, so the objective values match that
code.

Expanding the product gives the generic QKP form that every instance file
stores. The linear values are ``c_i - sum_j w_ij``, each pipe adds one
quadratic value ``w_ij``, the constant is ``sum w_ij``, every weight is 1 and
the capacity is ``s``.

Run ``python -m qkp.qkp_generation`` from the repository root to rewrite
``qkp/instances`` from ``Data/WDN_Data``. Add ``--solve`` to record
Gurobi-proven optima, which needs ``gurobipy``. Networks with more than
``COMMITTED_MAX_NODES`` nodes are skipped, and ``--max-nodes`` with a larger
value and another ``--out`` folder writes them too.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx

# Credit written into every instance file, so it stays with a file copied on its own.
WDN_SOURCE = "Sensor-placement QKP instances by Anurag Ramesh, built with qkp/qkp_generation.py."

# Networks with more nodes than this are left out of the committed instances,
# and ``--max-nodes`` writes them on demand.
COMMITTED_MAX_NODES = 1000

# Network name -> (data folder, file prefix, sensors in the unbudgeted optimum).
# Gurobi 13.0.2 gives these counts when each network is solved with no budget.
# Every network except Test is from the Water Distribution System Research
# Database (https://uknowledge.uky.edu/wdsrd/). Apulia, Fossolo, ZJ, Modena and
# Kentucky (KY 1) were converted by hand. The others were converted from their
# EPANET files with every junction, reservoir and tank as a node and every
# pipe, pump and valve as an edge, as ``read_epanet_network`` does.
WDN_NETWORKS: dict[str, tuple[str, str, int]] = {
    "Test": ("Test_WDN", "Test", 6),
    "Apulia": ("Apulia_WDN", "Apulia_WDN", 11),
    "Fossolo": ("Fossolo_WDN", "Fossolo_WDN", 15),
    "ZJ": ("ZJ_WDN", "ZJ_WDN", 15),
    "Modena": ("Modena_WDN", "Modena_WDN", 87),
    "Kentucky": ("Kentucky_WDN", "Kentucky_WDN", 153),
    "Fourteen_Pipe": ("Fourteen_Pipe_WDN", "Fourteen_Pipe_WDN", 2),
    "Modified_Nineteen_Pipe": ("Modified_Nineteen_Pipe_WDN", "Modified_Nineteen_Pipe_WDN", 7),
    "Nineteen_Pipe": ("Nineteen_Pipe_WDN", "Nineteen_Pipe_WDN", 7),
    "New_York_Tunnel": ("New_York_Tunnel_WDN", "New_York_Tunnel_WDN", 4),
    "Anytown": ("Anytown_WDN", "Anytown_WDN", 7),
    "Jilin": ("Jilin_WDN", "Jilin_WDN", 4),
    "VA1": ("VA1_WDN", "VA1_WDN", 10),
    "Hanoi": ("Hanoi_WDN", "Hanoi_WDN", 9),
    "EPANET_Net_2": ("EPANET_Net_2_WDN", "EPANET_Net_2_WDN", 13),
    "FOWM": ("FOWM_WDN", "FOWM_WDN", 22),
    "Pescara": ("Pescara_WDN", "Pescara_WDN", 25),
    "EPANET_Net_3": ("EPANET_Net_3_WDN", "EPANET_Net_3_WDN", 45),
    "CA1": ("CA1_WDN", "CA1_WDN", 48),
    "WA1": ("WA1_WDN", "WA1_WDN", 43),
    "Water_Sensor_Network_1": ("Water_Sensor_Network_1_WDN", "Water_Sensor_Network_1_WDN", 68),
    "PA2": ("PA2_WDN", "PA2_WDN", 84),
    "KY3": ("KY3_WDN", "KY3_WDN", 83),
    "KYV24": ("KYV24_WDN", "KYV24_WDN", 113),
    "KYV20": ("KYV20_WDN", "KYV20_WDN", 146),
    "PA1": ("PA1_WDN", "PA1_WDN", 159),
    "Marchi_Rural": ("Marchi_Rural_WDN", "Marchi_Rural_WDN", 178),
    "KY14": ("KY14_WDN", "KY14_WDN", 125),
    "Calibration_Networks": ("Calibration_Networks_WDN", "Calibration_Networks_WDN", 197),
    "Long_Term_Improvement": ("Long_Term_Improvement_WDN", "Long_Term_Improvement_WDN", 80),
    "KY5": ("KY5_WDN", "KY5_WDN", 72),
    "Balerma": ("Balerma_WDN", "Balerma_WDN", 5),
    "KY7": ("KY7_WDN", "KY7_WDN", 69),
    "KY6": ("KY6_WDN", "KY6_WDN", 98),
    "KYV22": ("KYV22_WDN", "KYV22_WDN", 274),
    "KY15": ("KY15_WDN", "KY15_WDN", 168),
    "KY18": ("KY18_WDN", "KY18_WDN", 398),
    "KY13": ("KY13_WDN", "KY13_WDN", 110),
    "KY16": ("KY16_WDN", "KY16_WDN", 88),
    "KYV21": ("KYV21_WDN", "KYV21_WDN", 431),
    "KY2": ("KY2_WDN", "KY2_WDN", 85),
    "KY11": ("KY11_WDN", "KY11_WDN", 188),
    "KY10": ("KY10_WDN", "KY10_WDN", 258),
    "KL": ("KL_WDN", "KL_WDN", 273),
    "KY4": ("KY4_WDN", "KY4_WDN", 97),
    # More than COMMITTED_MAX_NODES nodes, written on demand.
    "KYV19": ("KYV19_WDN", "KYV19_WDN", 528),
    "KY9": ("KY9_WDN", "KY9_WDN", 355),
    "KY8": ("KY8_WDN", "KY8_WDN", 148),
    "Micropolis": ("Micropolis_WDN", "Micropolis_WDN", 614),
    "KYV6": ("KYV6_WDN", "KYV6_WDN", 1044),
    "KYV23": ("KYV23_WDN", "KYV23_WDN", 1287),
    "KY12": ("KY12_WDN", "KY12_WDN", 463),
    "KYV8": ("KYV8_WDN", "KYV8_WDN", 1095),
    "KYV18": ("KYV18_WDN", "KYV18_WDN", 1426),
    "KY17": ("KY17_WDN", "KY17_WDN", 3057),
    "Demand_Management_Areas": ("Demand_Management_Areas_WDN", "Demand_Management_Areas_WDN", 2757),
    "Water_Sensor_Network_2": ("Water_Sensor_Network_2_WDN", "Water_Sensor_Network_2_WDN", 2885),
    "NJ1": ("NJ1_WDN", "NJ1_WDN", 2145),
}


def read_wdn_network(network_dir: Path, prefix: str) -> tuple[nx.Graph, dict[str, float]]:
    """Read a WDN's junctions, pipes and demands from its ``.txt`` files.

    Args:
        network_dir: Folder holding ``<prefix>_Nodes.txt``, ``<prefix>_Edges.txt``
            and ``<prefix>_Water_Consumption.txt``.
        prefix: File name prefix, for example ``"Apulia_WDN"``.

    Returns:
        The network graph with junctions in file order, and the demand of each
        junction.
    """
    graph = nx.Graph()
    graph.add_nodes_from(row[0] for row in _read_rows(network_dir / f"{prefix}_Nodes.txt"))
    graph.add_edges_from(
        (row[0], row[1]) for row in _read_rows(network_dir / f"{prefix}_Edges.txt")
    )
    demand = {
        row[0]: float(row[1])
        for row in _read_rows(network_dir / f"{prefix}_Water_Consumption.txt")
    }
    return graph, demand


def _read_rows(path: Path) -> list[list[str]]:
    """Return the stripped, non-empty rows of a comma-separated file after its header."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))[1:]
    return [[cell.strip() for cell in row] for row in rows if any(cell.strip() for cell in row)]


def read_epanet_network(inp_path: Path) -> tuple[nx.Graph, dict[str, float]]:
    """Read a WDN from an EPANET ``.inp`` file, keeping every node and link.

    Junctions, reservoirs and tanks become nodes, in that order and in file
    order within each section. Pipes, pumps and valves all become edges, so a
    network whose pressure zones meet only at pumps stays connected. Parallel
    links merge into one edge and self-loops are skipped. A junction's demand
    is its base demand, replaced by the sum of its ``[DEMANDS]`` entries when
    it has any, as in EPANET. Reservoirs and tanks get no demand.

    The hand conversions of Modena and KY 1 differ from this only in KY 1,
    where the pump, its two end junctions and the reservoir behind it were
    left out.

    Args:
        inp_path: Path of the ``.inp`` file.

    Returns:
        The network graph and the demand of each node.
    """
    sections = _read_inp_sections(inp_path)
    demand = {row[0]: float(row[2]) if len(row) > 2 else 0.0 for row in sections["JUNCTIONS"]}
    listed: dict[str, float] = {}
    for row in sections["DEMANDS"]:
        if row[0] in demand:
            listed[row[0]] = listed.get(row[0], 0.0) + float(row[1])
    demand.update(listed)
    demand.update((row[0], 0.0) for row in sections["RESERVOIRS"] + sections["TANKS"])

    graph = nx.Graph()
    graph.add_nodes_from(demand)
    graph.add_edges_from(
        (row[1], row[2])
        for row in sections["PIPES"] + sections["PUMPS"] + sections["VALVES"]
        if row[1] in demand and row[2] in demand and row[1] != row[2]
    )
    return graph, demand


def _read_inp_sections(path: Path) -> dict[str, list[list[str]]]:
    """Split an EPANET ``.inp`` file into its sections' rows, without comments."""
    sections: dict[str, list[list[str]]] = defaultdict(list)
    current = ""
    for line in path.read_text(encoding="latin-1").splitlines():
        line = line.split(";", 1)[0].strip()
        if line.startswith("["):
            current = line.strip("[]").upper()
        elif line:
            sections[current].append(line.split())
    return sections


def sensor_placement_costs(
    graph: nx.Graph,
    demand: dict[str, float],
) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    """Return the junction costs ``c_i`` and pipe weights ``w_ij`` of sensor placement.

    Args:
        graph: The network graph.
        demand: Demand of each junction.

    Returns:
        The cost of each junction and the edge betweenness of each pipe.

    Raises:
        KeyError: If a junction has no demand.
    """
    missing = [node for node in graph if node not in demand]
    if missing:
        raise KeyError(f"No demand for junctions {missing[:5]}")

    # A network with no demand anywhere (such as the calibration network) keeps
    # only the degree term.
    max_demand = max(demand.values()) or 1.0
    degree = nx.degree_centrality(graph)
    scale = graph.number_of_nodes() - 1
    costs = {node: demand[node] / max_demand + degree[node] / scale for node in graph}
    return costs, nx.edge_betweenness_centrality(graph)


def wdn_qkp_instance(
    graph: nx.Graph,
    demand: dict[str, float],
    capacity: int,
    network: str,
    network_source: str | None = None,
    weights: tuple[dict[str, float], dict[tuple[str, str], float]] | None = None,
) -> dict[str, Any]:
    """Build the QKP instance of placing at most ``capacity`` sensors on a WDN.

    Args:
        graph: The network graph.
        demand: Demand of each junction.
        capacity: Sensor budget ``s``.
        network: Network name, recorded in the instance.
        network_source: Citation of the network's data, recorded in the instance
            when given.
        weights: ``sensor_placement_costs(graph, demand)``, when already computed.
            Edge betweenness is slow on large networks, so callers building
            several budgets compute it once.

    Returns:
        A JSON-serializable QKP instance. Item ``i`` is the ``i``-th junction of
        ``graph``, named in ``items``.
    """
    costs, pipe_weights = weights or sensor_placement_costs(graph, demand)
    items = list(graph.nodes)
    index = {node: i for i, node in enumerate(items)}
    values = [costs[node] for node in items]
    quadratic = []
    for (u, v), weight in pipe_weights.items():
        i, j = sorted((index[u], index[v]))
        values[i] -= weight
        values[j] -= weight
        quadratic.append({"items": [i, j], "value": weight})
    quadratic.sort(key=lambda term: term["items"])

    return {
        "Description": (
            f"Sensor placement on the {network} water distribution network "
            f"({len(items)} junctions, {len(quadratic)} pipes) as a quadratic knapsack "
            f"problem. Minimize sum_i c_i x_i + sum_(i,j) w_ij (1 - x_i)(1 - x_j) with "
            f"at most {capacity} sensors, where c_i is normalized demand plus a degree "
            "term and w_ij is the pipe's edge betweenness."
        ),
        "source": WDN_SOURCE,
        **({"network_source": network_source} if network_source else {}),
        "family": "wdn_sensor_placement",
        "network": network,
        "sense": "minimize",
        "values": values,
        "quadratic_values": quadratic,
        "constant": sum(pipe_weights.values()),
        "weights": [1] * len(items),
        "capacity": capacity,
        "num_items": len(items),
        "items": items,
    }


def qkp_objective(instance: dict[str, Any], selected: list[int]) -> float:
    """Evaluate a QKP instance's objective when exactly the ``selected`` items are chosen.

    Args:
        instance: QKP instance in the ``qkp/instances`` JSON format.
        selected: Indices of the chosen items.

    Returns:
        The objective value, including the constant.
    """
    chosen = set(selected)
    total = float(instance.get("constant", 0.0))
    total += sum(instance["values"][i] for i in chosen)
    total += sum(
        term["value"]
        for term in instance.get("quadratic_values", [])
        if term["items"][0] in chosen and term["items"][1] in chosen
    )
    return total


def solve_qkp_with_gurobi(
    instance: dict[str, Any],
    time_limit: float = 600.0,
) -> list[int]:
    """Solve a QKP instance to proven optimality with Gurobi.

    Args:
        instance: QKP instance in the ``qkp/instances`` JSON format.
        time_limit: Gurobi time limit in seconds.

    Returns:
        Indices of the items in an optimal solution.

    Raises:
        RuntimeError: If Gurobi does not prove optimality within ``time_limit``.
    """
    import gurobipy as gp

    n = len(instance["values"])
    with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as model:
        x = model.addVars(n, vtype=gp.GRB.BINARY)
        linear = gp.quicksum(value * x[i] for i, value in enumerate(instance["values"]))
        quadratic = gp.quicksum(
            term["value"] * x[term["items"][0]] * x[term["items"][1]]
            for term in instance.get("quadratic_values", [])
        )
        sense = gp.GRB.MINIMIZE if instance.get("sense") == "minimize" else gp.GRB.MAXIMIZE
        model.setObjective(instance.get("constant", 0.0) + linear + quadratic, sense)
        model.addConstr(
            gp.quicksum(w * x[i] for i, w in enumerate(instance["weights"]))
            <= instance["capacity"]
        )
        model.Params.MIPGap = 0.0
        model.Params.TimeLimit = time_limit
        model.optimize()
        if model.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"Gurobi stopped with status {model.Status}")
        return [i for i in range(n) if x[i].X > 0.5]


def write_wdn_instances(
    data_root: Path,
    out_dir: Path,
    solve: bool = False,
    max_nodes: int = COMMITTED_MAX_NODES,
) -> list[Path]:
    """Write two QKP instances per network in ``WDN_NETWORKS``.

    One budget is the sensor count of the unbudgeted optimum, so it does not
    bind. The other is half of that, so it binds. A network whose folder has a
    ``Source.txt`` gets that file's first line, its data citation, as
    ``network_source``.

    Args:
        data_root: Folder holding one ``<Network>_WDN`` folder per network.
        out_dir: Folder to write the ``.json`` instances to.
        solve: Whether to record Gurobi-proven optima.
        max_nodes: Networks with more nodes than this are skipped.

    Returns:
        Paths of the written files.
    """
    paths = []
    for network, (folder, prefix, unbudgeted) in WDN_NETWORKS.items():
        graph, demand = read_wdn_network(data_root / folder, prefix)
        if graph.number_of_nodes() > max_nodes:
            continue
        citation = _network_citation(data_root / folder)
        weights = sensor_placement_costs(graph, demand)
        for capacity in (unbudgeted // 2, unbudgeted):
            instance = wdn_qkp_instance(graph, demand, capacity, network, citation, weights)
            instance["Description"] += (
                f" The unbudgeted optimum places {unbudgeted} sensors, so "
                + ("this budget binds." if capacity < unbudgeted else "this budget does not bind.")
            )
            if solve:
                solution = solve_qkp_with_gurobi(instance)
                instance["optimal_objective"] = qkp_objective(instance, solution)
                instance["optimal_solution"] = solution
            path = out_dir / f"wdn_{network.lower()}_{len(graph)}nodes_{capacity}cap.json"
            path.write_text(json.dumps(instance, indent=2) + "\n", encoding="utf-8")
            paths.append(path)
    return paths


def _network_citation(network_dir: Path) -> str | None:
    """Return the first line of the folder's ``Source.txt``, or None without one."""
    source = network_dir / "Source.txt"
    if not source.exists():
        return None
    return source.read_text(encoding="utf-8").splitlines()[0].strip()


def main(argv: list[str] | None = None) -> None:
    """Write the WDN QKP instances from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "data_root",
        type=Path,
        nargs="?",
        default=Path("Data/WDN_Data"),
        help="folder holding the <Network>_WDN folders (default: Data/WDN_Data)",
    )
    parser.add_argument("--out", type=Path, default=Path("qkp/instances"))
    parser.add_argument("--solve", action="store_true", help="record Gurobi-proven optima")
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=COMMITTED_MAX_NODES,
        help="skip networks with more nodes (the committed instances use the default)",
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    paths = write_wdn_instances(args.data_root, args.out, args.solve, args.max_nodes)
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

"""Tests for the quadratic knapsack (QKP) instances built from WDN sensor placement."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import networkx as nx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qkp.qkp_generation import (
    WDN_SOURCE,
    qkp_objective,
    read_epanet_network,
    read_wdn_network,
    sensor_placement_costs,
    wdn_qkp_instance,
    write_wdn_instances,
)

DATA_ROOT = REPO_ROOT / "Data" / "WDN_Data"
INSTANCE_DIR = REPO_ROOT / "qkp" / "instances"
INSTANCE_FILES = sorted(INSTANCE_DIR.glob("*.json"))
WDN_FILES = sorted(INSTANCE_DIR.glob("wdn_*.json"))


def _load(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw.setdefault("name", path.stem)
    return raw


def _fits(raw: dict, selected: list[int]) -> bool:
    return sum(raw["weights"][i] for i in selected) <= raw["capacity"]


def _path_graph() -> tuple[nx.Graph, dict[str, float]]:
    graph = nx.Graph()
    graph.add_edges_from([("a", "b"), ("b", "c")])
    return graph, {"a": 1.0, "b": 2.0, "c": 4.0}


def test_qkp_objective_matches_a_hand_computed_value() -> None:
    raw = {
        "values": [3, 2, 1],
        "quadratic_values": [{"items": [0, 1], "value": 4}],
        "constant": 0.5,
        "weights": [2, 3, 1],
        "capacity": 4,
    }

    assert qkp_objective(raw, [0, 1]) == pytest.approx(9.5)
    assert qkp_objective(raw, [0, 2]) == pytest.approx(4.5)
    assert qkp_objective(raw, []) == pytest.approx(0.5)
    assert not _fits(raw, [0, 1])
    assert _fits(raw, [0, 2])


def test_sensor_placement_costs_on_a_path_graph() -> None:
    graph, demand = _path_graph()

    costs, pipe_weights = sensor_placement_costs(graph, demand)

    # Demand / max demand plus degree centrality / (n - 1).
    assert costs == pytest.approx({"a": 0.5, "b": 1.0, "c": 1.25})
    # Each pipe lies on 2 of the 3 shortest paths.
    assert pipe_weights == pytest.approx({("a", "b"): 2 / 3, ("b", "c"): 2 / 3})


def test_sensor_placement_costs_with_no_demand_keep_only_the_degree_term() -> None:
    graph, demand = _path_graph()
    demand = dict.fromkeys(demand, 0.0)

    costs, _ = sensor_placement_costs(graph, demand)

    assert costs == pytest.approx({"a": 0.25, "b": 0.5, "c": 0.25})


def test_sensor_placement_costs_reject_missing_demand() -> None:
    graph, demand = _path_graph()
    del demand["c"]

    with pytest.raises(KeyError, match="No demand"):
        sensor_placement_costs(graph, demand)


def test_wdn_qkp_instance_matches_the_sensor_placement_objective() -> None:
    graph, demand = _path_graph()
    costs, pipe_weights = sensor_placement_costs(graph, demand)
    raw = wdn_qkp_instance(graph, demand, capacity=2, network="path")
    index = {node: i for i, node in enumerate(raw["items"])}

    assert raw["sense"] == "minimize"
    assert raw["weights"] == [1, 1, 1]
    for x in itertools.product([0, 1], repeat=3):
        selected = [i for i in range(3) if x[i]]
        expected = sum(costs[node] * x[index[node]] for node in graph) + sum(
            w * (1 - x[index[u]]) * (1 - x[index[v]]) for (u, v), w in pipe_weights.items()
        )
        assert qkp_objective(raw, selected) == pytest.approx(expected)
        assert _fits(raw, selected) == (sum(x) <= 2)


EPANET_SAMPLE = """\
[TITLE]
toy network ; a comment

[JUNCTIONS]
;ID   Elev  Demand
J-2   10    1.5
J-1   12    0.5   ; trailing comment
J-3   11
I-Pump-1  9  0
O-Pump-1  9  0
J-4   8     2.0
J-5   8     3.0

[RESERVOIRS]
R-1   30
R-2   25

[TANKS]
T-1   20  1  0  5  10  0

[PIPES]
P-1   J-2   J-1   100  6  100  0  Open
P-2   J-1   T-1   100  6  100  0  Open
P-3   R-1   I-Pump-1  100  6  100  0  Open
P-4   O-Pump-1  J-3   100  6  100  0  Open
P-5   J-3   J-2   100  6  100  0  Open
P-6   J-4   J-4   100  6  100  0  Open
P-7   R-2   J-1   100  6  100  0  Open

[PUMPS]
PU-1  I-Pump-1  O-Pump-1  POWER 10

[VALVES]
V-1   J-3   J-4   8  PRV  40  0

[DEMANDS]
J-1   0.25
J-1   0.75  pattern2

[END]
"""


def test_read_epanet_network_keeps_every_node_and_link(tmp_path: Path) -> None:
    path = tmp_path / "toy.inp"
    path.write_text(EPANET_SAMPLE)

    graph, demand = read_epanet_network(path)

    # Junctions, then reservoirs, then tanks, each in file order. The
    # unconnected J-5 stays, and only the self-loop pipe P-6 is not an edge.
    assert list(graph.nodes) == [
        "J-2", "J-1", "J-3", "I-Pump-1", "O-Pump-1", "J-4", "J-5", "R-1", "R-2", "T-1",
    ]
    assert {frozenset(e) for e in graph.edges} == {
        frozenset({"J-2", "J-1"}),
        frozenset({"J-1", "T-1"}),
        frozenset({"R-1", "I-Pump-1"}),
        frozenset({"O-Pump-1", "J-3"}),
        frozenset({"J-3", "J-2"}),
        frozenset({"R-2", "J-1"}),
        frozenset({"I-Pump-1", "O-Pump-1"}),  # pump
        frozenset({"J-3", "J-4"}),  # valve
    }
    # [DEMANDS] entries replace the base demand. Reservoirs and tanks have none.
    assert demand == {
        "J-2": 1.5, "J-1": 1.0, "J-3": 0.0, "I-Pump-1": 0.0, "O-Pump-1": 0.0,
        "J-4": 2.0, "J-5": 3.0, "R-1": 0.0, "R-2": 0.0, "T-1": 0.0,
    }


def test_read_wdn_network_strips_whitespace_and_keeps_file_order(tmp_path: Path) -> None:
    (tmp_path / "Toy_Nodes.txt").write_text("Node, X, Y\nJ-2, 0, 0\nJ-1, 1, 0\n\n")
    (tmp_path / "Toy_Edges.txt").write_text("Node1, Node2\nJ-2, J-1\nJ-1, J-2\n")
    (tmp_path / "Toy_Water_Consumption.txt").write_text("Node, Consumption\nJ-1, 3.5\nJ-2, 7\n")

    graph, demand = read_wdn_network(tmp_path, "Toy")

    assert list(graph.nodes) == ["J-2", "J-1"]
    assert graph.number_of_edges() == 1
    assert demand == {"J-1": 3.5, "J-2": 7.0}


@pytest.mark.parametrize("path", INSTANCE_FILES, ids=lambda p: p.stem)
def test_committed_qkp_instances_reach_their_recorded_optima(path: Path) -> None:
    raw = _load(path)
    solution = raw["optimal_solution"]

    assert raw["num_items"] == len(raw["values"]) == len(raw["weights"])
    assert len(set(solution)) == len(solution)
    assert all(0 <= i < raw["num_items"] for i in solution)
    assert _fits(raw, solution)
    assert qkp_objective(raw, solution) == pytest.approx(raw["optimal_objective"], abs=1e-9)


@pytest.mark.parametrize("path", WDN_FILES, ids=lambda p: p.stem)
def test_committed_wdn_instances_carry_their_source(path: Path) -> None:
    raw = _load(path)

    assert raw["source"] == WDN_SOURCE
    # Every network except the hand-made Test one cites the research database.
    if raw["network"] == "Test":
        assert "network_source" not in raw
    else:
        assert "uknowledge.uky.edu" in raw["network_source"]


def test_write_wdn_instances_skips_large_networks_and_cites_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, nodes in (("Small", ["a", "b"]), ("Large", ["a", "b", "c"])):
        folder = tmp_path / f"{name}_WDN"
        folder.mkdir()
        rows = "".join(f"{node},0,0\n" for node in nodes)
        (folder / f"{name}_Nodes.txt").write_text("Node,X,Y\n" + rows)
        pipes = "".join(f"{u},{v}\n" for u, v in itertools.pairwise(nodes))
        (folder / f"{name}_Edges.txt").write_text("Node1,Node2\n" + pipes)
        demand = "".join(f"{node},1\n" for node in nodes)
        (folder / f"{name}_Water_Consumption.txt").write_text("Node,Consumption\n" + demand)
    citation = 'Doe, Jane, "Small" (2020).'
    (tmp_path / "Small_WDN" / "Source.txt").write_text(citation + "\r\nLicense: CC BY-NC 4.0\r\n")
    monkeypatch.setattr(
        "qkp.qkp_generation.WDN_NETWORKS",
        {"Small": ("Small_WDN", "Small", 2), "Large": ("Large_WDN", "Large", 2)},
    )

    paths = write_wdn_instances(tmp_path, tmp_path, max_nodes=2)

    assert [p.name for p in paths] == ["wdn_small_2nodes_1cap.json", "wdn_small_2nodes_2cap.json"]
    assert {json.loads(p.read_text())["network_source"] for p in paths} == {citation}


def test_committed_wdn_instances_rebuild_from_the_network_data(tmp_path: Path) -> None:
    paths = write_wdn_instances(DATA_ROOT, tmp_path)

    assert sorted(p.name for p in paths) == [p.name for p in WDN_FILES]
    for path in paths:
        committed = _load(INSTANCE_DIR / path.name)
        del committed["name"], committed["optimal_objective"], committed["optimal_solution"]
        assert json.loads(path.read_text(encoding="utf-8")) == committed, path.name

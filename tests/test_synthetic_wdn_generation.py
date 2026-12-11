"""Tests for the synthetic water distribution network QKP generator."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qkp.qkp_generation import qkp_objective
from qkp.synthetic_wdn_generation import (
    synthetic_wdn_instance,
    synthetic_wdn_network,
    write_synthetic_instances,
)

INSTANCE_DIR = REPO_ROOT / "qkp" / "instances"
SYNTHETIC_FILES = sorted(INSTANCE_DIR.glob("synthetic_wdn_*.json"))
REBUILT_KEYS = (
    "values",
    "quadratic_values",
    "constant",
    "weights",
    "capacity",
    "items",
    "source",
)


def _brute_force(instance: dict[str, Any]) -> list[int]:
    """Return an optimal feasible item set by enumerating every subset."""
    n = instance["num_items"]
    feasible = (
        list(chosen)
        for size in range(n + 1)
        for chosen in itertools.combinations(range(n), size)
        if sum(instance["weights"][i] for i in chosen) <= instance["capacity"]
    )
    sign = 1 if instance["sense"] == "minimize" else -1
    return min(feasible, key=lambda chosen: sign * qkp_objective(instance, chosen))


def test_synthetic_network_is_connected_planar_and_has_the_requested_loops() -> None:
    graph, demand = synthetic_wdn_network(50, seed=3)

    assert graph.number_of_nodes() == 50
    assert graph.number_of_edges() == 49 + 15
    assert nx.is_connected(graph)
    assert nx.check_planarity(graph)[0]
    assert set(demand) == set(graph) == {f"J-{i}" for i in range(1, 51)}
    assert all(d >= 0 for d in demand.values())


def test_synthetic_network_without_loops_is_a_spanning_tree() -> None:
    graph, _ = synthetic_wdn_network(30, seed=0, loops_per_junction=0.0)

    assert nx.is_tree(graph)


def test_synthetic_network_loop_edges_respect_the_degree_cap() -> None:
    tree, _ = synthetic_wdn_network(60, seed=1, loops_per_junction=0.0)
    graph, _ = synthetic_wdn_network(60, seed=1, loops_per_junction=2.0, max_degree=3)

    loop_edges = set(map(frozenset, graph.edges)) - set(map(frozenset, tree.edges))
    assert loop_edges
    assert all(graph.degree[v] <= 3 for edge in loop_edges for v in edge)


def test_synthetic_network_is_reproducible_from_its_seed() -> None:
    first = synthetic_wdn_network(40, seed=7)
    again = synthetic_wdn_network(40, seed=7)
    other = synthetic_wdn_network(40, seed=8)

    assert sorted(first[0].edges) == sorted(again[0].edges)
    assert first[1] == again[1]
    assert sorted(first[0].edges) != sorted(other[0].edges)


def test_synthetic_network_zero_demand_fraction() -> None:
    _, no_zeros = synthetic_wdn_network(200, seed=0, zero_demand_fraction=0.0)
    _, some_zeros = synthetic_wdn_network(200, seed=0, zero_demand_fraction=0.5)

    assert min(no_zeros.values()) > 0
    assert 50 < sum(d == 0 for d in some_zeros.values()) < 150


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_junctions": 2},
        {"num_junctions": 10, "loops_per_junction": -0.1},
        {"num_junctions": 10, "zero_demand_fraction": 1.0},
    ],
)
def test_synthetic_network_rejects_bad_arguments(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        synthetic_wdn_network(seed=0, **kwargs)


def test_synthetic_instance_records_every_generator_argument() -> None:
    instance = synthetic_wdn_instance(12, seed=4, capacity=3, max_degree=3)

    assert instance["family"] == "synthetic_wdn_sensor_placement"
    assert instance["source"].startswith("Synthetic sensor-placement QKP instances by")
    assert instance["generator"] == {
        "module": "qkp.synthetic_wdn_generation",
        "num_junctions": 12,
        "seed": 4,
        "loops_per_junction": 0.3,
        "max_degree": 3,
        "demand_sigma": 0.9,
        "zero_demand_fraction": 0.05,
    }
    assert instance["capacity"] == 3
    assert instance["weights"] == [1] * 12


@pytest.mark.parametrize(("unbudgeted", "budgets"), [(7, [3, 7]), (6, [3, 6]), (1, [1])])
def test_write_synthetic_instances_uses_half_and_all_of_the_unbudgeted_count(
    tmp_path: Path, unbudgeted: int, budgets: list[int]
) -> None:
    # A stand-in solver whose unbudgeted optimum has a known size.
    def solver(instance: dict[str, Any]) -> list[int]:
        return list(range(min(instance["capacity"], unbudgeted)))

    paths = write_synthetic_instances([12], [5], tmp_path, solver=solver)

    written = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    assert [raw["capacity"] for raw in written] == budgets
    names = [f"synthetic_wdn_012nodes_seed5_{b}cap.json" for b in budgets]
    assert [path.name for path in paths] == names
    for raw in written:
        binds = raw["capacity"] < unbudgeted
        assert raw["Description"].endswith("binds." if binds else "does not bind.")
        assert raw["optimal_solution"] == list(range(raw["capacity"]))
        expected = qkp_objective(raw, raw["optimal_solution"])
        assert raw["optimal_objective"] == pytest.approx(expected)


def test_write_synthetic_instances_records_brute_force_optima(tmp_path: Path) -> None:
    paths = write_synthetic_instances([8], [0], tmp_path, solver=_brute_force)

    for path in paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert raw["optimal_objective"] == pytest.approx(qkp_objective(raw, _brute_force(raw)))


def test_write_synthetic_instances_rejects_an_empty_unbudgeted_optimum(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        write_synthetic_instances([8], [0], tmp_path, solver=lambda instance: [])


@pytest.mark.parametrize("path", SYNTHETIC_FILES, ids=lambda p: p.stem)
def test_committed_synthetic_instances_rebuild_from_their_generator_entry(path: Path) -> None:
    raw = json.loads(path.read_text(encoding="utf-8"))
    options = {k: v for k, v in raw["generator"].items() if k != "module"}

    rebuilt = synthetic_wdn_instance(capacity=raw["capacity"], **options)

    for key in REBUILT_KEYS:
        assert rebuilt[key] == raw[key], key


@pytest.mark.parametrize("path", SYNTHETIC_FILES[:2], ids=lambda p: p.stem)
def test_committed_10_junction_optima_match_brute_force(path: Path) -> None:
    raw = json.loads(path.read_text(encoding="utf-8"))

    assert raw["num_items"] == 10
    assert raw["optimal_objective"] == pytest.approx(qkp_objective(raw, _brute_force(raw)))

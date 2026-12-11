"""Tests for the random quadratic knapsack generator with general weights."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qkp.qkp_generation import qkp_objective
from qkp.random_qkp_generation import random_qkp_instance, write_random_instances

INSTANCE_DIR = REPO_ROOT / "qkp" / "instances"
RANDOM_FILES = sorted(INSTANCE_DIR.glob("random_qkp_*.json"))
TEN_ITEM_FILES = sorted(INSTANCE_DIR.glob("random_qkp_010items_*.json"))


def _brute_force(instance: dict[str, Any]) -> list[int]:
    """Return an optimal feasible item set of a maximization QKP by enumeration."""
    n = instance["num_items"]
    feasible = (
        list(chosen)
        for size in range(n + 1)
        for chosen in itertools.combinations(range(n), size)
        if sum(instance["weights"][i] for i in chosen) <= instance["capacity"]
    )
    return max(feasible, key=lambda chosen: qkp_objective(instance, chosen))


def test_random_qkp_draws_stay_in_the_gallo_ranges() -> None:
    raw = random_qkp_instance(40, density=50, seed=3)

    profits = raw["values"] + [term["value"] for term in raw["quadratic_values"]]
    assert all(0 <= p <= 100 for p in raw["values"])
    assert all(1 <= term["value"] <= 100 for term in raw["quadratic_values"])
    assert all(i < j for i, j in (term["items"] for term in raw["quadratic_values"]))
    assert all(1 <= w <= 50 for w in raw["weights"])
    assert 50 <= raw["capacity"] <= sum(raw["weights"])
    assert all(isinstance(p, int) for p in profits + raw["weights"])
    assert raw["sense"] == "maximize" and raw["num_items"] == len(raw["weights"]) == 40


def test_random_qkp_full_density_has_every_profit() -> None:
    raw = random_qkp_instance(12, density=100, seed=0)

    assert min(raw["values"]) >= 1
    assert len(raw["quadratic_values"]) == 12 * 11 // 2


def test_random_qkp_density_sets_the_share_of_nonzero_profits() -> None:
    raw = random_qkp_instance(80, density=25, seed=1)

    nonzero = sum(v > 0 for v in raw["values"]) + len(raw["quadratic_values"])
    pairs = 80 * 81 // 2
    assert 0.2 < nonzero / pairs < 0.3


def test_random_qkp_capacity_never_exceeds_the_total_weight() -> None:
    for seed in range(200):
        raw = random_qkp_instance(2, density=100, seed=seed)
        total = sum(raw["weights"])
        assert min(50, total) <= raw["capacity"] <= total


def test_random_qkp_is_reproducible_from_its_seed() -> None:
    assert random_qkp_instance(20, 75, seed=4) == random_qkp_instance(20, 75, seed=4)
    assert random_qkp_instance(20, 75, seed=4) != random_qkp_instance(20, 75, seed=5)


@pytest.mark.parametrize(("num_items", "density"), [(0, 50), (10, 0), (10, 101)])
def test_random_qkp_rejects_bad_arguments(num_items: int, density: int) -> None:
    with pytest.raises(ValueError):
        random_qkp_instance(num_items, density, seed=0)


def test_random_qkp_objective_matches_the_upper_triangular_profit_matrix() -> None:
    raw = random_qkp_instance(6, density=75, seed=2)
    profits = [[0] * 6 for _ in range(6)]
    for i, value in enumerate(raw["values"]):
        profits[i][i] = value
    for term in raw["quadratic_values"]:
        i, j = term["items"]
        profits[i][j] = term["value"]

    for x in itertools.product([0, 1], repeat=6):
        chosen = [i for i in range(6) if x[i]]
        expected = sum(profits[i][j] for i in chosen for j in chosen if i <= j)
        assert qkp_objective(raw, chosen) == pytest.approx(expected)


def test_write_random_instances_with_and_without_a_solver(tmp_path: Path) -> None:
    (tmp_path / "plain").mkdir()
    (tmp_path / "solved").mkdir()

    plain = write_random_instances([6], [50, 100], [7], tmp_path / "plain")
    solved = write_random_instances([6], [50], [7], tmp_path / "solved", solver=_brute_force)

    names = [f"random_qkp_006items_{d}pct_seed7.json" for d in (50, 100)]
    assert [path.name for path in plain] == names
    assert "optimal_solution" not in json.loads(plain[0].read_text(encoding="utf-8"))
    raw = json.loads(solved[0].read_text(encoding="utf-8"))
    assert raw["optimal_solution"] == _brute_force(raw)
    assert raw["optimal_objective"] == pytest.approx(qkp_objective(raw, raw["optimal_solution"]))


@pytest.mark.parametrize("path", RANDOM_FILES, ids=lambda p: p.stem)
def test_committed_random_instances_rebuild_from_their_generator_entry(path: Path) -> None:
    raw = json.loads(path.read_text(encoding="utf-8"))
    options = {k: v for k, v in raw["generator"].items() if k != "module"}

    rebuilt = random_qkp_instance(**options)

    assert {k: raw[k] for k in rebuilt} == rebuilt


@pytest.mark.parametrize("path", TEN_ITEM_FILES, ids=lambda p: p.stem)
def test_committed_10_item_optima_match_brute_force(path: Path) -> None:
    raw = json.loads(path.read_text(encoding="utf-8"))

    assert raw["optimal_objective"] == pytest.approx(qkp_objective(raw, _brute_force(raw)))

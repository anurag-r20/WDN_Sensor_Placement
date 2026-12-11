# Quadratic knapsack instances from sensor placement

This folder turns the sensor-placement problem from the notebooks into quadratic knapsack (QKP) benchmark instances, for testing classical and quantum constraint-handling methods on a realistic constrained problem with known optima.

The objective is the same as in the notebooks, but the budget is an inequality, so a solution may use fewer than `s` sensors.

```text
min  sum_i c_i x_i + sum_(i,j) w_ij (1 - x_i)(1 - x_j)
s.t. sum_i x_i <= s,   x in {0, 1}^n
```

`c_i` is the junction's normalized demand plus a degree term, and `w_ij` is the pipe's edge betweenness, as in the notebooks.

## Instances

`instances/` has 90 instances, two budgets for each of 45 networks in `Data/WDN_Data` with 12 to 964 nodes. One budget is the sensor count of the unbudgeted optimum, so it does not bind, and the other is half of that, so it does. Each file stores the problem in a generic QKP form with linear `values`, pairwise `quadratic_values`, a `constant`, a `sense`, integer `weights` and a `capacity`, plus the junction names in `items` and its Gurobi 13.0.2 optimum in `optimal_objective` and `optimal_solution`.

Every network except Test comes from the [Water Distribution System Research Database](https://uknowledge.uky.edu/wdsrd/), which releases its networks under CC BY-NC 4.0. Each of those instance files records the network's recommended citation in `network_source`, so reuse should credit it and stay non-commercial.

## Regenerating

Run this from the repository root. It needs `networkx`, and `--solve` also needs `gurobipy`.

```bash
python -m qkp.qkp_generation --solve
```

It rewrites `qkp/instances` from `Data/WDN_Data` in about 15 seconds and reproduces the committed files byte for byte. The generator also knows 13 larger networks, with 1,167 to 14,999 nodes, whose instances are not committed. Add `--max-nodes 20000 --out <folder>` to write them too. The three largest take 10 to 15 minutes each, almost all of it computing edge betweenness.

`read_epanet_network` reads a network from its EPANET `.inp` file, keeping every junction, reservoir and tank as a node and every pipe, pump and valve as an edge. Apart from Test and the five networks converted by hand (Apulia, Fossolo, ZJ, Modena and Kentucky), the networks in `Data/WDN_Data` were converted from their EPANET files with this rule.

## Tests

```bash
python -m pytest tests/test_qkp_generation.py
```

The tests check the cost terms on a hand-worked graph, the EPANET reader, every committed optimum against its stored solution, and that every committed instance rebuilds from `Data/WDN_Data`.

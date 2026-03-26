# Operations Research Lead DS — Harnham POC

Demonstrates core OR and optimisation competencies for the Harnham Operations Research Lead Data Scientist contract role.

## Modules

| Module | Capability |
|---|---|
| `MIPFormulationEngine` | Build and validate Mixed Integer Programming formulations; greedy LP relaxation solver with constraint violation detection |
| `VehicleRoutingOptimiser` | Capacitated VRP (CVRP) — nearest-neighbour construction heuristic with 2-opt local search improvement |
| `SupplyChainSimulator` | Discrete event simulation — multi-node inventory management, reorder policies, stochastic lead times, stockout tracking |
| `ComponentAllocationOptimiser` | Fleet component allocation — priority-based greedy assignment minimising expected downtime cost |
| `OperationalScenarioAnalyser` | Sensitivity analysis (linear regression + elasticity), scenario ranking, baseline comparison, Pareto frontier |

## Tech Stack

- Python 3.x (stdlib + math only — no external OR solver libraries required)
- pytest for testing (86 tests)

## Running Tests

```bash
python -m pytest tests/ -v -p no:asyncio
```

## Key OR Techniques Demonstrated

- MIP formulation: decision variable types (binary/integer/continuous), objective functions, constraint modelling
- VRP: nearest-neighbour construction, 2-opt improvement, capacity feasibility checking
- Discrete event simulation: event queue, stochastic lead times (Box-Muller), reorder triggers
- Priority-based allocation: criticality × cost × improvement scoring
- Sensitivity analysis: one-at-a-time perturbation, elasticity estimation, Pareto frontier

"""
Operations Research Lead DS — Harnham POC
Pure Python, stdlib + math only. No external solver libraries required.

Modules:
  MIPFormulationEngine        — Mixed-integer programming problem builder and LP relaxation solver
  VehicleRoutingOptimiser     — Capacitated VRP nearest-neighbour + 2-opt improvement
  SupplyChainSimulator        — Discrete event simulation for supply chain flows
  ComponentAllocationOptimiser — Fleet component allocation to minimise downtime
  OperationalScenarioAnalyser — Sensitivity analysis and scenario comparison
"""

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. MIPFormulationEngine
# ---------------------------------------------------------------------------

@dataclass
class DecisionVariable:
    name: str
    var_type: str  # "binary", "integer", "continuous"
    lb: float = 0.0
    ub: float = float("inf")
    value: Optional[float] = None


@dataclass
class Constraint:
    name: str
    lhs: Dict[str, float]  # {var_name: coefficient}
    sense: str             # "<=", ">=", "="
    rhs: float


class MIPFormulationEngine:
    """
    Builds MIP problem formulations. Solves LP relaxation using a simple
    greedy fractional assignment (sufficient for structural validation).
    """

    def __init__(self, name: str):
        self.name = name
        self.variables: Dict[str, DecisionVariable] = {}
        self.constraints: List[Constraint] = []
        self.objective: Dict[str, float] = {}
        self.objective_sense: str = "minimize"
        self._solve_log: List[str] = []

    def add_variable(self, name: str, var_type: str = "continuous",
                     lb: float = 0.0, ub: float = float("inf")) -> DecisionVariable:
        if var_type not in {"binary", "integer", "continuous"}:
            raise ValueError(f"Unknown var_type: {var_type}")
        if var_type == "binary":
            lb, ub = 0.0, 1.0
        var = DecisionVariable(name=name, var_type=var_type, lb=lb, ub=ub)
        self.variables[name] = var
        return var

    def set_objective(self, coefficients: Dict[str, float], sense: str = "minimize"):
        if sense not in {"minimize", "maximize"}:
            raise ValueError(f"sense must be 'minimize' or 'maximize', got: {sense}")
        for name in coefficients:
            if name not in self.variables:
                raise KeyError(f"Variable '{name}' not in formulation")
        self.objective = dict(coefficients)
        self.objective_sense = sense

    def add_constraint(self, name: str, lhs: Dict[str, float],
                       sense: str, rhs: float) -> Constraint:
        if sense not in {"<=", ">=", "="}:
            raise ValueError(f"sense must be '<=', '>=', or '=', got: {sense}")
        for vname in lhs:
            if vname not in self.variables:
                raise KeyError(f"Variable '{vname}' not in formulation")
        c = Constraint(name=name, lhs=lhs, sense=sense, rhs=rhs)
        self.constraints.append(c)
        return c

    def get_problem_summary(self) -> Dict[str, Any]:
        n_bin = sum(1 for v in self.variables.values() if v.var_type == "binary")
        n_int = sum(1 for v in self.variables.values() if v.var_type == "integer")
        n_cont = sum(1 for v in self.variables.values() if v.var_type == "continuous")
        return {
            "name": self.name,
            "variables": len(self.variables),
            "binary_vars": n_bin,
            "integer_vars": n_int,
            "continuous_vars": n_cont,
            "constraints": len(self.constraints),
            "objective_sense": self.objective_sense,
        }

    def solve_lp_relaxation(self) -> Dict[str, Any]:
        """
        Greedy LP relaxation: assigns each variable to lb or ub based on
        objective coefficient direction. Returns objective value + assignments.
        """
        if not self.objective:
            raise RuntimeError("No objective set")
        self._solve_log = []
        solution: Dict[str, float] = {}
        for name, var in self.variables.items():
            coeff = self.objective.get(name, 0.0)
            if self.objective_sense == "minimize":
                val = var.lb if coeff >= 0 else var.ub
            else:
                val = var.ub if coeff >= 0 else var.lb
            # Clamp to finite bounds
            if not math.isfinite(val):
                val = var.lb
            solution[name] = val
            self.variables[name].value = val
            self._solve_log.append(f"{name}={val:.4f} (coeff={coeff})")

        obj_value = sum(self.objective.get(n, 0.0) * v for n, v in solution.items())
        violations = self._check_constraint_violations(solution)
        return {
            "status": "lp_relaxation",
            "objective_value": obj_value,
            "solution": solution,
            "constraint_violations": violations,
        }

    def _check_constraint_violations(self, solution: Dict[str, float]) -> List[str]:
        violations = []
        for c in self.constraints:
            lhs_val = sum(c.lhs.get(n, 0.0) * solution.get(n, 0.0) for n in c.lhs)
            if c.sense == "<=" and lhs_val > c.rhs + 1e-9:
                violations.append(f"{c.name}: {lhs_val:.4f} > {c.rhs}")
            elif c.sense == ">=" and lhs_val < c.rhs - 1e-9:
                violations.append(f"{c.name}: {lhs_val:.4f} < {c.rhs}")
            elif c.sense == "=" and abs(lhs_val - c.rhs) > 1e-9:
                violations.append(f"{c.name}: {lhs_val:.4f} != {c.rhs}")
        return violations

    def get_constraint_by_name(self, name: str) -> Optional[Constraint]:
        for c in self.constraints:
            if c.name == name:
                return c
        return None


# ---------------------------------------------------------------------------
# 2. VehicleRoutingOptimiser
# ---------------------------------------------------------------------------

@dataclass
class Customer:
    id: str
    x: float
    y: float
    demand: float
    time_window_open: Optional[float] = None
    time_window_close: Optional[float] = None


@dataclass
class VRPSolution:
    routes: List[List[str]]       # List of routes, each route is list of customer IDs
    total_distance: float
    route_loads: List[float]
    feasible: bool
    infeasibility_reasons: List[str] = field(default_factory=list)


class VehicleRoutingOptimiser:
    """
    Capacitated VRP (CVRP) with optional time windows.
    Nearest-neighbour construction + 2-opt local search improvement.
    """

    def __init__(self, depot_x: float = 0.0, depot_y: float = 0.0,
                 vehicle_capacity: float = 100.0, num_vehicles: int = 5):
        self.depot_x = depot_x
        self.depot_y = depot_y
        self.vehicle_capacity = vehicle_capacity
        self.num_vehicles = num_vehicles
        self.customers: Dict[str, Customer] = {}

    def add_customer(self, customer_id: str, x: float, y: float, demand: float,
                     time_window_open: Optional[float] = None,
                     time_window_close: Optional[float] = None):
        if demand < 0:
            raise ValueError(f"Demand must be non-negative, got {demand}")
        if demand > self.vehicle_capacity:
            raise ValueError(f"Customer demand {demand} exceeds vehicle capacity {self.vehicle_capacity}")
        self.customers[customer_id] = Customer(
            id=customer_id, x=x, y=y, demand=demand,
            time_window_open=time_window_open, time_window_close=time_window_close
        )

    def _distance(self, ax: float, ay: float, bx: float, by: float) -> float:
        return math.sqrt((ax - bx) ** 2 + (ay - by) ** 2)

    def _depot_dist(self, c: Customer) -> float:
        return self._distance(self.depot_x, self.depot_y, c.x, c.y)

    def _route_distance(self, route: List[str]) -> float:
        if not route:
            return 0.0
        dist = self._depot_dist(self.customers[route[0]])
        for i in range(len(route) - 1):
            ca = self.customers[route[i]]
            cb = self.customers[route[i + 1]]
            dist += self._distance(ca.x, ca.y, cb.x, cb.y)
        dist += self._depot_dist(self.customers[route[-1]])
        return dist

    def solve_nearest_neighbour(self) -> VRPSolution:
        """Nearest-neighbour greedy construction heuristic."""
        unvisited = set(self.customers.keys())
        routes: List[List[str]] = []
        route_loads: List[float] = []

        while unvisited and len(routes) < self.num_vehicles:
            route: List[str] = []
            load = 0.0
            cx, cy = self.depot_x, self.depot_y
            while unvisited:
                # Find nearest feasible customer
                best_id, best_dist = None, float("inf")
                for cid in unvisited:
                    cust = self.customers[cid]
                    if load + cust.demand <= self.vehicle_capacity:
                        d = self._distance(cx, cy, cust.x, cust.y)
                        if d < best_dist:
                            best_dist, best_id = d, cid
                if best_id is None:
                    break  # Capacity full — start new vehicle
                route.append(best_id)
                cust = self.customers[best_id]
                load += cust.demand
                cx, cy = cust.x, cust.y
                unvisited.remove(best_id)
            if route:
                routes.append(route)
                route_loads.append(load)

        total_distance = sum(self._route_distance(r) for r in routes)
        infeasibility = []
        if unvisited:
            infeasibility.append(f"{len(unvisited)} customers unserved (insufficient vehicles)")

        return VRPSolution(
            routes=routes,
            total_distance=total_distance,
            route_loads=route_loads,
            feasible=len(infeasibility) == 0,
            infeasibility_reasons=infeasibility,
        )

    def apply_2opt(self, solution: VRPSolution) -> VRPSolution:
        """2-opt local search improvement on each route."""
        improved_routes = []
        for route in solution.routes:
            improved = self._2opt_route(route)
            improved_routes.append(improved)
        total_distance = sum(self._route_distance(r) for r in improved_routes)
        return VRPSolution(
            routes=improved_routes,
            total_distance=total_distance,
            route_loads=solution.route_loads,
            feasible=solution.feasible,
            infeasibility_reasons=solution.infeasibility_reasons,
        )

    def _2opt_route(self, route: List[str]) -> List[str]:
        if len(route) < 4:
            return route
        best = list(route)
        best_dist = self._route_distance(best)
        improved = True
        while improved:
            improved = False
            for i in range(len(best) - 1):
                for j in range(i + 2, len(best)):
                    new_route = best[:i + 1] + best[i + 1:j + 1][::-1] + best[j + 1:]
                    new_dist = self._route_distance(new_route)
                    if new_dist < best_dist - 1e-9:
                        best, best_dist = new_route, new_dist
                        improved = True
        return best

    def get_solution_stats(self, solution: VRPSolution) -> Dict[str, Any]:
        return {
            "num_routes": len(solution.routes),
            "total_distance": round(solution.total_distance, 4),
            "avg_route_distance": round(solution.total_distance / max(len(solution.routes), 1), 4),
            "avg_vehicle_load": round(sum(solution.route_loads) / max(len(solution.route_loads), 1), 4),
            "max_vehicle_load": max(solution.route_loads, default=0.0),
            "feasible": solution.feasible,
            "infeasibility_reasons": solution.infeasibility_reasons,
        }


# ---------------------------------------------------------------------------
# 3. SupplyChainSimulator
# ---------------------------------------------------------------------------

@dataclass
class SupplyChainEvent:
    time: float
    event_type: str   # "order", "delivery", "demand", "stockout", "replenishment"
    node: str
    quantity: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class SupplyChainSimulator:
    """
    Discrete event simulation for supply chain flows.
    Supports multi-node inventory management with lead times and reorder policies.
    """

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.events: List[SupplyChainEvent] = []
        self.clock: float = 0.0
        self._event_queue: List[Tuple[float, SupplyChainEvent]] = []

    def add_node(self, node_id: str, initial_inventory: float,
                 reorder_point: float, order_quantity: float,
                 lead_time_mean: float, lead_time_std: float = 0.0,
                 holding_cost_per_unit: float = 1.0,
                 stockout_cost_per_unit: float = 10.0):
        if initial_inventory < 0:
            raise ValueError("initial_inventory must be >= 0")
        if reorder_point < 0 or order_quantity <= 0:
            raise ValueError("reorder_point >= 0, order_quantity > 0 required")
        self.nodes[node_id] = {
            "inventory": initial_inventory,
            "reorder_point": reorder_point,
            "order_quantity": order_quantity,
            "lead_time_mean": lead_time_mean,
            "lead_time_std": lead_time_std,
            "holding_cost_per_unit": holding_cost_per_unit,
            "stockout_cost_per_unit": stockout_cost_per_unit,
            "pending_orders": 0.0,
            "total_demand": 0.0,
            "total_stockouts": 0.0,
            "total_holding_cost": 0.0,
            "total_stockout_cost": 0.0,
        }

    def _schedule_event(self, time: float, event: SupplyChainEvent):
        # Simple ordered insertion
        self._event_queue.append((time, event))
        self._event_queue.sort(key=lambda x: x[0])

    def _sample_lead_time(self, node_id: str) -> float:
        n = self.nodes[node_id]
        if n["lead_time_std"] <= 0:
            return n["lead_time_mean"]
        # Box-Muller
        u1 = max(1e-15, self._rng.random())
        u2 = self._rng.random()
        z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
        return max(0.1, n["lead_time_mean"] + n["lead_time_std"] * z)

    def schedule_demand(self, node_id: str, time: float, quantity: float):
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not registered")
        if quantity <= 0:
            raise ValueError("Demand quantity must be positive")
        event = SupplyChainEvent(time=time, event_type="demand",
                                 node=node_id, quantity=quantity)
        self._schedule_event(time, event)

    def run(self, until: float) -> List[SupplyChainEvent]:
        """Run simulation until the given time."""
        processed: List[SupplyChainEvent] = []
        while self._event_queue:
            t, event = self._event_queue[0]
            if t > until:
                break
            self._event_queue.pop(0)
            self.clock = t
            self._process_event(event)
            processed.append(event)
        self.events.extend(processed)
        return processed

    def _process_event(self, event: SupplyChainEvent):
        n = self.nodes[event.node]
        if event.event_type == "demand":
            n["total_demand"] += event.quantity
            if n["inventory"] >= event.quantity:
                n["inventory"] -= event.quantity
                n["total_holding_cost"] += n["inventory"] * n["holding_cost_per_unit"]
            else:
                shortfall = event.quantity - n["inventory"]
                n["total_stockouts"] += shortfall
                n["total_stockout_cost"] += shortfall * n["stockout_cost_per_unit"]
                n["inventory"] = 0.0
                # Record stockout event
                stockout = SupplyChainEvent(
                    time=self.clock, event_type="stockout",
                    node=event.node, quantity=shortfall
                )
                self.events.append(stockout)
            # Check reorder trigger
            if n["inventory"] <= n["reorder_point"] and n["pending_orders"] == 0.0:
                lead_time = self._sample_lead_time(event.node)
                delivery_time = self.clock + lead_time
                delivery = SupplyChainEvent(
                    time=delivery_time, event_type="delivery",
                    node=event.node, quantity=n["order_quantity"],
                    metadata={"lead_time": lead_time}
                )
                n["pending_orders"] = n["order_quantity"]
                self._schedule_event(delivery_time, delivery)
                order = SupplyChainEvent(
                    time=self.clock, event_type="order",
                    node=event.node, quantity=n["order_quantity"],
                    metadata={"expected_delivery": delivery_time}
                )
                self.events.append(order)

        elif event.event_type == "delivery":
            n["inventory"] += event.quantity
            n["pending_orders"] = 0.0
            replen = SupplyChainEvent(
                time=self.clock, event_type="replenishment",
                node=event.node, quantity=event.quantity
            )
            self.events.append(replen)

    def get_node_metrics(self, node_id: str) -> Dict[str, Any]:
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        n = self.nodes[node_id]
        fill_rate = (1 - n["total_stockouts"] / max(n["total_demand"], 1e-9))
        return {
            "node": node_id,
            "final_inventory": round(n["inventory"], 4),
            "total_demand": round(n["total_demand"], 4),
            "total_stockouts": round(n["total_stockouts"], 4),
            "fill_rate": round(fill_rate, 4),
            "total_holding_cost": round(n["total_holding_cost"], 4),
            "total_stockout_cost": round(n["total_stockout_cost"], 4),
            "total_cost": round(n["total_holding_cost"] + n["total_stockout_cost"], 4),
        }

    def get_event_log(self, event_type: Optional[str] = None) -> List[Dict[str, Any]]:
        events = self.events
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        return [
            {"time": e.time, "type": e.event_type, "node": e.node,
             "quantity": e.quantity, "metadata": e.metadata}
            for e in events
        ]


# ---------------------------------------------------------------------------
# 4. ComponentAllocationOptimiser
# ---------------------------------------------------------------------------

@dataclass
class Asset:
    asset_id: str
    asset_type: str
    criticality: float         # 0–1, higher = more critical
    current_component_health: float  # 0–1, 1.0 = new
    downtime_cost_per_day: float


@dataclass
class Component:
    component_id: str
    component_type: str
    condition: float           # 0–1, health of this component
    compatible_asset_types: List[str]


@dataclass
class AllocationDecision:
    asset_id: str
    component_id: str
    priority_score: float
    expected_downtime_reduction_days: float


class ComponentAllocationOptimiser:
    """
    Allocates available components to fleet assets to minimise total expected
    downtime cost. Uses priority-based greedy allocation.
    """

    def __init__(self):
        self.assets: Dict[str, Asset] = {}
        self.components: Dict[str, Component] = {}
        self._allocation_log: List[AllocationDecision] = []

    def register_asset(self, asset_id: str, asset_type: str,
                       criticality: float, current_component_health: float,
                       downtime_cost_per_day: float):
        if not 0.0 <= criticality <= 1.0:
            raise ValueError("criticality must be in [0, 1]")
        if not 0.0 <= current_component_health <= 1.0:
            raise ValueError("current_component_health must be in [0, 1]")
        if downtime_cost_per_day < 0:
            raise ValueError("downtime_cost_per_day must be >= 0")
        self.assets[asset_id] = Asset(
            asset_id=asset_id, asset_type=asset_type,
            criticality=criticality, current_component_health=current_component_health,
            downtime_cost_per_day=downtime_cost_per_day
        )

    def register_component(self, component_id: str, component_type: str,
                           condition: float, compatible_asset_types: List[str]):
        if not 0.0 <= condition <= 1.0:
            raise ValueError("condition must be in [0, 1]")
        if not compatible_asset_types:
            raise ValueError("compatible_asset_types must not be empty")
        self.components[component_id] = Component(
            component_id=component_id, component_type=component_type,
            condition=condition, compatible_asset_types=compatible_asset_types
        )

    def _compute_priority_score(self, asset: Asset, component: Component) -> float:
        """
        Priority = criticality * downtime_cost * (improvement in component health)
        improvement = component.condition - asset.current_component_health
        Only positive improvements are valid allocations.
        """
        improvement = component.condition - asset.current_component_health
        if improvement <= 0:
            return -1.0
        return asset.criticality * asset.downtime_cost_per_day * improvement

    def optimise_allocation(self) -> List[AllocationDecision]:
        """
        Greedy priority-based allocation:
        Sort (asset, component) pairs by priority score descending.
        Assign greedily — each asset and component used at most once.
        """
        candidates: List[Tuple[float, str, str]] = []
        for aid, asset in self.assets.items():
            for cid, comp in self.components.items():
                if asset.asset_type in comp.compatible_asset_types:
                    score = self._compute_priority_score(asset, comp)
                    if score > 0:
                        candidates.append((score, aid, cid))

        candidates.sort(key=lambda x: -x[0])

        allocated_assets: set = set()
        allocated_components: set = set()
        decisions: List[AllocationDecision] = []

        for score, aid, cid in candidates:
            if aid in allocated_assets or cid in allocated_components:
                continue
            asset = self.assets[aid]
            comp = self.components[cid]
            improvement = comp.condition - asset.current_component_health
            # Estimate downtime reduction: improvement * baseline_failure_rate (simplified as 1 - health)
            failure_risk = 1 - asset.current_component_health
            downtime_reduction = failure_risk * improvement * 5.0  # 5 days max potential
            decision = AllocationDecision(
                asset_id=aid,
                component_id=cid,
                priority_score=round(score, 4),
                expected_downtime_reduction_days=round(downtime_reduction, 4),
            )
            decisions.append(decision)
            allocated_assets.add(aid)
            allocated_components.add(cid)

        self._allocation_log = decisions
        return decisions

    def get_allocation_summary(self) -> Dict[str, Any]:
        if not self._allocation_log:
            return {"allocations": 0, "total_expected_downtime_reduction_days": 0.0}
        total_reduction = sum(d.expected_downtime_reduction_days for d in self._allocation_log)
        return {
            "allocations": len(self._allocation_log),
            "total_expected_downtime_reduction_days": round(total_reduction, 4),
            "avg_priority_score": round(
                sum(d.priority_score for d in self._allocation_log) / len(self._allocation_log), 4
            ),
            "decisions": [
                {
                    "asset": d.asset_id,
                    "component": d.component_id,
                    "priority_score": d.priority_score,
                    "expected_downtime_reduction_days": d.expected_downtime_reduction_days,
                }
                for d in self._allocation_log
            ],
        }

    def get_unallocated_assets(self) -> List[str]:
        allocated = {d.asset_id for d in self._allocation_log}
        return [aid for aid in self.assets if aid not in allocated]

    def get_unallocated_components(self) -> List[str]:
        allocated = {d.component_id for d in self._allocation_log}
        return [cid for cid in self.components if cid not in allocated]


# ---------------------------------------------------------------------------
# 5. OperationalScenarioAnalyser
# ---------------------------------------------------------------------------

@dataclass
class Scenario:
    name: str
    parameters: Dict[str, float]
    kpis: Dict[str, float] = field(default_factory=dict)
    notes: str = ""


class OperationalScenarioAnalyser:
    """
    Sensitivity analysis and scenario comparison for OR solutions.
    Supports parameter perturbation, KPI tracking, and scenario ranking.
    """

    def __init__(self, baseline_name: str = "baseline"):
        self.baseline_name = baseline_name
        self.scenarios: Dict[str, Scenario] = {}
        self._sensitivity_results: Dict[str, Any] = {}

    def register_scenario(self, name: str, parameters: Dict[str, float],
                          notes: str = "") -> Scenario:
        s = Scenario(name=name, parameters=dict(parameters), notes=notes)
        self.scenarios[name] = s
        return s

    def log_kpi(self, scenario_name: str, kpi_name: str, value: float):
        if scenario_name not in self.scenarios:
            raise KeyError(f"Scenario '{scenario_name}' not registered")
        self.scenarios[scenario_name].kpis[kpi_name] = value

    def run_sensitivity_analysis(self, parameter: str, kpi: str,
                                 perturbation_pcts: Optional[List[float]] = None
                                 ) -> Dict[str, Any]:
        """
        One-at-a-time sensitivity: varies `parameter` across scenarios,
        observes change in `kpi`. Computes elasticity = %ΔKPI / %Δparam.
        """
        if perturbation_pcts is None:
            perturbation_pcts = [-20.0, -10.0, 0.0, 10.0, 20.0]

        # Collect (param_value, kpi_value) from scenarios that have both
        data_points: List[Tuple[float, float]] = []
        for s in self.scenarios.values():
            if parameter in s.parameters and kpi in s.kpis:
                data_points.append((s.parameters[parameter], s.kpis[kpi]))

        if len(data_points) < 2:
            return {"error": f"Not enough data points for sensitivity on {parameter}/{kpi}"}

        data_points.sort(key=lambda x: x[0])
        param_vals = [p for p, _ in data_points]
        kpi_vals = [k for _, k in data_points]

        # Simple linear regression for elasticity estimation
        n = len(data_points)
        mean_p = sum(param_vals) / n
        mean_k = sum(kpi_vals) / n
        cov = sum((param_vals[i] - mean_p) * (kpi_vals[i] - mean_k) for i in range(n))
        var_p = sum((p - mean_p) ** 2 for p in param_vals)
        slope = cov / var_p if var_p > 1e-12 else 0.0
        intercept = mean_k - slope * mean_p

        # Elasticity at mean point (arc elasticity)
        elasticity = (slope * mean_p / mean_k) if abs(mean_k) > 1e-12 else 0.0

        result = {
            "parameter": parameter,
            "kpi": kpi,
            "data_points": data_points,
            "slope": round(slope, 6),
            "intercept": round(intercept, 6),
            "elasticity": round(elasticity, 6),
            "interpretation": (
                "elastic" if abs(elasticity) > 1.0
                else "inelastic" if abs(elasticity) < 1.0
                else "unit_elastic"
            ),
        }
        self._sensitivity_results[f"{parameter}_{kpi}"] = result
        return result

    def rank_scenarios(self, kpi: str, lower_is_better: bool = True) -> List[Dict[str, Any]]:
        """Rank all scenarios by a given KPI."""
        ranked = []
        for s in self.scenarios.values():
            if kpi in s.kpis:
                ranked.append({"scenario": s.name, "value": s.kpis[kpi], "parameters": s.parameters})
        ranked.sort(key=lambda x: x["value"], reverse=not lower_is_better)
        for i, r in enumerate(ranked):
            r["rank"] = i + 1
        return ranked

    def compare_to_baseline(self, scenario_name: str, kpi: str) -> Dict[str, Any]:
        """Compare a scenario's KPI to the baseline scenario."""
        if self.baseline_name not in self.scenarios:
            raise KeyError(f"Baseline scenario '{self.baseline_name}' not registered")
        if scenario_name not in self.scenarios:
            raise KeyError(f"Scenario '{scenario_name}' not registered")
        baseline_val = self.scenarios[self.baseline_name].kpis.get(kpi)
        scenario_val = self.scenarios[scenario_name].kpis.get(kpi)
        if baseline_val is None or scenario_val is None:
            raise ValueError(f"KPI '{kpi}' not found in both scenarios")
        delta = scenario_val - baseline_val
        pct_change = (delta / abs(baseline_val) * 100.0) if abs(baseline_val) > 1e-12 else 0.0
        return {
            "scenario": scenario_name,
            "baseline": self.baseline_name,
            "kpi": kpi,
            "baseline_value": round(baseline_val, 6),
            "scenario_value": round(scenario_val, 6),
            "delta": round(delta, 6),
            "pct_change": round(pct_change, 4),
        }

    def get_pareto_frontier(self, kpi_1: str, kpi_2: str,
                            minimize_kpi_1: bool = True,
                            minimize_kpi_2: bool = True) -> List[Dict[str, Any]]:
        """Find Pareto-optimal scenarios for two KPIs."""
        candidates = []
        for s in self.scenarios.values():
            if kpi_1 in s.kpis and kpi_2 in s.kpis:
                candidates.append({
                    "scenario": s.name,
                    "kpi_1": s.kpis[kpi_1],
                    "kpi_2": s.kpis[kpi_2],
                })
        pareto = []
        for c in candidates:
            dominated = False
            for other in candidates:
                if other["scenario"] == c["scenario"]:
                    continue
                # Check if 'other' dominates 'c'
                better_k1 = (other["kpi_1"] <= c["kpi_1"]) if minimize_kpi_1 else (other["kpi_1"] >= c["kpi_1"])
                better_k2 = (other["kpi_2"] <= c["kpi_2"]) if minimize_kpi_2 else (other["kpi_2"] >= c["kpi_2"])
                strictly_k1 = (other["kpi_1"] < c["kpi_1"]) if minimize_kpi_1 else (other["kpi_1"] > c["kpi_1"])
                strictly_k2 = (other["kpi_2"] < c["kpi_2"]) if minimize_kpi_2 else (other["kpi_2"] > c["kpi_2"])
                if better_k1 and better_k2 and (strictly_k1 or strictly_k2):
                    dominated = True
                    break
            if not dominated:
                pareto.append(c)
        return pareto

    def get_summary(self) -> Dict[str, Any]:
        return {
            "scenarios": len(self.scenarios),
            "scenario_names": list(self.scenarios.keys()),
            "sensitivity_analyses_run": len(self._sensitivity_results),
        }

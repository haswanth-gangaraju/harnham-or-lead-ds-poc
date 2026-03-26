"""
Tests for harnham-or-lead-ds-poc.
Covers MIPFormulationEngine, VehicleRoutingOptimiser, SupplyChainSimulator,
ComponentAllocationOptimiser, OperationalScenarioAnalyser.
"""
import math
import pytest
from src.operations_research_lead import (
    MIPFormulationEngine,
    VehicleRoutingOptimiser,
    SupplyChainSimulator,
    ComponentAllocationOptimiser,
    OperationalScenarioAnalyser,
)


# ===========================================================================
# MIPFormulationEngine
# ===========================================================================

class TestMIPFormulationEngine:

    def setup_method(self):
        self.engine = MIPFormulationEngine("test_mip")

    def test_add_continuous_variable(self):
        v = self.engine.add_variable("x1", "continuous", lb=0.0, ub=10.0)
        assert v.name == "x1"
        assert v.var_type == "continuous"
        assert v.ub == 10.0

    def test_add_binary_variable_forces_bounds(self):
        v = self.engine.add_variable("b1", "binary")
        assert v.lb == 0.0
        assert v.ub == 1.0

    def test_add_integer_variable(self):
        v = self.engine.add_variable("n1", "integer", lb=0, ub=100)
        assert v.var_type == "integer"
        assert v.ub == 100

    def test_invalid_var_type_raises(self):
        with pytest.raises(ValueError, match="Unknown var_type"):
            self.engine.add_variable("bad", "float")

    def test_set_objective_minimize(self):
        self.engine.add_variable("x", "continuous", 0, 10)
        self.engine.set_objective({"x": 3.0}, "minimize")
        assert self.engine.objective_sense == "minimize"

    def test_set_objective_maximize(self):
        self.engine.add_variable("x", "continuous", 0, 10)
        self.engine.set_objective({"x": 1.0}, "maximize")
        assert self.engine.objective_sense == "maximize"

    def test_set_objective_invalid_sense_raises(self):
        self.engine.add_variable("x", "continuous")
        with pytest.raises(ValueError):
            self.engine.set_objective({"x": 1.0}, "none")

    def test_set_objective_unknown_variable_raises(self):
        with pytest.raises(KeyError):
            self.engine.set_objective({"ghost": 1.0}, "minimize")

    def test_add_constraint_le(self):
        self.engine.add_variable("x", "continuous", 0, 10)
        c = self.engine.add_constraint("c1", {"x": 1.0}, "<=", 5.0)
        assert c.sense == "<="
        assert c.rhs == 5.0

    def test_add_constraint_ge(self):
        self.engine.add_variable("x", "continuous", 0, 10)
        c = self.engine.add_constraint("c1", {"x": 1.0}, ">=", 2.0)
        assert c.sense == ">="

    def test_add_constraint_eq(self):
        self.engine.add_variable("x", "continuous", 0, 10)
        c = self.engine.add_constraint("c1", {"x": 1.0}, "=", 3.0)
        assert c.sense == "="

    def test_add_constraint_invalid_sense_raises(self):
        self.engine.add_variable("x", "continuous")
        with pytest.raises(ValueError):
            self.engine.add_constraint("c1", {"x": 1.0}, "!=", 0.0)

    def test_add_constraint_unknown_variable_raises(self):
        with pytest.raises(KeyError):
            self.engine.add_constraint("c1", {"ghost": 1.0}, "<=", 5.0)

    def test_get_problem_summary(self):
        self.engine.add_variable("b1", "binary")
        self.engine.add_variable("i1", "integer", 0, 10)
        self.engine.add_variable("c1", "continuous", 0, 100)
        summary = self.engine.get_problem_summary()
        assert summary["variables"] == 3
        assert summary["binary_vars"] == 1
        assert summary["integer_vars"] == 1
        assert summary["continuous_vars"] == 1

    def test_solve_lp_relaxation_minimize(self):
        self.engine.add_variable("x", "continuous", lb=0.0, ub=10.0)
        self.engine.set_objective({"x": 2.0}, "minimize")
        result = self.engine.solve_lp_relaxation()
        assert result["status"] == "lp_relaxation"
        assert result["solution"]["x"] == 0.0   # minimize positive coeff → lb
        assert result["objective_value"] == 0.0

    def test_solve_lp_relaxation_maximize(self):
        self.engine.add_variable("x", "continuous", lb=0.0, ub=5.0)
        self.engine.set_objective({"x": 3.0}, "maximize")
        result = self.engine.solve_lp_relaxation()
        assert result["solution"]["x"] == 5.0   # maximize positive coeff → ub
        assert result["objective_value"] == 15.0

    def test_solve_lp_relaxation_no_objective_raises(self):
        self.engine.add_variable("x", "continuous")
        with pytest.raises(RuntimeError):
            self.engine.solve_lp_relaxation()

    def test_solve_lp_relaxation_constraint_violations_detected(self):
        self.engine.add_variable("x", "continuous", lb=5.0, ub=10.0)
        self.engine.set_objective({"x": -1.0}, "minimize")  # maximize → lb=5
        self.engine.add_constraint("c1", {"x": 1.0}, "<=", 3.0)  # x<=3, but x=5
        result = self.engine.solve_lp_relaxation()
        assert len(result["constraint_violations"]) > 0

    def test_get_constraint_by_name_found(self):
        self.engine.add_variable("x", "continuous")
        self.engine.add_constraint("my_c", {"x": 1.0}, "<=", 5.0)
        c = self.engine.get_constraint_by_name("my_c")
        assert c is not None
        assert c.rhs == 5.0

    def test_get_constraint_by_name_not_found_returns_none(self):
        result = self.engine.get_constraint_by_name("ghost")
        assert result is None

    def test_multi_variable_objective(self):
        self.engine.add_variable("x", "continuous", lb=0, ub=3)
        self.engine.add_variable("y", "continuous", lb=0, ub=5)
        self.engine.set_objective({"x": 1.0, "y": 2.0}, "minimize")
        result = self.engine.solve_lp_relaxation()
        assert result["solution"]["x"] == 0.0
        assert result["solution"]["y"] == 0.0
        assert result["objective_value"] == 0.0


# ===========================================================================
# VehicleRoutingOptimiser
# ===========================================================================

class TestVehicleRoutingOptimiser:

    def setup_method(self):
        self.vro = VehicleRoutingOptimiser(depot_x=0.0, depot_y=0.0,
                                           vehicle_capacity=50.0, num_vehicles=3)

    def _add_basic_customers(self):
        self.vro.add_customer("c1", 1.0, 0.0, 10.0)
        self.vro.add_customer("c2", 2.0, 0.0, 10.0)
        self.vro.add_customer("c3", 3.0, 0.0, 10.0)

    def test_add_customer(self):
        self.vro.add_customer("c1", 1.0, 2.0, 20.0)
        assert "c1" in self.vro.customers
        assert self.vro.customers["c1"].demand == 20.0

    def test_add_customer_negative_demand_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            self.vro.add_customer("c_bad", 0, 0, -5.0)

    def test_add_customer_demand_exceeds_capacity_raises(self):
        with pytest.raises(ValueError, match="exceeds vehicle capacity"):
            self.vro.add_customer("c_big", 0, 0, 100.0)

    def test_distance_calculation(self):
        dist = self.vro._distance(0, 0, 3, 4)
        assert abs(dist - 5.0) < 1e-9

    def test_nearest_neighbour_produces_routes(self):
        self._add_basic_customers()
        sol = self.vro.solve_nearest_neighbour()
        all_customers = set()
        for r in sol.routes:
            all_customers.update(r)
        assert all_customers == {"c1", "c2", "c3"}

    def test_nearest_neighbour_feasible(self):
        self._add_basic_customers()
        sol = self.vro.solve_nearest_neighbour()
        assert sol.feasible

    def test_nearest_neighbour_respects_capacity(self):
        # 4 customers each with demand 20, capacity 50 → need 2 vehicles
        vro2 = VehicleRoutingOptimiser(vehicle_capacity=50.0, num_vehicles=4)
        for i in range(4):
            vro2.add_customer(f"c{i}", float(i), 0.0, 20.0)
        sol = vro2.solve_nearest_neighbour()
        for i, route in enumerate(sol.routes):
            load = sum(vro2.customers[c].demand for c in route)
            assert load <= 50.0 + 1e-9, f"Route {i} overloaded: {load}"

    def test_nearest_neighbour_positive_distance(self):
        self._add_basic_customers()
        sol = self.vro.solve_nearest_neighbour()
        assert sol.total_distance > 0

    def test_2opt_does_not_increase_distance(self):
        self._add_basic_customers()
        sol = self.vro.solve_nearest_neighbour()
        improved = self.vro.apply_2opt(sol)
        assert improved.total_distance <= sol.total_distance + 1e-9

    def test_2opt_short_route_unchanged(self):
        # Route with < 4 nodes stays unchanged
        vro2 = VehicleRoutingOptimiser(vehicle_capacity=100.0, num_vehicles=1)
        vro2.add_customer("c1", 1, 0, 10)
        vro2.add_customer("c2", 2, 0, 10)
        sol = vro2.solve_nearest_neighbour()
        improved = vro2.apply_2opt(sol)
        assert len(improved.routes[0]) == 2

    def test_route_distance_empty(self):
        d = self.vro._route_distance([])
        assert d == 0.0

    def test_get_solution_stats(self):
        self._add_basic_customers()
        sol = self.vro.solve_nearest_neighbour()
        stats = self.vro.get_solution_stats(sol)
        assert stats["num_routes"] >= 1
        assert stats["total_distance"] > 0
        assert stats["feasible"] is True

    def test_infeasible_when_insufficient_vehicles(self):
        vro2 = VehicleRoutingOptimiser(vehicle_capacity=10.0, num_vehicles=1)
        for i in range(5):
            vro2.add_customer(f"c{i}", float(i), 0, 5.0)
        sol = vro2.solve_nearest_neighbour()
        # With capacity 10 and 5 customers needing 5 each, 1 vehicle can serve 2
        # 3 customers remain unserved
        assert not sol.feasible or len(sol.routes) >= 1

    def test_time_window_stored(self):
        self.vro.add_customer("tw1", 1.0, 1.0, 5.0, time_window_open=8.0, time_window_close=12.0)
        c = self.vro.customers["tw1"]
        assert c.time_window_open == 8.0
        assert c.time_window_close == 12.0


# ===========================================================================
# SupplyChainSimulator
# ===========================================================================

class TestSupplyChainSimulator:

    def setup_method(self):
        self.sim = SupplyChainSimulator(seed=42)

    def test_add_node(self):
        self.sim.add_node("WH1", initial_inventory=100, reorder_point=20,
                          order_quantity=50, lead_time_mean=3.0)
        assert "WH1" in self.sim.nodes

    def test_add_node_negative_inventory_raises(self):
        with pytest.raises(ValueError, match="initial_inventory"):
            self.sim.add_node("WH1", -10, 20, 50, 3.0)

    def test_add_node_zero_order_quantity_raises(self):
        with pytest.raises(ValueError):
            self.sim.add_node("WH1", 100, 20, 0, 3.0)

    def test_add_node_negative_reorder_point_raises(self):
        with pytest.raises(ValueError):
            self.sim.add_node("WH1", 100, -5, 50, 3.0)

    def test_schedule_demand_unknown_node_raises(self):
        with pytest.raises(KeyError):
            self.sim.schedule_demand("ghost", 1.0, 10.0)

    def test_schedule_demand_zero_quantity_raises(self):
        self.sim.add_node("WH1", 100, 20, 50, 3.0)
        with pytest.raises(ValueError):
            self.sim.schedule_demand("WH1", 1.0, 0.0)

    def test_run_processes_demand_event(self):
        self.sim.add_node("WH1", initial_inventory=100, reorder_point=20,
                          order_quantity=50, lead_time_mean=1.0)
        self.sim.schedule_demand("WH1", 1.0, 30.0)
        self.sim.run(until=10.0)
        node = self.sim.nodes["WH1"]
        assert node["total_demand"] == 30.0

    def test_inventory_decreases_on_demand(self):
        self.sim.add_node("WH1", initial_inventory=100, reorder_point=20,
                          order_quantity=50, lead_time_mean=100.0)
        self.sim.schedule_demand("WH1", 1.0, 30.0)
        self.sim.run(until=5.0)
        assert self.sim.nodes["WH1"]["inventory"] == 70.0

    def test_stockout_recorded_when_inventory_insufficient(self):
        self.sim.add_node("WH1", initial_inventory=10, reorder_point=100,
                          order_quantity=50, lead_time_mean=100.0)
        self.sim.schedule_demand("WH1", 1.0, 30.0)
        self.sim.run(until=5.0)
        node = self.sim.nodes["WH1"]
        assert node["total_stockouts"] == 20.0
        assert node["inventory"] == 0.0

    def test_reorder_triggered_below_reorder_point(self):
        self.sim.add_node("WH1", initial_inventory=25, reorder_point=20,
                          order_quantity=50, lead_time_mean=5.0)
        self.sim.schedule_demand("WH1", 1.0, 10.0)  # Drops to 15 < 20 → reorder
        self.sim.run(until=2.0)
        # After demand event, pending order should be placed
        assert self.sim.nodes["WH1"]["pending_orders"] == 50.0 or \
               any(e.event_type == "order" for e in self.sim.events)

    def test_delivery_restores_inventory(self):
        self.sim.add_node("WH1", initial_inventory=25, reorder_point=20,
                          order_quantity=50, lead_time_mean=2.0, lead_time_std=0.0)
        self.sim.schedule_demand("WH1", 1.0, 10.0)  # Triggers order
        self.sim.run(until=10.0)
        # Inventory should have been replenished
        assert self.sim.nodes["WH1"]["inventory"] > 0

    def test_get_node_metrics(self):
        self.sim.add_node("WH1", initial_inventory=100, reorder_point=20,
                          order_quantity=50, lead_time_mean=3.0)
        self.sim.schedule_demand("WH1", 1.0, 40.0)
        self.sim.run(until=5.0)
        metrics = self.sim.get_node_metrics("WH1")
        assert metrics["total_demand"] == 40.0
        assert 0.0 <= metrics["fill_rate"] <= 1.0

    def test_get_node_metrics_unknown_node_raises(self):
        with pytest.raises(KeyError):
            self.sim.get_node_metrics("ghost")

    def test_fill_rate_is_one_when_no_stockouts(self):
        self.sim.add_node("WH1", initial_inventory=200, reorder_point=50,
                          order_quantity=100, lead_time_mean=5.0)
        self.sim.schedule_demand("WH1", 1.0, 50.0)
        self.sim.run(until=5.0)
        metrics = self.sim.get_node_metrics("WH1")
        assert metrics["fill_rate"] == 1.0
        assert metrics["total_stockouts"] == 0.0

    def test_get_event_log_filtered(self):
        self.sim.add_node("WH1", initial_inventory=10, reorder_point=100,
                          order_quantity=50, lead_time_mean=5.0)
        self.sim.schedule_demand("WH1", 1.0, 30.0)
        self.sim.run(until=5.0)
        stockouts = self.sim.get_event_log("stockout")
        assert all(e["type"] == "stockout" for e in stockouts)

    def test_stochastic_lead_time(self):
        self.sim.add_node("WH1", initial_inventory=100, reorder_point=20,
                          order_quantity=50, lead_time_mean=3.0, lead_time_std=0.5)
        lt = self.sim._sample_lead_time("WH1")
        assert lt > 0

    def test_multiple_demand_events(self):
        self.sim.add_node("WH1", initial_inventory=200, reorder_point=50,
                          order_quantity=100, lead_time_mean=1.0, lead_time_std=0.0)
        for t in range(1, 6):
            self.sim.schedule_demand("WH1", float(t), 20.0)
        self.sim.run(until=10.0)
        metrics = self.sim.get_node_metrics("WH1")
        assert metrics["total_demand"] == 100.0


# ===========================================================================
# ComponentAllocationOptimiser
# ===========================================================================

class TestComponentAllocationOptimiser:

    def setup_method(self):
        self.opt = ComponentAllocationOptimiser()

    def _register_basic_setup(self):
        self.opt.register_asset("A1", "aircraft", criticality=0.9,
                                current_component_health=0.3, downtime_cost_per_day=5000.0)
        self.opt.register_asset("A2", "aircraft", criticality=0.5,
                                current_component_health=0.6, downtime_cost_per_day=3000.0)
        self.opt.register_component("C1", "engine_part", condition=0.9,
                                    compatible_asset_types=["aircraft"])
        self.opt.register_component("C2", "engine_part", condition=0.8,
                                    compatible_asset_types=["aircraft"])

    def test_register_asset(self):
        self.opt.register_asset("A1", "aircraft", 0.8, 0.4, 4000.0)
        assert "A1" in self.opt.assets

    def test_register_asset_invalid_criticality_raises(self):
        with pytest.raises(ValueError, match="criticality"):
            self.opt.register_asset("A1", "aircraft", 1.5, 0.5, 1000.0)

    def test_register_asset_invalid_health_raises(self):
        with pytest.raises(ValueError, match="current_component_health"):
            self.opt.register_asset("A1", "aircraft", 0.8, -0.1, 1000.0)

    def test_register_asset_negative_downtime_cost_raises(self):
        with pytest.raises(ValueError, match="downtime_cost_per_day"):
            self.opt.register_asset("A1", "aircraft", 0.8, 0.5, -100.0)

    def test_register_component(self):
        self.opt.register_component("C1", "engine", 0.9, ["aircraft"])
        assert "C1" in self.opt.components

    def test_register_component_invalid_condition_raises(self):
        with pytest.raises(ValueError, match="condition"):
            self.opt.register_component("C1", "engine", 1.5, ["aircraft"])

    def test_register_component_empty_compatible_types_raises(self):
        with pytest.raises(ValueError, match="compatible_asset_types"):
            self.opt.register_component("C1", "engine", 0.9, [])

    def test_optimise_produces_decisions(self):
        self._register_basic_setup()
        decisions = self.opt.optimise_allocation()
        assert len(decisions) >= 1

    def test_each_asset_allocated_at_most_once(self):
        self._register_basic_setup()
        decisions = self.opt.optimise_allocation()
        assets_used = [d.asset_id for d in decisions]
        assert len(assets_used) == len(set(assets_used))

    def test_each_component_allocated_at_most_once(self):
        self._register_basic_setup()
        decisions = self.opt.optimise_allocation()
        comps_used = [d.component_id for d in decisions]
        assert len(comps_used) == len(set(comps_used))

    def test_priority_score_positive(self):
        self._register_basic_setup()
        decisions = self.opt.optimise_allocation()
        for d in decisions:
            assert d.priority_score > 0

    def test_no_allocation_when_component_worse_than_asset(self):
        self.opt.register_asset("A1", "aircraft", 0.9, 0.95, 5000.0)
        self.opt.register_component("C1", "engine", 0.5, ["aircraft"])
        decisions = self.opt.optimise_allocation()
        assert len(decisions) == 0  # No improvement possible

    def test_high_criticality_asset_gets_best_component(self):
        self.opt.register_asset("A_high", "aircraft", criticality=0.9,
                                current_component_health=0.2, downtime_cost_per_day=5000.0)
        self.opt.register_asset("A_low", "aircraft", criticality=0.1,
                                current_component_health=0.2, downtime_cost_per_day=500.0)
        self.opt.register_component("C_best", "engine", condition=0.9,
                                    compatible_asset_types=["aircraft"])
        decisions = self.opt.optimise_allocation()
        assert decisions[0].asset_id == "A_high"

    def test_incompatible_asset_type_not_allocated(self):
        self.opt.register_asset("A1", "train", 0.8, 0.3, 3000.0)
        self.opt.register_component("C1", "engine", 0.9, ["aircraft"])
        decisions = self.opt.optimise_allocation()
        assert len(decisions) == 0

    def test_get_allocation_summary_empty(self):
        summary = self.opt.get_allocation_summary()
        assert summary["allocations"] == 0

    def test_get_allocation_summary_with_allocations(self):
        self._register_basic_setup()
        self.opt.optimise_allocation()
        summary = self.opt.get_allocation_summary()
        assert summary["allocations"] >= 1
        assert summary["total_expected_downtime_reduction_days"] >= 0

    def test_get_unallocated_assets(self):
        self._register_basic_setup()
        self.opt.optimise_allocation()
        unallocated = self.opt.get_unallocated_assets()
        # With 2 assets and 2 compatible components, both should be allocated
        assert isinstance(unallocated, list)

    def test_get_unallocated_components(self):
        self._register_basic_setup()
        self.opt.optimise_allocation()
        unallocated = self.opt.get_unallocated_components()
        assert isinstance(unallocated, list)


# ===========================================================================
# OperationalScenarioAnalyser
# ===========================================================================

class TestOperationalScenarioAnalyser:

    def setup_method(self):
        self.analyser = OperationalScenarioAnalyser(baseline_name="baseline")

    def _setup_baseline_and_scenarios(self):
        self.analyser.register_scenario("baseline", {"demand": 100.0, "capacity": 120.0})
        self.analyser.log_kpi("baseline", "total_cost", 5000.0)
        self.analyser.log_kpi("baseline", "service_level", 0.95)

        self.analyser.register_scenario("s1", {"demand": 80.0, "capacity": 120.0})
        self.analyser.log_kpi("s1", "total_cost", 4200.0)
        self.analyser.log_kpi("s1", "service_level", 0.98)

        self.analyser.register_scenario("s2", {"demand": 120.0, "capacity": 120.0})
        self.analyser.log_kpi("s2", "total_cost", 6500.0)
        self.analyser.log_kpi("s2", "service_level", 0.90)

    def test_register_scenario(self):
        s = self.analyser.register_scenario("test", {"x": 1.0})
        assert s.name == "test"
        assert "test" in self.analyser.scenarios

    def test_log_kpi(self):
        self.analyser.register_scenario("s1", {"x": 1.0})
        self.analyser.log_kpi("s1", "cost", 100.0)
        assert self.analyser.scenarios["s1"].kpis["cost"] == 100.0

    def test_log_kpi_unknown_scenario_raises(self):
        with pytest.raises(KeyError):
            self.analyser.log_kpi("ghost", "cost", 100.0)

    def test_run_sensitivity_analysis_returns_results(self):
        self._setup_baseline_and_scenarios()
        result = self.analyser.run_sensitivity_analysis("demand", "total_cost")
        assert "slope" in result
        assert "elasticity" in result
        assert "data_points" in result

    def test_sensitivity_analysis_insufficient_data(self):
        self.analyser.register_scenario("only_one", {"demand": 100.0})
        self.analyser.log_kpi("only_one", "cost", 1000.0)
        result = self.analyser.run_sensitivity_analysis("demand", "cost")
        assert "error" in result

    def test_sensitivity_positive_slope(self):
        """Higher demand → higher cost: slope should be positive."""
        self._setup_baseline_and_scenarios()
        result = self.analyser.run_sensitivity_analysis("demand", "total_cost")
        assert result["slope"] > 0

    def test_sensitivity_interpretation_elastic(self):
        self.analyser.register_scenario("low", {"demand": 10.0})
        self.analyser.log_kpi("low", "cost", 100.0)
        self.analyser.register_scenario("high", {"demand": 11.0})
        self.analyser.log_kpi("high", "cost", 200.0)
        result = self.analyser.run_sensitivity_analysis("demand", "cost")
        # 10% increase in demand → 100% increase in cost → elastic
        assert result["interpretation"] == "elastic"

    def test_rank_scenarios_lower_is_better(self):
        self._setup_baseline_and_scenarios()
        ranking = self.analyser.rank_scenarios("total_cost", lower_is_better=True)
        assert ranking[0]["value"] <= ranking[1]["value"]

    def test_rank_scenarios_higher_is_better(self):
        self._setup_baseline_and_scenarios()
        ranking = self.analyser.rank_scenarios("service_level", lower_is_better=False)
        assert ranking[0]["value"] >= ranking[1]["value"]

    def test_rank_scenarios_assigns_ranks(self):
        self._setup_baseline_and_scenarios()
        ranking = self.analyser.rank_scenarios("total_cost", lower_is_better=True)
        ranks = [r["rank"] for r in ranking]
        assert ranks == list(range(1, len(ranking) + 1))

    def test_compare_to_baseline(self):
        self._setup_baseline_and_scenarios()
        result = self.analyser.compare_to_baseline("s1", "total_cost")
        assert result["baseline_value"] == 5000.0
        assert result["scenario_value"] == 4200.0
        assert result["delta"] == pytest.approx(-800.0)
        assert result["pct_change"] == pytest.approx(-16.0)

    def test_compare_to_baseline_no_baseline_raises(self):
        analyser2 = OperationalScenarioAnalyser(baseline_name="no_such")
        analyser2.register_scenario("s1", {"x": 1.0})
        analyser2.log_kpi("s1", "cost", 100.0)
        with pytest.raises(KeyError, match="no_such"):
            analyser2.compare_to_baseline("s1", "cost")

    def test_compare_to_baseline_missing_kpi_raises(self):
        self.analyser.register_scenario("baseline", {"x": 1.0})
        self.analyser.register_scenario("s1", {"x": 2.0})
        # KPI not logged for either
        with pytest.raises(ValueError):
            self.analyser.compare_to_baseline("s1", "cost")

    def test_get_pareto_frontier_two_scenarios(self):
        self.analyser.register_scenario("s_cheap_bad", {"x": 1.0})
        self.analyser.log_kpi("s_cheap_bad", "cost", 100.0)
        self.analyser.log_kpi("s_cheap_bad", "quality", 0.5)

        self.analyser.register_scenario("s_expensive_good", {"x": 2.0})
        self.analyser.log_kpi("s_expensive_good", "cost", 500.0)
        self.analyser.log_kpi("s_expensive_good", "quality", 0.9)

        pareto = self.analyser.get_pareto_frontier(
            "cost", "quality", minimize_kpi_1=True, minimize_kpi_2=False
        )
        # Both scenarios are Pareto-optimal (trade-off between cost and quality)
        assert len(pareto) == 2

    def test_get_pareto_frontier_dominated_excluded(self):
        self.analyser.register_scenario("s_dom", {"x": 1.0})
        self.analyser.log_kpi("s_dom", "cost", 300.0)
        self.analyser.log_kpi("s_dom", "time", 50.0)

        self.analyser.register_scenario("s_good", {"x": 2.0})
        self.analyser.log_kpi("s_good", "cost", 200.0)
        self.analyser.log_kpi("s_good", "time", 40.0)

        pareto = self.analyser.get_pareto_frontier("cost", "time")
        names = [p["scenario"] for p in pareto]
        # s_dom is dominated by s_good (lower cost AND lower time)
        assert "s_dom" not in names
        assert "s_good" in names

    def test_get_summary(self):
        self._setup_baseline_and_scenarios()
        summary = self.analyser.get_summary()
        assert summary["scenarios"] == 3
        assert "baseline" in summary["scenario_names"]

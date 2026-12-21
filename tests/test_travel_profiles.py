"""Per-vehicle travel profiles: model semantics, validation, and solver-specific behavior."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests._limits import NEXTROUTE_TIME_LIMIT, pyvrp_options
from tests.toy_instances import build_travel_profile_shortcut
from vrp_model import (
    TRAVEL_COST_INF,
    Feature,
    Model,
    Route,
    Solution,
    SolverCapabilityError,
    TravelEdgeAttrs,
    ValidationError,
)
from vrp_model.core.travel_edges import TravelEdgesMap
from vrp_model.io.vrplib_write import write_vrplib_instance

try:
    import pyvrp  # noqa: F401

    from vrp_model.solvers.pyvrp import PyVRPSolver

    _PYVRP_INSTALLED = True
except ModuleNotFoundError:
    _PYVRP_INSTALLED = False

try:
    import nextroute  # noqa: F401

    from vrp_model.solvers.nextroute import NextrouteSolver

    _NEXTROUTE_INSTALLED = True
except ModuleNotFoundError:
    _NEXTROUTE_INSTALLED = False


def _line_model() -> Model:
    """Depot at 0, jobs at x=3 and x=7 (Euclidean default map)."""
    m = Model()
    m.add_depot(location=(0.0, 0.0))
    m.add_job(1, location=(3.0, 0.0), label="a")
    m.add_job(1, location=(7.0, 0.0), label="b")
    return m


class TestTravelProfileApi(unittest.TestCase):
    def test_add_and_assign(self) -> None:
        m = _line_model()
        d = next(m.depots)
        truck = m.add_travel_profile(label="truck")
        v0 = m.add_vehicle(10, d)
        v1 = m.add_vehicle(10, d, travel_profile=truck)
        self.assertIsNone(v0.travel_profile)
        tp = v1.travel_profile
        assert tp is not None
        self.assertEqual(tp.index, truck.index)
        self.assertEqual(tp.label, "truck")
        self.assertEqual([p.label for p in m.travel_profiles], ["truck"])
        v0.travel_profile = truck
        self.assertIsNotNone(v0.travel_profile)
        v0.travel_profile = None
        self.assertIsNone(v0.travel_profile)

    def test_edges_go_to_the_profile_only(self) -> None:
        m = _line_model()
        d = next(m.depots)
        a = next(m.jobs)
        truck = m.add_travel_profile()
        m.update_travel_edge(d, a, duration=9, profile=truck)
        m.update_travel_edge(d, a, distance=4, profile=truck)
        self.assertEqual(m.travel_edges, {})
        self.assertEqual(truck.travel_edges, {(0, 1): TravelEdgeAttrs(distance=4, duration=9)})
        m.set_travel_edges({(1, 0): TravelEdgeAttrs(distance=1)}, profile=truck)
        self.assertEqual(list(truck.travel_edges), [(1, 0)])
        m.clear_travel_edges(profile=truck)
        self.assertEqual(truck.travel_edges, {})

    def test_set_travel_edges_with_own_snapshot(self) -> None:
        m = _line_model()
        truck = m.add_travel_profile()
        edges: TravelEdgesMap = {(0, 1): TravelEdgeAttrs(distance=1, duration=1)}
        m.set_travel_edges(edges, profile=truck)
        m.set_travel_edges(m._travel_profiles[truck.index].edges, profile=truck)
        self.assertEqual(truck.travel_edges, edges)

    def test_foreign_profile_rejected(self) -> None:
        m = _line_model()
        other = Model()
        foreign = other.add_travel_profile()
        d = next(m.depots)
        with self.assertRaises(ValidationError):
            m.add_vehicle(10, d, travel_profile=foreign)
        with self.assertRaises(ValidationError):
            m.update_travel_edge(d, next(m.jobs), distance=1, profile=foreign)
        v = m.add_vehicle(10, d)
        with self.assertRaises(ValidationError):
            v.travel_profile = foreign


class TestOverlaySemantics(unittest.TestCase):
    def test_unset_field_falls_back_to_euclidean_default(self) -> None:
        m = _line_model()
        truck = m.add_travel_profile()
        m.update_travel_edge(next(m.depots), next(m.jobs), duration=30, profile=truck)
        p = truck.index
        self.assertEqual(m._directed_travel_duration(0, 1, p), 30)
        self.assertEqual(m._directed_travel_distance(0, 1, p), 3)
        # Arcs the profile does not store use the default map.
        self.assertEqual(m._directed_travel_duration(1, 0, p), 3)
        self.assertEqual(m._directed_travel_duration(0, 1), 3)

    def test_unset_field_falls_back_to_explicit_default(self) -> None:
        m = Model()
        d = m.add_depot()
        j = m.add_job(1)
        m.update_travel_edge(d, j, distance=10, duration=20)
        truck = m.add_travel_profile()
        m.update_travel_edge(d, j, distance=15, profile=truck)
        p = truck.index
        self.assertEqual(m._directed_travel_distance(0, 1, p), 15)
        self.assertEqual(m._directed_travel_duration(0, 1, p), 20)
        # Missing in both maps: unreachable, as for the default map alone.
        self.assertEqual(m._directed_travel_distance(1, 0, p), TRAVEL_COST_INF)

    def test_profile_can_add_an_arc_missing_from_default(self) -> None:
        m = Model()
        d = m.add_depot()
        j = m.add_job(1)
        m.update_travel_edge(d, j, distance=10, duration=10)
        truck = m.add_travel_profile()
        m.update_travel_edge(j, d, distance=4, duration=4, profile=truck)
        self.assertEqual(m._directed_travel_distance(1, 0), TRAVEL_COST_INF)
        self.assertEqual(m._directed_travel_distance(1, 0, truck.index), 4)

    def test_solution_cost_and_feasibility_use_vehicle_profile(self) -> None:
        m = _line_model()
        d = next(m.depots)
        a, b = list(m.jobs)
        truck = m.add_travel_profile()
        m.update_travel_edge(d, a, distance=TRAVEL_COST_INF, profile=truck)
        m.update_travel_edge(a, b, distance=1, profile=truck)
        car = m.add_vehicle(10, d, label="car")
        lorry = m.add_vehicle(10, d, label="lorry", travel_profile=truck)
        m.validate()

        m._solution = Solution(routes=[Route(vehicle=car, start_depot=d, end_depot=d, jobs=[a, b])])
        self.assertTrue(m.is_solution_feasible())
        self.assertEqual(m.solution_cost(), 3 + 4 + 7)

        m._solution = Solution(
            routes=[Route(vehicle=lorry, start_depot=d, end_depot=d, jobs=[a, b])],
        )
        self.assertFalse(m.is_solution_feasible())

        m._solution = Solution(
            routes=[Route(vehicle=lorry, start_depot=d, end_depot=d, jobs=[b, a])],
        )
        self.assertTrue(m.is_solution_feasible())
        self.assertEqual(m.solution_travel_distance(), 7 + 4 + 3)


class TestTravelProfileFeatures(unittest.TestCase):
    def test_detected_only_when_a_vehicle_uses_a_profile(self) -> None:
        m = _line_model()
        d = next(m.depots)
        truck = m.add_travel_profile()
        m.add_vehicle(10, d)
        self.assertNotIn(Feature.TRAVEL_PROFILES, m.detect_features())
        self.assertNotIn(Feature.HETEROGENEOUS_FLEET, m.detect_features())
        m.add_vehicle(10, d, travel_profile=truck)
        self.assertIn(Feature.TRAVEL_PROFILES, m.detect_features())
        self.assertIn(Feature.HETEROGENEOUS_FLEET, m.detect_features())


class TestTravelProfileValidation(unittest.TestCase):
    def test_negative_cost_rejected(self) -> None:
        m = _line_model()
        d = next(m.depots)
        truck = m.add_travel_profile()
        m.add_vehicle(10, d, travel_profile=truck)
        m.update_travel_edge(d, next(m.jobs), distance=-1, profile=truck)
        with self.assertRaises(ValidationError):
            m.validate()

    def test_unknown_profile_index_rejected(self) -> None:
        m = _line_model()
        v = m.add_vehicle(10, next(m.depots))
        m._vehicles[v.index].travel_profile = 3
        with self.assertRaises(ValidationError):
            m.validate()

    def test_valid_model_passes(self) -> None:
        build_travel_profile_shortcut()

    def test_vrplib_write_rejects_profiles(self) -> None:
        m = build_travel_profile_shortcut()
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValidationError):
            write_vrplib_instance(Path(tmp) / "x.vrp", m)


@unittest.skipUnless(_PYVRP_INSTALLED, "pyvrp extra not installed")
class TestPyVRPTravelProfiles(unittest.TestCase):
    def test_profiles_combine_with_skills(self) -> None:
        m = _line_model()
        d = next(m.depots)
        a = next(m.jobs)
        a.skills_required = {1}
        truck = m.add_travel_profile()
        m.update_travel_edge(d, a, distance=1, duration=1, profile=truck)
        m.add_vehicle(10, d, skills={1})
        m.add_vehicle(10, d, skills=set())
        m.add_vehicle(10, d, skills={1}, travel_profile=truck)
        m.add_vehicle(10, d, skills=set(), travel_profile=truck)
        m.add_vehicle(10, d, skills={1, 2}, travel_profile=truck)
        m.validate()
        data = PyVRPSolver(pyvrp_options()).build_solver_model(m)
        # (default, unrestricted), (default, blocked), (truck, unrestricted), (truck, blocked)
        self.assertEqual(data.num_profiles, 4)
        self.assertEqual([data.vehicle_type(i).profile for i in range(5)], [0, 1, 2, 3, 2])
        # Location 1 is job "a": the truck profile overrides depot -> a.
        self.assertEqual(int(data.distance_matrix(0)[0, 1]), 3)
        self.assertEqual(int(data.distance_matrix(2)[0, 1]), 1)


@unittest.skipUnless(_NEXTROUTE_INSTALLED, "nextroute extra not installed")
class TestNextrouteTravelProfiles(unittest.TestCase):
    def test_distance_differences_rejected(self) -> None:
        m = build_travel_profile_shortcut()
        with self.assertRaises(SolverCapabilityError):
            NextrouteSolver({"time_limit": NEXTROUTE_TIME_LIMIT}).solve(m)


if __name__ == "__main__":
    unittest.main()

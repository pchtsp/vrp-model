"""vrp_model: canonical VRP modeling API (solver-agnostic core)."""

from vrp_model.core.errors import (
    MappingError,
    SolutionUnavailableError,
    SolverCapabilityError,
    SolverNotInstalledError,
    ValidationError,
    VRPModelError,
)
from vrp_model.core.kinds import NodeKind
from vrp_model.core.model import Feature, Model, SolveStatus
from vrp_model.core.solution import Route, Solution
from vrp_model.core.time_window_flex import TimeWindowFlex
from vrp_model.core.travel_edges import TRAVEL_COST_INF, TravelEdgeAttrs, TravelEdgesMap
from vrp_model.core.views import (
    Depot,
    Job,
    JobGroup,
    PickupDelivery,
    TravelProfile,
    Vehicle,
    VehicleGroup,
)
from vrp_model.solvers.base import Solver
from vrp_model.solvers.options import (
    GAP_ABS,
    GAP_REL,
    LOG_PATH,
    MAX_ITERATIONS,
    MISSING_ARC_DISTANCE,
    MISSING_ARC_DURATION,
    MSG,
    OMIT_UNREACHABLE_ARCS,
    SEED,
    TIME_LIMIT,
    SolverOptions,
    default_solver_options,
    merge_solver_options,
)
from vrp_model.solvers.status import SolutionStatus, SolverStopReason

__all__ = [
    "Depot",
    "Feature",
    "GAP_ABS",
    "GAP_REL",
    "Job",
    "JobGroup",
    "PickupDelivery",
    "LOG_PATH",
    "MappingError",
    "MSG",
    "Model",
    "NodeKind",
    "Route",
    "Solution",
    "SolveStatus",
    "TIME_LIMIT",
    "TimeWindowFlex",
    "TRAVEL_COST_INF",
    "TravelEdgeAttrs",
    "TravelEdgesMap",
    "TravelProfile",
    "MAX_ITERATIONS",
    "MISSING_ARC_DISTANCE",
    "MISSING_ARC_DURATION",
    "OMIT_UNREACHABLE_ARCS",
    "SEED",
    "Solver",
    "SolverOptions",
    "SolverCapabilityError",
    "SolutionStatus",
    "SolutionUnavailableError",
    "SolverNotInstalledError",
    "SolverStopReason",
    "ValidationError",
    "VRPModelError",
    "Vehicle",
    "VehicleGroup",
    "default_solver_options",
    "merge_solver_options",
]

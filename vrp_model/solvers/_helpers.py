"""Shared helpers for solver adapters (internal)."""

from __future__ import annotations

from vrp_model.core.kinds import NodeKind
from vrp_model.core.model import Model, SolveStatus
from vrp_model.core.solution import Solution
from vrp_model.core.travel_edges import TRAVEL_COST_INF
from vrp_model.solvers.status import SolutionStatus, SolverStopReason
from vrp_model.validation.tags import job_tag, vehicle_tag


def is_model_travel_inf(value: int) -> bool:
    """True when ``value`` is the canonical model unreachable-arc sentinel."""
    return value >= TRAVEL_COST_INF


def solver_travel_int(
    raw: int,
    *,
    override: int | None,
    backend_default: int,
) -> int:
    """Map a model leg cost to an int the backend matrix accepts.

    When ``raw`` is unreachable in the model, use ``override`` if set, else
    ``backend_default`` (each solver's previous hard-coded cap).
    """
    if is_model_travel_inf(raw):
        return int(override) if override is not None else int(backend_default)
    return int(raw)


def solver_travel_float(
    raw: int,
    *,
    override: int | None,
    backend_default: float,
) -> float:
    """Same as :func:`solver_travel_int` but for float matrix backends."""
    if is_model_travel_inf(raw):
        return float(override) if override is not None else float(backend_default)
    return float(raw)


def should_add_explicit_edge(
    model: Model,
    u: int,
    v: int,
    *,
    omit_unreachable: bool,
) -> bool:
    """Whether explicit-edge backends (e.g. PyVRP ``add_edge``) should create ``(u, v)``.

    When ``omit_unreachable`` is false, every directed pair is added. When true, skip arcs
    without usable distance, or without usable duration when time windows are not active.
    """
    if not omit_unreachable:
        return True
    if is_model_travel_inf(model._directed_travel_distance(u, v)):
        return False
    return not is_model_travel_inf(model._directed_travel_duration(u, v))


def used_travel_profiles(model: Model) -> list[int | None]:
    """Distinct travel profiles referenced by vehicles; ``None`` (default map) first.

    Order is otherwise by first use, so adapters build one matrix pair per entry.
    """
    seen: dict[int | None, None] = {}
    if any(v.travel_profile is None for v in model._vehicles):
        seen[None] = None
    for v in model._vehicles:
        seen.setdefault(v.travel_profile, None)
    return list(seen)


def depot_node_ids_ordered(model: Model) -> list[int]:
    return [i for i, row in enumerate(model._nodes) if row.kind == NodeKind.DEPOT]


def job_node_ids_ordered(model: Model) -> list[int]:
    return [i for i, row in enumerate(model._nodes) if row.kind == NodeKind.JOB]


def max_capacity_dims(model: Model, *, min_dims: int = 1) -> int:
    d = min_dims
    for v in model._vehicles:
        d = max(d, len(v.capacity))
    for row in model._nodes:
        if row.kind == NodeKind.JOB:
            d = max(d, len(row.as_job().demand))
    return d


def pad_vec(vec: list[int], dims: int) -> list[int]:
    out = list(vec)
    while len(out) < dims:
        out.append(0)
    return out[:dims]


def empty_instance_solution_status(
    solver_name: str,
    *,
    iterations: int | None = None,
) -> SolutionStatus:
    """Return status for a model with no jobs (trivial feasible empty solution)."""
    return SolutionStatus(
        mapped_status=SolveStatus.FEASIBLE,
        solver_name=solver_name,
        wall_time_seconds=0.0,
        optimality_gap=None,
        solver_reported_cost=0.0,
        stop_reason=SolverStopReason.COMPLETED,
        solution_found=True,
        iterations=iterations,
        error_message=None,
        solver_status="",
    )


def skill_violations(model: Model, solution: Solution) -> list[tuple[int, int]]:
    """Return ``(vehicle index, job node id)`` pairs a route serves without the required skills.

    Backends that express vehicle-job compatibility as a prohibitive arc cost rather than a
    hard constraint (PyVRP routing profiles, OR-Tools capped transits) can return a route
    that still serves an incompatible job when no cheaper assignment exists. Callers use this
    to downgrade such a result instead of reporting it as feasible.
    """
    out: list[tuple[int, int]] = []
    for route in solution.routes:
        vskills = model._vehicles[route.vehicle._idx].skills
        for job in route.jobs:
            req = model._nodes[job.node_id].as_job().skills_required
            if req and not req <= vskills:
                out.append((route.vehicle._idx, job.node_id))
    return out


def skill_violation_message(model: Model, violations: list[tuple[int, int]]) -> str:
    """One-line summary of :func:`skill_violations` output, listing the first few pairs."""
    shown = ", ".join(
        f"{job_tag(model, nid)} on {vehicle_tag(model, vi)}" for vi, nid in violations[:5]
    )
    more = f" (+{len(violations) - 5} more)" if len(violations) > 5 else ""
    return (
        f"solver assigned {len(violations)} job(s) to vehicles "
        f"lacking required skills: {shown}{more}"
    )

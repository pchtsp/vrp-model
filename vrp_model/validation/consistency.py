"""Layer 2: indices and references are internally consistent."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vrp_model.core.errors import ValidationError
from vrp_model.core.kinds import NodeKind
from vrp_model.core.travel_edges import validate_travel_edges, validate_travel_edges_time_windows
from vrp_model.validation import job_compatibility, job_groups, vehicle_groups
from vrp_model.validation.tags import vehicle_tag

if TYPE_CHECKING:
    from vrp_model.core.model import Model


def validate(model: Model) -> None:
    """Check depots, PD refs, travel edges and profiles, job groups, job types, vehicle groups."""
    n_nodes = len(model._nodes)

    for vi, v in enumerate(model._vehicles):
        tag = vehicle_tag(model, vi)
        sd = v.start_depot_node_id
        if sd < 0 or sd >= n_nodes or model._nodes[sd].kind != NodeKind.DEPOT:
            raise ValidationError(f"vehicle {tag} has invalid start_depot node id")
        end_nid = v.end_depot_node_id
        if end_nid is not None and (
            end_nid < 0 or end_nid >= n_nodes or model._nodes[end_nid].kind != NodeKind.DEPOT
        ):
            raise ValidationError(f"vehicle {tag} has invalid end_depot node id")

    pickup_ids = {pd.pickup_job_node_id for pd in model._pickup_deliveries}
    delivery_ids = {pd.delivery_job_node_id for pd in model._pickup_deliveries}
    overlap = pickup_ids & delivery_ids
    if overlap:
        bad = next(iter(overlap))
        raise ValidationError(
            f"job node id {bad} cannot be both pickup and delivery in pickup_delivery pairs",
        )

    seen_pairs: set[tuple[int, int]] = set()
    for pd in model._pickup_deliveries:
        pickup = pd.pickup_job_node_id
        delivery = pd.delivery_job_node_id
        if pickup < 0 or pickup >= n_nodes or model._nodes[pickup].kind != NodeKind.JOB:
            raise ValidationError(f"pickup_delivery references invalid pickup job node id {pickup}")
        if delivery < 0 or delivery >= n_nodes or model._nodes[delivery].kind != NodeKind.JOB:
            raise ValidationError(
                f"pickup_delivery references invalid delivery job node id {delivery}",
            )
        if pickup == delivery:
            raise ValidationError("pickup and delivery jobs must differ")
        key = (pickup, delivery)
        if key in seen_pairs:
            raise ValidationError(f"duplicate pickup_delivery pair {pickup} -> {delivery}")
        seen_pairs.add(key)

    n_profiles = len(model._travel_profiles)
    for vi, v in enumerate(model._vehicles):
        tp = v.travel_profile
        if tp is not None and (tp < 0 or tp >= n_profiles):
            raise ValidationError(
                f"vehicle {vehicle_tag(model, vi)} references unknown travel profile {tp}",
            )
    for prof in model._travel_profiles:
        validate_travel_edges(n_nodes, prof.edges)

    if model._travel_edges:
        validate_travel_edges(len(model._nodes), model._travel_edges)
        from vrp_model.core.model import Feature

        require_duration = Feature.TIME_WINDOWS in model.detect_features()
        # If time windows are active, every edge with distance must also set duration.
        if require_duration:
            validate_travel_edges_time_windows(model._travel_edges)

    job_groups.validate(model)
    job_compatibility.validate(model)
    vehicle_groups.validate(model)

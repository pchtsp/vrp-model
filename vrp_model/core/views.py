"""Lightweight proxies over Model storage (no copied state)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vrp_model.core.errors import ValidationError
from vrp_model.core.kinds import NodeKind
from vrp_model.core.records import JobNodeRecord
from vrp_model.core.storage import normalize_load, skills_to_frozen
from vrp_model.core.time_window_flex import TimeWindowFlex
from vrp_model.core.travel_edges import TravelEdgesMap

if TYPE_CHECKING:
    from vrp_model.core.model import Model


class JobGroup:
    """View of one mutually exclusive job group stored on :class:`~vrp_model.core.model.Model`."""

    __slots__ = ("_model", "_index")

    def __init__(self, model: Model, index: int) -> None:
        if index < 0 or index >= len(model._job_groups):
            raise ValidationError("job group index is out of range for this model")
        self._model = model
        self._index = index

    @property
    def index(self) -> int:
        """Index of this group in :attr:`~vrp_model.core.model.Model.job_groups` order."""
        return self._index

    @property
    def member_jobs(self) -> list[Job]:
        """Jobs in this group (same order as registration)."""
        g = self._model._job_groups[self._index]
        return [Job(self._model, nid) for nid in g.member_job_node_ids]

    @property
    def skip_penalty(self) -> int | None:
        """``None`` → mandatory group (exactly one member served); else optional skip cost."""
        return self._model._job_groups[self._index].skip_penalty


class VehicleGroup:
    """View of one vehicle group stored on :class:`~vrp_model.core.model.Model`."""

    __slots__ = ("_model", "_index")

    def __init__(self, model: Model, index: int) -> None:
        if index < 0 or index >= len(model._vehicle_groups):
            raise ValidationError("vehicle group index is out of range for this model")
        self._model = model
        self._index = index

    @property
    def index(self) -> int:
        """Index of this group in :attr:`~vrp_model.core.model.Model.vehicle_groups` order."""
        return self._index

    @property
    def member_vehicles(self) -> list[Vehicle]:
        """Vehicles in this group (same order as registration)."""
        g = self._model._vehicle_groups[self._index]
        return [Vehicle(self._model, vi) for vi in g.member_vehicle_indices]

    @property
    def max_active(self) -> int:
        """Most members of this group that may run a route at once."""
        return self._model._vehicle_groups[self._index].max_active


class PickupDelivery:
    """View of one pickup–delivery pair stored on :class:`~vrp_model.core.model.Model`."""

    __slots__ = ("_model", "_index")

    def __init__(self, model: Model, index: int) -> None:
        if index < 0 or index >= len(model._pickup_deliveries):
            raise ValidationError("pickup-delivery index is out of range for this model")
        self._model = model
        self._index = index

    @property
    def index(self) -> int:
        """Index of this pair in :attr:`~vrp_model.core.model.Model.pickup_deliveries` order."""
        return self._index

    @property
    def pickup(self) -> Job:
        """Pickup job view."""
        rec = self._model._pickup_deliveries[self._index]
        return Job(self._model, rec.pickup_job_node_id)

    @property
    def delivery(self) -> Job:
        """Delivery job view."""
        rec = self._model._pickup_deliveries[self._index]
        return Job(self._model, rec.delivery_job_node_id)


class Depot:
    """Read/write view of a depot row in :class:`~vrp_model.core.model.Model` storage."""

    __slots__ = ("_model", "_node_id")

    def __init__(self, model: Model, node_id: int) -> None:
        self._model = model
        if node_id < 0 or node_id >= len(model._nodes):
            raise ValidationError("depot node_id is out of range for this model")
        if model._nodes[node_id].kind != NodeKind.DEPOT:
            raise ValidationError("node_id does not refer to a depot")
        self._node_id = node_id

    @property
    def node_id(self) -> int:
        return self._node_id

    @property
    def label(self) -> str | None:
        return self._model._nodes[self._node_id].label

    @label.setter
    def label(self, value: str | None) -> None:
        self._model._nodes[self._node_id].label = value

    @property
    def location(self) -> tuple[float, float] | None:
        loc = self._model._nodes[self._node_id].location
        if loc is None:
            return None
        return (float(loc[0]), float(loc[1]))

    @location.setter
    def location(self, value: tuple[float, float] | None) -> None:
        if value is None:
            self._model._nodes[self._node_id].location = None
        else:
            self._model._nodes[self._node_id].location = (
                float(value[0]),
                float(value[1]),
            )


class Vehicle:
    """Read/write view of one vehicle row (capacity, depots, skills, time window)."""

    __slots__ = ("_model", "_idx")

    def __init__(self, model: Model, idx: int) -> None:
        self._model = model
        if idx < 0 or idx >= len(model._vehicles):
            raise ValidationError("vehicle index is out of range for this model")
        self._idx = idx

    @property
    def index(self) -> int:
        """Index of this vehicle in :attr:`~vrp_model.core.model.Model.vehicles` order."""
        return self._idx

    @property
    def label(self) -> str | None:
        return self._model._vehicles[self._idx].label

    @label.setter
    def label(self, value: str | None) -> None:
        self._model._vehicles[self._idx].label = value

    @property
    def capacity(self) -> list[int]:
        return self._model._vehicles[self._idx].capacity

    @capacity.setter
    def capacity(self, value: int | list[int]) -> None:
        self._model._vehicles[self._idx].capacity = normalize_load(value)

    @property
    def start_depot(self) -> Depot:
        nid = self._model._vehicles[self._idx].start_depot_node_id
        return Depot(self._model, nid)

    @start_depot.setter
    def start_depot(self, value: Depot) -> None:
        if value._model is not self._model:
            raise ValidationError("depot must belong to this model")
        self._model._vehicles[self._idx].start_depot_node_id = value.node_id

    @property
    def end_depot(self) -> Depot:
        rec = self._model._vehicles[self._idx]
        end_nid = rec.end_depot_node_id
        if end_nid is None:
            return Depot(self._model, rec.start_depot_node_id)
        return Depot(self._model, end_nid)

    @end_depot.setter
    def end_depot(self, value: Depot | None) -> None:
        if value is None:
            self._model._vehicles[self._idx].end_depot_node_id = None
        else:
            if value._model is not self._model:
                raise ValidationError("depot must belong to this model")
            self._model._vehicles[self._idx].end_depot_node_id = value.node_id

    @property
    def skills(self) -> frozenset[int]:
        return self._model._vehicles[self._idx].skills

    @skills.setter
    def skills(self, value: set[int] | frozenset[int]) -> None:
        self._model._vehicles[self._idx].skills = skills_to_frozen(value)

    @property
    def time_window(self) -> tuple[int, int] | None:
        return self._model._vehicles[self._idx].time_window

    @time_window.setter
    def time_window(self, value: tuple[int, int] | None) -> None:
        self._model._vehicles[self._idx].time_window = value

    @property
    def time_window_flex(self) -> TimeWindowFlex | None:
        return self._model._vehicles[self._idx].time_window_flex

    @time_window_flex.setter
    def time_window_flex(self, value: TimeWindowFlex | None) -> None:
        self._model._vehicles[self._idx].time_window_flex = value

    @property
    def fixed_use_cost(self) -> int:
        return self._model._vehicles[self._idx].fixed_use_cost

    @fixed_use_cost.setter
    def fixed_use_cost(self, value: int) -> None:
        self._model._vehicles[self._idx].fixed_use_cost = int(value)

    @property
    def max_route_distance(self) -> int | None:
        return self._model._vehicles[self._idx].max_route_distance

    @max_route_distance.setter
    def max_route_distance(self, value: int | None) -> None:
        self._model._vehicles[self._idx].max_route_distance = value

    @property
    def max_route_time(self) -> int | None:
        return self._model._vehicles[self._idx].max_route_time

    @max_route_time.setter
    def max_route_time(self, value: int | None) -> None:
        self._model._vehicles[self._idx].max_route_time = value

    @property
    def max_route_overtime(self) -> int | None:
        return self._model._vehicles[self._idx].max_route_overtime

    @max_route_overtime.setter
    def max_route_overtime(self, value: int | None) -> None:
        self._model._vehicles[self._idx].max_route_overtime = value

    @property
    def route_overtime_unit_cost(self) -> int:
        return self._model._vehicles[self._idx].route_overtime_unit_cost

    @route_overtime_unit_cost.setter
    def route_overtime_unit_cost(self, value: int) -> None:
        self._model._vehicles[self._idx].route_overtime_unit_cost = int(value)

    @property
    def max_slack_time(self) -> int | None:
        return self._model._vehicles[self._idx].max_slack_time

    @max_slack_time.setter
    def max_slack_time(self, value: int | None) -> None:
        self._model._vehicles[self._idx].max_slack_time = value

    @property
    def travel_profile(self) -> TravelProfile | None:
        """Travel profile this vehicle uses, or ``None`` for the default travel map."""
        idx = self._model._vehicles[self._idx].travel_profile
        if idx is None:
            return None
        return TravelProfile(self._model, idx)

    @travel_profile.setter
    def travel_profile(self, value: TravelProfile | None) -> None:
        if value is None:
            self._model._vehicles[self._idx].travel_profile = None
            return
        if value._model is not self._model:
            raise ValidationError("travel profile must belong to this model")
        self._model._vehicles[self._idx].travel_profile = value.index


class TravelProfile:
    """View of one per-vehicle travel overlay stored on :class:`~vrp_model.core.model.Model`.

    Edges stored on a profile override the default travel map field by field; arcs and
    fields the profile leaves unset fall back to the default map.
    """

    __slots__ = ("_model", "_index")

    def __init__(self, model: Model, index: int) -> None:
        if index < 0 or index >= len(model._travel_profiles):
            raise ValidationError("travel profile index is out of range for this model")
        self._model = model
        self._index = index

    @property
    def index(self) -> int:
        """Index of this profile in :attr:`~vrp_model.core.model.Model.travel_profiles` order."""
        return self._index

    @property
    def label(self) -> str | None:
        return self._model._travel_profiles[self._index].label

    @label.setter
    def label(self, value: str | None) -> None:
        self._model._travel_profiles[self._index].label = value

    @property
    def travel_edges(self) -> TravelEdgesMap:
        """Snapshot of this profile's overlay edges (shallow copy)."""
        return dict(self._model._travel_profiles[self._index].edges)


class Job:
    """Read/write view of a customer / stop row (demand, location, time window, skills, prize)."""

    __slots__ = ("_model", "_node_id")

    def __init__(self, model: Model, node_id: int) -> None:
        self._model = model
        if node_id < 0 or node_id >= len(model._nodes):
            raise ValidationError("job node_id is out of range for this model")
        if model._nodes[node_id].kind != NodeKind.JOB:
            raise ValidationError("node_id does not refer to a job")
        self._node_id = node_id

    def _job_row(self) -> JobNodeRecord:
        return self._model._nodes[self._node_id].as_job()

    @property
    def node_id(self) -> int:
        return self._node_id

    @property
    def label(self) -> str | None:
        return self._job_row().label

    @label.setter
    def label(self, value: str | None) -> None:
        self._job_row().label = value

    @property
    def location(self) -> tuple[float, float] | None:
        loc = self._job_row().location
        if loc is None:
            return None
        return (float(loc[0]), float(loc[1]))

    @location.setter
    def location(self, value: tuple[float, float] | None) -> None:
        if value is None:
            self._job_row().location = None
        else:
            self._job_row().location = (float(value[0]), float(value[1]))

    @property
    def demand(self) -> list[int]:
        return self._job_row().demand

    @demand.setter
    def demand(self, value: int | list[int]) -> None:
        self._job_row().demand = normalize_load(value)

    @property
    def service_time(self) -> int:
        return self._job_row().service_time

    @service_time.setter
    def service_time(self, value: int) -> None:
        self._job_row().service_time = int(value)

    @property
    def time_window(self) -> tuple[int, int] | None:
        return self._job_row().time_window

    @time_window.setter
    def time_window(self, value: tuple[int, int] | None) -> None:
        self._job_row().time_window = value

    @property
    def time_window_flex(self) -> TimeWindowFlex | None:
        return self._job_row().time_window_flex

    @time_window_flex.setter
    def time_window_flex(self, value: TimeWindowFlex | None) -> None:
        self._job_row().time_window_flex = value

    @property
    def skills_required(self) -> frozenset[int]:
        return self._job_row().skills_required

    @skills_required.setter
    def skills_required(self, value: set[int] | frozenset[int]) -> None:
        self._job_row().skills_required = skills_to_frozen(value)

    @property
    def job_type(self) -> int | None:
        return self._job_row().job_type

    @job_type.setter
    def job_type(self, value: int | None) -> None:
        self._job_row().job_type = value

    @property
    def prize(self) -> float | None:
        return self._job_row().prize

    @prize.setter
    def prize(self, value: float | None) -> None:
        self._job_row().prize = value

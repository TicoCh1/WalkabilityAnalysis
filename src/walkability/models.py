"""Canonical, deliberately small data contract for prepared pedestrian graphs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any


class ValidationError(ValueError):
    """An input, cache, or model is incompatible with this computation."""


def finite(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValidationError(f"{name} must be a number, not a boolean")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a finite number") from exc
    if not math.isfinite(result) or (result <= 0 if positive else result < 0):
        qualifier = "positive" if positive else "non-negative"
        raise ValidationError(f"{name} must be finite and {qualifier}")
    return result


def canonical(value: Any) -> str:
    """Exact, inspectable semantic snapshot. This is not a hash."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class Node:
    node_id: str
    x: float
    y: float
    level: str


@dataclass(frozen=True)
class Edge:
    edge_id: str
    physical_edge_id: str
    from_node: str
    to_node: str
    length_m: float
    speed_mps: float
    entry_delay_s: float
    allowed: bool
    kind: str


@dataclass(frozen=True)
class Origin:
    origin_id: str
    node_id: str = ""
    edge_id: str = ""
    fraction: float | None = None
    access_time_s: float = 0.0


@dataclass(frozen=True)
class POI:
    poi_id: str
    category: str
    opportunity: float


@dataclass(frozen=True)
class Entrance:
    entrance_id: str
    poi_id: str
    node_id: str
    access_time_s: float


@dataclass(frozen=True)
class RoutingProfile:
    profile_id: str = "physical-time"
    version: str = "1"
    speed_multiplier: float = 1.0
    delay_multiplier: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoutingProfile:
        allowed = {"profile_id", "version", "speed_multiplier", "delay_multiplier"}
        if set(data) - allowed:
            raise ValidationError(f"Unknown routing profile fields: {sorted(set(data) - allowed)}")
        if not isinstance(data.get("profile_id"), str) or not data["profile_id"].strip():
            raise ValidationError("Routing profile needs a non-empty profile_id")
        if not isinstance(data.get("version"), str) or not data["version"].strip():
            raise ValidationError("Routing profile needs a non-empty string version")
        return cls(data["profile_id"], data["version"],
                   finite(data.get("speed_multiplier", 1), "speed_multiplier", positive=True),
                   finite(data.get("delay_multiplier", 1), "delay_multiplier"))

    def movement_time(self, edge: Edge) -> float:
        speed = edge.speed_mps * self.speed_multiplier
        if not math.isfinite(speed) or speed <= 0:
            raise ValidationError(f"Profile produces invalid speed for {edge.edge_id}")
        return edge.length_m / speed

    def delay(self, edge: Edge) -> float:
        return edge.entry_delay_s * self.delay_multiplier

    def edge_time(self, edge: Edge) -> float:
        return self.movement_time(edge) + self.delay(edge)


@dataclass(frozen=True)
class ScorePolicy:
    policy_id: str
    threshold_s: float
    decay: str
    category_weights: dict[str, float]
    half_life_s: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScorePolicy:
        allowed = {"policy_id", "threshold_s", "decay", "category_weights", "half_life_s"}
        if set(data) - allowed:
            raise ValidationError(f"Unknown scoring fields: {sorted(set(data) - allowed)}")
        if not isinstance(data.get("policy_id"), str) or not data["policy_id"].strip():
            raise ValidationError("Scoring policy needs a non-empty policy_id")
        decay = data.get("decay")
        if decay not in {"flat", "linear", "exponential"}:
            raise ValidationError("decay must be flat, linear, or exponential")
        weights = data.get("category_weights")
        if not isinstance(weights, dict) or not weights:
            raise ValidationError("category_weights must be a non-empty object")
        if any(not isinstance(k, str) or not k.strip() for k in weights):
            raise ValidationError("Category names must be non-empty strings")
        half_life = data.get("half_life_s")
        if half_life is not None:
            half_life = finite(half_life, "half_life_s", positive=True)
        if decay == "exponential" and half_life is None:
            raise ValidationError("exponential decay requires half_life_s")
        return cls(data["policy_id"], finite(data.get("threshold_s"), "threshold_s", positive=True),
                   decay, {k: finite(v, f"weight[{k}]") for k, v in weights.items()}, half_life)

    def decay_value(self, seconds: float) -> float:
        if seconds > self.threshold_s:
            return 0.0
        if self.decay == "flat":
            return 1.0
        if self.decay == "linear":
            return max(0.0, 1.0 - seconds / self.threshold_s)
        return math.exp(-math.log(2) * seconds / self.half_life_s)


@dataclass
class Dataset:
    manifest: dict[str, Any]
    nodes: dict[str, Node]
    edges: dict[str, Edge]
    origins: dict[str, Origin]
    pois: dict[str, POI]
    entrances: dict[str, Entrance]

    def network_snapshot(self) -> str:
        return canonical({
            "schema_version": self.manifest["schema_version"],
            "dataset_id": self.manifest["dataset_id"],
            "network_version": self.manifest["network_version"],
            "crs": self.manifest["crs"], "coordinate_units": self.manifest["coordinate_units"],
            "nodes": [asdict(self.nodes[k]) for k in sorted(self.nodes)],
            "edges": [asdict(self.edges[k]) for k in sorted(self.edges)],
        })

    def origins_snapshot(self) -> str:
        return canonical({"origins_version": self.manifest["origins_version"],
                          "origins": [asdict(self.origins[k]) for k in sorted(self.origins)]})

    def poi_snapshot(self) -> dict[str, Any]:
        return {"poi_version": self.manifest["poi_version"],
                "pois": [asdict(self.pois[k]) for k in sorted(self.pois)],
                "entrances": [asdict(self.entrances[k]) for k in sorted(self.entrances)]}

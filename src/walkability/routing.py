"""Reference bounded Dijkstra and physical-edge interval recovery.

Road geometry is NOT automatically planarized or snapped here. Only supplied
connections can be traversed. Reverse travel requires an explicit reverse arc.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Protocol

from .io import validate_origin
from .models import Dataset, Edge, Origin, RoutingProfile, ValidationError, finite


@dataclass(frozen=True)
class Label:
    time_s: float
    network_distance_m: float
    predecessor_node_id: str | None = None
    via_edge_id: str | None = None


class RoutingBackend(Protocol):
    """Future Pandana/CH/cuGraph adapters must preserve this contract."""
    name: str

    def search(self, origin: Origin, horizon_s: float) -> dict[str, Label]: ...


@dataclass(frozen=True)
class ReachableSegment:
    physical_edge_id: str
    reference_edge_id: str
    start_fraction: float
    end_fraction: float
    reachable_length_m: float


class PedestrianGraph:
    def __init__(self, dataset: Dataset, profile: RoutingProfile):
        self.dataset = dataset
        self.profile = profile
        self.outgoing: dict[str, list[Edge]] = {n: [] for n in dataset.nodes}
        self.physical: dict[str, list[Edge]] = {}
        self.movement: dict[str, float] = {}
        self.delays: dict[str, float] = {}
        for edge in sorted(dataset.edges.values(), key=lambda e: e.edge_id):
            movement, delay = profile.movement_time(edge), profile.delay(edge)
            if not math.isfinite(movement) or movement <= 0 or not math.isfinite(movement + delay):
                raise ValidationError(f"Profile produces invalid time for {edge.edge_id}")
            self.movement[edge.edge_id], self.delays[edge.edge_id] = movement, delay
            self.physical.setdefault(edge.physical_edge_id, []).append(edge)
            if edge.allowed:
                self.outgoing[edge.from_node].append(edge)

    def initial_arcs(self, origin: Origin) -> list[tuple[Edge, float]]:
        if not origin.edge_id or origin.fraction in (0.0, 1.0):
            return []
        selected = self.dataset.edges[origin.edge_id]
        return [(edge, origin.fraction if edge.edge_id == selected.edge_id else 1 - origin.fraction)
                for edge in self.physical[selected.physical_edge_id] if edge.allowed]

    def seeds(self, origin: Origin) -> dict[str, Label]:
        validate_origin(origin, self.dataset)
        if origin.node_id:
            return {origin.node_id: Label(origin.access_time_s, 0.0)}
        edge = self.dataset.edges[origin.edge_id]
        if origin.fraction == 0.0:
            return {edge.from_node: Label(origin.access_time_s, 0.0)}
        if origin.fraction == 1.0:
            return {edge.to_node: Label(origin.access_time_s, 0.0)}
        # An interior origin is already past this edge's ENTRY delay.
        # Entrance/exit delays elsewhere remain fully charged, never prorated.
        return {arc.to_node: Label(origin.access_time_s + (1 - fraction) * self.movement[arc.edge_id],
                                   (1 - fraction) * arc.length_m, None, arc.edge_id)
                for arc, fraction in self.initial_arcs(origin)}

    def reachable_segments(self, origin: Origin, labels: dict[str, Label], threshold_s: float) -> list[ReachableSegment]:
        """Recover ALL reachable physical intervals, not just predecessor-tree edges."""
        finite(threshold_s, "threshold_s", positive=True)
        intervals: dict[str, list[tuple[float, float]]] = {}

        def add(edge: Edge, start: float, end: float):
            if end <= start:
                return
            reference = self.physical[edge.physical_edge_id][0]
            if reference.edge_id != edge.edge_id:
                start, end = 1 - end, 1 - start
            intervals.setdefault(edge.physical_edge_id, []).append((start, end))

        for node_id, label in labels.items():
            if label.time_s > threshold_s:
                continue
            for edge in self.outgoing[node_id]:
                budget = threshold_s - label.time_s - self.delays[edge.edge_id]
                fraction = min(1.0, max(0.0, budget / self.movement[edge.edge_id]))
                add(edge, 0.0, fraction)
        for edge, start in self.initial_arcs(origin):
            budget = max(0.0, threshold_s - origin.access_time_s)
            add(edge, start, min(1.0, start + budget / self.movement[edge.edge_id]))
        result = []
        for physical_id in sorted(intervals):
            merged: list[list[float]] = []
            for start, end in sorted(intervals[physical_id]):
                if merged and start <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end)
                else:
                    merged.append([start, end])
            reference = self.physical[physical_id][0]
            for start, end in merged:
                result.append(ReachableSegment(physical_id, reference.edge_id, start, end,
                                               (end - start) * reference.length_m))
        return result


class DijkstraRouter:
    name = "stdlib-bounded-dijkstra-v1"

    def __init__(self, graph: PedestrianGraph, backend=None):
        self.graph = graph
        self._native = None
        self.backend = backend

    def search(self, origin: Origin, horizon_s: float) -> dict[str, Label]:
        import os
        if (self.backend or os.environ.get('WALKABILITY_ROUTING_BACKEND')) == 'cpp':
            if self._native is None:
                from .engine.router import NativeRouter
                self._native = getattr(self.graph, '_native_router', None)
                if self._native is None:
                    self._native = self.graph._native_router = NativeRouter(self.graph)
            return self._native.search(origin, horizon_s)
        finite(horizon_s, "horizon_s", positive=True)
        labels = {n: label for n, label in self.graph.seeds(origin).items() if label.time_s <= horizon_s}
        queue = [(label.time_s, label.network_distance_m, n) for n, label in labels.items()]
        heapq.heapify(queue)
        while queue:
            time_s, distance, node_id = heapq.heappop(queue)
            current = labels[node_id]
            if (time_s, distance) != (current.time_s, current.network_distance_m):
                continue
            for edge in self.graph.outgoing[node_id]:
                arrival = time_s + self.graph.movement[edge.edge_id] + self.graph.delays[edge.edge_id]
                if arrival > horizon_s:
                    continue
                candidate = Label(arrival, distance + edge.length_m, node_id, edge.edge_id)
                previous = labels.get(edge.to_node)
                if previous is None or (candidate.time_s, candidate.network_distance_m) < (previous.time_s, previous.network_distance_m):
                    labels[edge.to_node] = candidate
                    heapq.heappush(queue, (candidate.time_s, candidate.network_distance_m, edge.to_node))
        return labels

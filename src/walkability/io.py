"""Strict readers for the canonical CSV/JSON interface. No implicit snapping."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from .models import Dataset, Edge, Entrance, Node, Origin, POI, ValidationError, finite


def read_json(path: str | Path) -> dict[str, Any]:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValidationError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=pairs)
    except (ValueError, OSError) as exc:
        raise ValidationError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"{path}: expected a JSON object")
    return data


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def rows(path: Path, required: set[str]):
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = reader.fieldnames or []
            if len(headers) != len(set(headers)):
                raise ValidationError(f"{path.name}: duplicate column names")
            if set(headers) != required:
                raise ValidationError(f"{path.name}: expected columns {sorted(required)}, got {headers}")
            for line, row in enumerate(reader, 2):
                if None in row or any(v is None for v in row.values()):
                    raise ValidationError(f"{path.name}:{line}: malformed CSV row")
                yield {k: v.strip() for k, v in row.items()}
    except OSError as exc:
        raise ValidationError(f"Cannot read {path}: {exc}") from exc


def identifier(value: str, name: str) -> str:
    if not value or any(ord(c) < 32 for c in value):
        raise ValidationError(f"{name}: expected a non-empty identifier without control characters")
    return value


def unique(target: dict, key: str, value: Any, name: str) -> None:
    if key in target:
        raise ValidationError(f"Duplicate {name}: {key}")
    target[key] = value


def coordinate(value: str, name: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise ValidationError(f"{name}: expected a finite coordinate") from exc
    if not math.isfinite(result):
        raise ValidationError(f"{name}: expected a finite coordinate")
    return result


def validate_origin(origin: Origin, dataset: Dataset) -> None:
    identifier(origin.origin_id, "origin_id")
    finite(origin.access_time_s, "access_time_s")
    if bool(origin.node_id) == bool(origin.edge_id):
        raise ValidationError(f"Origin {origin.origin_id}: specify exactly one node_id or edge_id")
    if origin.node_id:
        if origin.node_id not in dataset.nodes or origin.fraction is not None:
            raise ValidationError(f"Origin {origin.origin_id}: invalid node or unexpected fraction")
    else:
        edge = dataset.edges.get(origin.edge_id)
        if edge is None or not edge.allowed:
            raise ValidationError(f"Origin {origin.origin_id}: missing or prohibited edge")
        if origin.fraction is None or not math.isfinite(origin.fraction) or not 0 <= origin.fraction <= 1:
            raise ValidationError(f"Origin {origin.origin_id}: fraction must be in [0, 1]")


def load_dataset(directory: str | Path) -> Dataset:
    root = Path(directory)
    manifest = read_json(root / "dataset.json")
    keys = {"schema_version", "dataset_id", "network_version", "origins_version", "poi_version",
            "crs", "coordinate_units", "description", "synthetic"}
    if set(manifest) != keys:
        raise ValidationError(f"dataset.json must contain exactly {sorted(keys)}")
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
        raise ValidationError("Only dataset schema_version 1 is supported")
    for key in ("dataset_id", "network_version", "origins_version", "poi_version", "crs"):
        if not isinstance(manifest[key], str) or not manifest[key].strip():
            raise ValidationError(f"dataset.json: {key} must be a non-empty string")
    if manifest["coordinate_units"] != "metre" or manifest["crs"].upper() in {"EPSG:4326", "EPSG:4269"}:
        raise ValidationError("Supply a projected CRS in metres; geographic coordinates are not accepted")
    if type(manifest["synthetic"]) is not bool or not isinstance(manifest["description"], str):
        raise ValidationError("synthetic must be a boolean and description a string")
    dataset = Dataset(manifest, {}, {}, {}, {}, {})
    for row in rows(root / "nodes.csv", {"node_id", "x", "y", "level"}):
        node = Node(identifier(row["node_id"], "node_id"), coordinate(row["x"], "x"),
                    coordinate(row["y"], "y"), identifier(row["level"], "level"))
        unique(dataset.nodes, node.node_id, node, "node_id")
    if not dataset.nodes:
        raise ValidationError("nodes.csv must contain at least one node")
    physical: dict[str, list[Edge]] = {}
    for row in rows(root / "edges.csv", set(Edge.__dataclass_fields__)):
        if row["allowed"] not in {"true", "false"}:
            raise ValidationError("allowed must be the literal true or false")
        edge = Edge(identifier(row["edge_id"], "edge_id"),
                    identifier(row["physical_edge_id"], "physical_edge_id"),
                    row["from_node"], row["to_node"],
                    finite(row["length_m"], "length_m", positive=True),
                    finite(row["speed_mps"], "speed_mps", positive=True),
                    finite(row["entry_delay_s"], "entry_delay_s"), row["allowed"] == "true",
                    identifier(row["kind"], "kind"))
        if edge.from_node not in dataset.nodes or edge.to_node not in dataset.nodes:
            raise ValidationError(f"Edge {edge.edge_id}: unknown endpoint")
        if edge.from_node == edge.to_node:
            raise ValidationError(f"Edge {edge.edge_id}: split self-loops into ordinary segments")
        unique(dataset.edges, edge.edge_id, edge, "edge_id")
        physical.setdefault(edge.physical_edge_id, []).append(edge)
    for physical_id, group in physical.items():
        if len(group) > 2:
            raise ValidationError(f"{physical_id}: at most two directional edges per physical segment")
        if len(group) == 2:
            a, b = group
            if (a.from_node, a.to_node) != (b.to_node, b.from_node) or a.length_m != b.length_m:
                raise ValidationError(f"{physical_id}: paired edges must reverse endpoints and share length")
    for row in rows(root / "origins.csv", set(Origin.__dataclass_fields__)):
        origin = Origin(identifier(row["origin_id"], "origin_id"), row["node_id"], row["edge_id"],
                        finite(row["fraction"], "fraction") if row["fraction"] else None,
                        finite(row["access_time_s"], "access_time_s"))
        validate_origin(origin, dataset)
        unique(dataset.origins, origin.origin_id, origin, "origin_id")
    if not dataset.origins:
        raise ValidationError("origins.csv must contain at least one origin")
    for row in rows(root / "pois.csv", set(POI.__dataclass_fields__)):
        poi = POI(identifier(row["poi_id"], "poi_id"), identifier(row["category"], "category"),
                  finite(row["opportunity"], "opportunity"))
        unique(dataset.pois, poi.poi_id, poi, "poi_id")
    for row in rows(root / "entrances.csv", set(Entrance.__dataclass_fields__)):
        entrance = Entrance(identifier(row["entrance_id"], "entrance_id"), row["poi_id"], row["node_id"],
                            finite(row["access_time_s"], "access_time_s"))
        if entrance.poi_id not in dataset.pois or entrance.node_id not in dataset.nodes:
            raise ValidationError(f"Entrance {entrance.entrance_id}: unknown POI or node")
        unique(dataset.entrances, entrance.entrance_id, entrance, "entrance_id")
    linked = {e.poi_id for e in dataset.entrances.values()}
    if set(dataset.pois) - linked:
        raise ValidationError(f"POIs without entrances: {sorted(set(dataset.pois) - linked)}")
    return dataset

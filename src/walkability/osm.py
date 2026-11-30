"""OSM node-ID topology adapter. Projection and study-boundary predicates are injected."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import sqlite3
import time

from .io import write_json
from .osm_policy import Components, PUBLIC, ROAD_CLASSES, walking_directions, width_metres


def node_blocks_walking(tags):
    foot = tags.get("foot", "").lower()
    if tags.get("foot:conditional") or tags.get("access:conditional"):
        return True
    if foot:
        return foot not in PUBLIC
    access = tags.get("access", "").lower()
    if access and access not in PUBLIC:
        return True
    return tags.get("barrier", "") in {"wall", "fence", "hedge", "retaining_wall", "city_wall"}


def split_indices(refs, usage, marked):
    cuts = {0, len(refs) - 1}
    cuts.update(i for i, ref in enumerate(refs) if usage[ref] > 1 or ref in marked)
    if refs[0] == refs[-1] and len(refs) > 2:
        cuts.add(len(refs) // 2)
    ordered = sorted(cuts)
    for a, b in zip(ordered, ordered[1:]):
        if refs[a] == refs[b] and b - a > 1:
            middle = (a + b) // 2
            yield a, middle
            yield middle, b
        else:
            yield a, b


def build_osm(source: Path, output: Path, project_xy, inside_boundary, progress=lambda **kwargs: None,
              *, city_id="london", crs="EPSG:27700", boundary_name="Greater London", way_overrides=None):
    """Create canonical CSVs from completed Overpass SQLite, with exact node IDs.

    Barrier ports disconnect traversal through a prohibited node while retaining
    each approach segment. No invented delay or artificial geometric connection.
    Explicit way overrides prohibit walking for this invocation without changing
    the source tags or applying any regional default.
    """
    if output.exists():
        raise FileExistsError(output)
    if way_overrides is not None and not isinstance(way_overrides, Mapping):
        raise ValueError("way_overrides must map nonnegative integer OSM way IDs to nonempty reasons")
    overrides = {}
    for way_id, reason in (way_overrides or {}).items():
        if type(way_id) is not int or way_id < 0 or not isinstance(reason, str) or not reason.strip():
            raise ValueError("way_overrides must map nonnegative integer OSM way IDs to nonempty reasons")
        overrides[way_id] = reason.strip()
    applied_overrides = []
    metadata = json.loads((source / "download_complete.json").read_text(encoding="utf-8"))
    connection = sqlite3.connect(f"file:{(source / 'osm.sqlite').as_posix()}?mode=ro", uri=True)
    usage = Counter()
    source_classes = Counter()
    source_count = 0
    for _, raw_refs, raw_tags in connection.execute("SELECT id,refs,tags FROM ways ORDER BY id"):
        tags = json.loads(raw_tags)
        if "highway" not in tags:
            continue
        usage.update(json.loads(raw_refs))
        source_classes[tags["highway"]] += 1
        source_count += 1
    marked, blocked = set(), set()
    node_tags = {}
    for node_id, packed in connection.execute("SELECT id,tags FROM nodes WHERE tags != '{}' "):
        tags = json.loads(packed)
        if tags.get("barrier") or tags.get("highway") in {"crossing", "traffic_signals"} or node_blocks_walking(tags):
            marked.add(node_id)
            node_tags[node_id] = tags
            if node_blocks_walking(tags):
                blocked.add(node_id)
    progress(phase="topology_counted", highway_ways=source_count, referenced_nodes=len(usage), marked_nodes=len(marked))

    @lru_cache(maxsize=200000)
    def xy(node_id):
        row = connection.execute("SELECT lon,lat FROM nodes WHERE id=?", (node_id,)).fetchone()
        if row is None:
            raise ValueError(f"Missing referenced OSM node {node_id}")
        x, y = project_xy(*row)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Projection returned non-finite coordinates")
        return x, y

    output.mkdir(parents=True)
    handles = []

    def writer(filename, columns):
        handle = (output / filename).open("w", newline="", encoding="utf-8")
        handles.append(handle)
        w = csv.writer(handle)
        w.writerow(columns)
        return w

    nodes, origins = {}, {}
    components = Components()
    counts, reasons, tag_counts = Counter(), Counter(), Counter()
    last_report = time.monotonic()
    try:
        nw = writer("nodes.csv", ["node_id", "x", "y", "level"])
        ew = writer("edges.csv", ["edge_id", "physical_edge_id", "from_node", "to_node", "length_m", "speed_mps", "entry_delay_s", "allowed", "kind"])
        gw = writer("edge_geometry.csv", ["physical_edge_id", "osm_way_id", "highway", "from_node", "to_node", "length_m", "walk_forward", "walk_reverse", "vehicle_candidate", "width_m", "width_source", "access_reason", "wkt"])
        aw = writer("way_attributes.csv", ["osm_way_id", "highway", "walk_forward", "walk_reverse", "vehicle_candidate", "access_reason", "tags_json"])
        ow = writer("origins.csv", ["origin_id", "node_id", "edge_id", "fraction", "access_time_s"])
        og = writer("origin_geometry.csv", ["origin_id", "node_id", "cell_x", "cell_y", "wkt"])
        pw = writer("node_controls.csv", ["osm_node_id", "blocks_walking", "tags_json", "wkt"])
        writer("pois.csv", ["poi_id", "category", "opportunity"])
        writer("entrances.csv", ["entrance_id", "poi_id", "node_id", "access_time_s"])
        for node_id in sorted(marked):
            x, y = xy(node_id)
            pw.writerow([node_id, int(node_id in blocked), json.dumps(node_tags[node_id], ensure_ascii=False), f"POINT ({x} {y})"])

        def canonical_node(ref, physical, position):
            # Each blocked-node approach gets a distinct terminal port. Original
            # OSM IDs remain recoverable from the prefix; no zero-length connector.
            key = f"osm{ref}" + (f"_port_{physical}_{position}" if ref in blocked else "")
            if key not in nodes:
                x, y = xy(ref)
                nodes[key] = (x, y)
                nw.writerow([key, x, y, "osm-node-topology"])
            return key

        for way_id, packed_refs, packed_tags in connection.execute("SELECT id,refs,tags FROM ways ORDER BY id"):
            tags = json.loads(packed_tags)
            if "highway" not in tags:
                continue
            refs = json.loads(packed_refs)
            # Consecutive identical node IDs carry no traversable distance.
            refs = [r for i, r in enumerate(refs) if i == 0 or r != refs[i - 1]]
            counts["highway_source_ways"] += 1
            highway = tags["highway"]
            forward, reverse, reason = walking_directions(tags)
            if way_id in overrides:
                applied_overrides.append(dict(osm_way_id=way_id, reason=overrides[way_id], previous_access_reason=reason))
                forward, reverse, reason = False, False, "regional_access_override:" + overrides[way_id]
                counts["regional_access_overridden_source_ways"] += 1
            width, width_source = width_metres(tags)
            vehicle = highway in ROAD_CLASSES
            reasons[reason] += 1
            tag_counts.update(tags.keys())
            counts["walkable_source_ways"] += int(forward or reverse)
            counts["vehicle_candidate_source_ways"] += int(vehicle)
            counts["source_ways_with_parseable_width"] += bool(width)
            aw.writerow([way_id, highway, int(forward), int(reverse), int(vehicle), reason, packed_tags])
            if len(refs) < 2:
                counts["degenerate_ways_skipped"] += 1
                continue
            points = [xy(ref) for ref in refs]
            source_length = math.fsum(math.dist(a, b) for a, b in zip(points, points[1:]))
            counts["source_highway_length_m"] += source_length
            for first, last in split_indices(refs, usage, marked):
                segment = points[first:last + 1]
                length = math.fsum(math.dist(a, b) for a, b in zip(segment, segment[1:]))
                if length <= 1e-6 or refs[first] == refs[last]:
                    counts["degenerate_segments_skipped"] += 1
                    counts["skipped_segment_length_m"] += length
                    continue
                physical = f"osm{way_id}_{first}_{last}"
                a, b = canonical_node(refs[first], physical, "a"), canonical_node(refs[last], physical, "b")
                speed = .7 if highway == "steps" else 1.4
                for suffix, u, v, allowed in (("f", a, b, forward), ("r", b, a, reverse)):
                    ew.writerow([physical + suffix, physical, u, v, length, speed, 0, str(allowed).lower(), highway])
                    counts["directed_edges"] += 1
                    counts["allowed_directed_edges"] += int(allowed)
                gw.writerow([physical, way_id, highway, a, b, length, int(forward), int(reverse), int(vehicle), width, width_source, reason,
                             "LINESTRING (" + ",".join(f"{x} {y}" for x, y in segment) + ")"])
                counts["physical_segments"] += 1
                counts["physical_segment_length_m"] += length
                if forward or reverse:
                    components.join(a, b)
                    counts["walkable_physical_segments"] += 1
                    counts["walkable_segment_length_m"] += length
                    for node in (a, b):
                        x, y = nodes[node]
                        if not inside_boundary(x, y):
                            continue
                        cell = math.floor(x / 100), math.floor(y / 100)
                        candidate = (math.hypot(x - (cell[0] + .5) * 100, y - (cell[1] + .5) * 100), node)
                        if cell not in origins or candidate < origins[cell]:
                            origins[cell] = candidate
            if time.monotonic() - last_report > 10:
                progress(phase="building_graph", ways=counts["highway_source_ways"], segments=counts["physical_segments"], nodes=len(nodes))
                last_report = time.monotonic()
        for (cx, cy), (_, node) in sorted(origins.items()):
            key = f"grid100_{cx}_{cy}"
            ow.writerow([key, node, "", "", 0])
            x, y = nodes[node]
            og.writerow([key, node, cx, cy, f"POINT ({x} {y})"])
    finally:
        for handle in handles:
            handle.close()
    counts["nodes"] = len(nodes)
    counts["origins"] = len(origins)
    counts["marked_osm_nodes"] = len(marked)
    counts["blocked_osm_nodes"] = len(blocked)
    counts["walkable_nodes"] = len(components.parent)
    sizes = Counter(components.find(n) for n in components.parent)
    restriction_count = connection.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
    foot_restrictions = []
    for relation_id, tags in connection.execute("SELECT id,tags FROM relations"):
        t = json.loads(tags)
        if "restriction:foot" in t:
            foot_restrictions.append(relation_id)
    connection.close()
    manifest = {"schema_version": 1, "dataset_id": "london-overpass-osm-network" if city_id == "london" else f"{city_id}-osm-network",
                "network_version": "osm-node-topology-v1-" + metadata["snapshot_utc"],
                "origins_version": "greater-london-node-grid100-v1" if city_id == "london" else f"{city_id}-node-grid100-v1", "poi_version": "none-roads-only-v1",
                "crs": crs, "coordinate_units": "metre", "synthetic": False,
                "description": f"OSM highway network around {boundary_name}, shared OSM node topology, provisional public walking profile; no POIs."}
    report = {"counts": dict(counts), "source_highway_classes": dict(source_classes), "access_decisions": dict(reasons),
              "regional_access_overrides": {"scope": "Explicit per-invocation OSM way IDs; original source tags preserved",
                                            "applied_source_ways": applied_overrides},
              "tag_nonempty_source_way_counts": dict(tag_counts), "weak_component_count": len(sizes),
              "largest_weak_component_nodes": sorted(sizes.values(), reverse=True)[:20],
              "retained_restriction_relations": restriction_count, "unimplemented_explicit_foot_restriction_relations": foot_restrictions,
              "source": metadata, "topology": "Shared OSM node IDs; never coordinate-merge different OSM node IDs. Prohibited nodes split into approach ports.",
              "origin_scope": f"Eligible graph nodes inside the {boundary_name} polygon, one representative per occupied 100m cell.",
              "limitations": ["OSM mapping completeness and legal access still require local validation.",
                              "Road centrelines are not two separate sidewalks; wide-road crossing exposure is not resolved automatically.",
                              "Turn-restriction relations are retained but not applied by the edge-based reference router.",
                              "Crossing/signal tags are retained; entry delays remain zero until calibrated.",
                              "Pedestrian areas are excluded pending a polygon/free-space routing model.",
                              "Conditional access is conservatively excluded; opening hours and dynamic access are not implemented.",
                              "Default walk speed is 1.4m/s, stairs 0.7m/s; surface, slope and wheelchair costs are not yet applied.",
                              "A 2km halo supports 15min at 1.4m/s; larger horizons or faster profiles need a coverage audit.",
                              "POI and entrance canonical tables are empty; do not interpret zero POI scores as absence of services."]}
    if not math.isclose(counts["source_highway_length_m"], counts["physical_segment_length_m"] + counts["skipped_segment_length_m"], rel_tol=1e-9, abs_tol=.001):
        raise ValueError("Source length was not conserved during segmentation")
    write_json(output / "dataset.json", manifest)
    write_json(output / "quality_report.json", report)
    return report

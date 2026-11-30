"""Shared continuous road-range service using an immutable road snapshot.

The saved CH remains a point-to-point index. Range enumeration uses the existing
bounded Dijkstra backend on a spatially selected subgraph, with original costs.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import gzip
from collections import OrderedDict
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import struct
import time
from urllib.parse import parse_qs, urlsplit

from pyproj import Transformer, datadir, CRS
from shapely import from_wkb, STRtree
from shapely.geometry import Point, LineString
from shapely.ops import substring

from .snapshot import metadata, readonly
from .crossings import CrossingModel
from .street_coverage import StreetCoverage
from .models import Dataset, Edge, Node, Origin, RoutingProfile, ValidationError
from .routing import DijkstraRouter, PedestrianGraph
from .pixel_coverage import road_pixel_coverage

THRESHOLDS = (300, 600, 900)
MAX_SNAP_M = 40
CONTEXT_MARGIN_M = 256
ROAD_CACHE_LIMIT = 50_000
ROAD_CACHE_VERTEX_LIMIT = 500_000
PRESET = {"id": "tcr", "name": "Tottenham Court Road \u00b7 Exit 2",
          "node_id": "osm5461196614", "lat": 51.5165669, "lon": -0.1301739,
          "description": "Ground-level entrance by Dominion Theatre; station access time excluded."}


def gpkg_line(blob, srs_id=27700):
    if blob[:2] != b"GP" or blob[2] != 0 or blob[3] & 0x30:
        raise ValidationError("Unsupported or empty GeoPackage geometry")
    envelope = (blob[3] >> 1) & 7
    sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    if envelope not in sizes or struct.unpack("<i" if blob[3] & 1 else ">i", blob[4:8])[0] != srs_id:
        raise ValidationError(f"Expected EPSG:{srs_id} GeoPackage geometry")
    line = from_wkb(blob[8 + sizes[envelope]:])
    if line.geom_type != "LineString" or line.is_empty or line.length <= 0:
        raise ValidationError("Expected a non-empty road LineString")
    return line


def chunks(values, count=400):
    values = list(values)
    for offset in range(0, len(values), count):
        yield values[offset:offset + count]


def continuous_intervals(graph, origin, labels, horizon_s=900):
    """Lower envelope of directed arrival-time functions on each physical road.

    Fractions use the graph's first/reference arc. Split at route intersections,
    origin positions and the horizon, never interpolate across unreachable gaps.
    Returns (physical_id, reference_edge, a, b, time_at_a, time_at_b).
    """
    functions = {}

    def add(edge, start, arrival):
        movement = graph.movement[edge.edge_id]
        end = min(1.0, start + (horizon_s - arrival) / movement)
        if end <= start:
            return
        reference = graph.physical[edge.physical_edge_id][0]
        if edge.edge_id == reference.edge_id:
            a, b, slope, intercept = start, end, movement, arrival - movement * start
        else:
            a, b, slope, intercept = 1-end, 1-start, -movement, arrival + movement * (1-start)
        functions.setdefault(edge.physical_edge_id, []).append((a,b,slope,intercept))

    for node, label in labels.items():
        for edge in graph.outgoing[node]:
            add(edge, 0.0, label.time_s + graph.delays[edge.edge_id])
    for edge, fraction in graph.initial_arcs(origin):
        add(edge, fraction, origin.access_time_s)
    result = []
    for physical_id, curves in sorted(functions.items()):
        cuts = {x for a,b,_,_ in curves for x in (a,b)}
        for i, (a,b,m,c) in enumerate(curves):
            for aa,bb,mm,cc in curves[i+1:]:
                if abs(m-mm) > 1e-12:
                    cross = (cc-c)/(m-mm)
                    if max(a,aa) < cross < min(b,bb):
                        cuts.add(cross)
        cuts = sorted(cuts)
        reference = graph.physical[physical_id][0]
        for a,b in zip(cuts,cuts[1:]):
            if b-a < 1e-12:continue
            midpoint = (a+b)/2
            choices = [(m*midpoint+c,m,c) for lo,hi,m,c in curves if lo <= midpoint <= hi]
            if not choices:continue
            _,m,c = min(choices)
            result.append((physical_id,reference,a,b,max(0.0,m*a+c),max(0.0,m*b+c)))
    return result


class RangeService:
    def __init__(self, topology, metric, geometry, crossings=None, street_coverage=None, network_filter=None):
        self.metric, self.geometry = map(Path, (metric, geometry))
        self.topology = Path(topology) if topology is not None else None
        self.manifest = metadata(self.metric, "cch-metric" if self.topology else "range-snapshot")
        if self.topology:
            top = metadata(self.topology, "cch-topology")
            if self.manifest["topology_id"] != top["artifact_id"]:
                raise ValidationError("Metric and topology snapshots differ")
        crs = CRS.from_user_input(self.manifest["source"]["crs"])
        self.srs_id = crs.to_epsg()
        if not crs.is_projected or not self.srs_id or any(a.unit_name != "metre" for a in crs.axis_info):
            raise ValidationError("The range viewer requires a projected EPSG CRS in metres")
        if self.srs_id == 27700:
            grid_dir = Path(__file__).resolve().parents[2] / "data/proj"
            if not (grid_dir / "uk_os_OSTN15_NTv2_OSGBtoETRS.tif").is_file():
                raise ValidationError("Place the OSTN15 PROJ grid in data/proj; see docs/unified-pipeline.md")
            datadir.append_data_dir(str(grid_dir))
        self.preset = self.manifest.get("preset", PRESET)
        self.profile = RoutingProfile.from_dict(self.manifest["routing_profile"])
        self.network = self.metric / "network.sqlite"
        with readonly(self.network) as db:
            speed = db.execute("SELECT max(speed_mps) FROM edges WHERE allowed=1").fetchone()[0]
        if speed is None or not math.isfinite(speed) or speed <= 0:
            raise ValidationError("No finite positive walking speed")
        self.max_speed = speed * self.profile.speed_multiplier
        with readonly(self.geometry) as db:
            geometry_info = db.execute("SELECT geometry_type_name,srs_id FROM gpkg_geometry_columns WHERE table_name='network_segments'").fetchone()
            if geometry_info != ("LINESTRING", self.srs_id):
                raise ValidationError("network_segments CRS/type does not match the routing snapshot")
            self.extent = db.execute("SELECT min_x,min_y,max_x,max_y FROM gpkg_contents WHERE table_name='network_segments'").fetchone()
        self.project = Transformer.from_crs(4326, crs, always_xy=True)
        self.unproject = Transformer.from_crs(crs, 4326, always_xy=True)
        self.files = [self.network, self.geometry, self.metric / "manifest.json"]
        self.excluded_physical_ids=frozenset()
        if network_filter:
            filter_path=Path(network_filter)
            cleanup=json.loads(filter_path.read_text(encoding='utf-8'))
            for name,path in [('source_network',self.network),('source_geometry',self.geometry)]:
                expected=cleanup[name]
                if path.stat().st_size!=expected['size'] or path.stat().st_mtime_ns!=expected['mtime_ns']:
                    raise ValidationError('Network-cleaning source snapshot mismatch')
            self.excluded_physical_ids=frozenset(cleanup['excluded_physical_ids'])
            self.files.append(filter_path)
        if self.topology:self.files.append(self.topology / "manifest.json")
        self.crossings = CrossingModel(crossings,self.network,self.manifest) if crossings else None
        if self.crossings:self.files.append(Path(crossings))
        self.street_coverage=StreetCoverage(street_coverage,self.network,self.geometry) if street_coverage else None
        if self.street_coverage:self.files.append(Path(street_coverage))
        self.scenario_graphs = OrderedDict()
        self.file_state = self._state()
        self.cache = OrderedDict()
        self.context_cache = OrderedDict()
        self.road_cache = OrderedDict()
        self.road_cache_vertices = 0
        self.last_road_cache = {}
        self.wire_cache = OrderedDict()
        self.last_graph_timings = {}

    def _state(self):
        return [(p.stat().st_size, p.stat().st_mtime_ns) for p in self.files]

    def local_graph(self, x, y, padding=0):
        stage = time.perf_counter()
        # Every path of <= 900 s has travelled <= vmax * 900 metres. Include
        # the snap allowance and a numeric margin; retrieve whole intersecting
        # geometries, including endpoints outside the box. Never planarize.
        radius = self.max_speed * max(THRESHOLDS) + MAX_SNAP_M + 2 + padding
        # Rtree IDs are cheap to retrieve. Decode and validate only roads not
        # already retained from this immutable snapshot, even across contexts.
        with readonly(self.geometry) as db:
            fids = [row[0] for row in db.execute("""
                SELECT r.id FROM rtree_network_segments_geom r
                WHERE r.minx<=? AND r.maxx>=? AND r.miny<=? AND r.maxy>=?
            """, (x + radius, x - radius, y + radius, y - radius))]
            records = {fid:self.road_cache[fid] for fid in fids if fid in self.road_cache}
            for fid in records:self.road_cache.move_to_end(fid)
            missing = [fid for fid in fids if fid not in records]
            new_geometry = {}
            physical_fids = {}
            for batch in chunks(missing):
                for fid, physical_id, start, end, blob in db.execute(
                    "SELECT fid,physical_edge_id,from_node,to_node,geom FROM network_segments WHERE fid IN (" +
                    ",".join("?" for _ in batch) + ")", batch):
                    new_geometry[physical_id] = (start, end, gpkg_line(blob, self.srs_id))
                    physical_fids[physical_id] = fid
            if len(physical_fids) != len(missing):
                raise ValidationError("Road spatial index differs from the geometry table")
        read_geometry_ms = (time.perf_counter()-stage)*1000
        stage = time.perf_counter()
        nodes, edges = {}, {}
        with readonly(self.network) as db:
            for ids in chunks(new_geometry):
                query = "SELECT edge_id,physical_id,from_id,to_id,length_m,speed_mps,entry_delay_s,allowed,kind FROM edges WHERE physical_id IN (" + ",".join("?" for _ in ids) + ")"
                for row in db.execute(query, ids):
                    edge = Edge(*row[:7], bool(row[7]) and row[1] not in self.excluded_physical_ids, row[8])
                    edges[edge.edge_id] = edge
            node_ids = {e.from_node for e in edges.values()} | {e.to_node for e in edges.values()}
            for ids in chunks(node_ids):
                for row in db.execute("SELECT node_id,x,y,level FROM nodes WHERE node_id IN (" + ",".join("?" for _ in ids) + ")", ids):
                    nodes[row[0]] = Node(*row)
        read_network_ms = (time.perf_counter()-stage)*1000
        stage = time.perf_counter()
        checked = set()
        prepared = {}
        physical_edges = {}
        for e in edges.values():
            physical_edges.setdefault(e.physical_edge_id, []).append(e)
            start, end, line = new_geometry[e.physical_edge_id]
            if (e.from_node, e.to_node) not in ((start, end), (end, start)):
                raise ValidationError("Geometry endpoints differ from the saved network")
            if e.physical_edge_id in checked:
                continue
            checked.add(e.physical_edge_id)
            if not math.isclose(line.length, e.length_m, rel_tol=1e-9, abs_tol=1e-5):
                raise ValidationError("Geometry length differs from the saved network")
            coordinates = list(line.coords)
            distances = [0.0]
            for a,b in zip(coordinates,coordinates[1:]):distances.append(distances[-1]+math.dist(a,b))
            prepared[e.physical_edge_id] = (coordinates,distances)
            for node_id, coordinate in ((start, coordinates[0]), (end, coordinates[-1])):
                node = nodes[node_id]
                if math.hypot(node.x - coordinate[0], node.y - coordinate[1]) > 1e-5:
                    raise ValidationError("Geometry coordinates differ from the saved network")
        # Populate caches only after validating the complete new batch.
        for physical_id, geom in new_geometry.items():
            arcs = tuple(physical_edges.get(physical_id, ()))
            road_nodes = tuple(nodes[n] for n in {n for e in arcs for n in (e.from_node,e.to_node)})
            record = (physical_id, geom, prepared.get(physical_id), arcs, road_nodes)
            records[physical_fids[physical_id]] = record
        geometry = {}
        for physical_id, geom, coordinates, arcs, road_nodes in records.values():
            geometry[physical_id] = geom
            if coordinates is not None:prepared[physical_id] = coordinates
            for edge in arcs:edges[edge.edge_id] = edge
            for node in road_nodes:nodes[node.node_id] = node
        if not edges:
            raise ValidationError("No roads here. Choose a point inside the road dataset.")
        dataset = Dataset(self.manifest["source"], nodes, edges, {}, {}, {})
        graph = PedestrianGraph(dataset, self.profile)
        for fid in missing:
            record = records[fid]
            self.road_cache[fid] = record
            self.road_cache_vertices += len(record[2][0]) if record[2] else len(record[1][2].coords)
        while (len(self.road_cache)>ROAD_CACHE_LIMIT or self.road_cache_vertices>ROAD_CACHE_VERTEX_LIMIT):
            _, record = self.road_cache.popitem(last=False)
            self.road_cache_vertices -= len(record[2][0]) if record[2] else len(record[1][2].coords)
        self.last_road_cache = {'selected':len(fids),'reused':len(fids)-len(missing),'loaded':len(missing),
                               'retained':len(self.road_cache),'retained_vertices':self.road_cache_vertices}
        self.last_graph_timings = {'geometry_read_decode':read_geometry_ms,
            'network_read':read_network_ms,'validate_build_graph':(time.perf_counter()-stage)*1000}
        self.last_prepared_geometries = prepared
        return graph, geometry, radius

    def context(self, x, y):
        # Reuse any cached box containing the FULL conservative selection box
        # around this origin; never decide coverage using arbitrary grid cells.
        base = self.max_speed * max(THRESHOLDS) + MAX_SNAP_M + 2
        for key, value in reversed(self.context_cache.items()):
            if max(abs(x-key[0]),abs(y-key[1])) + base <= value[2]:
                self.context_cache.move_to_end(key)
                self.last_road_cache = {'selected':len(value[1]),'reused':len(value[1]),'loaded':0,
                                       'retained':len(self.road_cache),'retained_vertices':self.road_cache_vertices}
                return value, True
        key = (x,y)
        graph,geometry,radius = self.local_graph(x,y,padding=CONTEXT_MARGIN_M)
        prepared = self.last_prepared_geometries
        ids = [k for k in sorted(geometry) if any(e.allowed for e in graph.physical.get(k,()))]
        tree = STRtree([geometry[k][2] for k in ids])
        value = (graph,geometry,radius,prepared,ids,tree)
        self.context_cache[key] = value
        if len(self.context_cache)>3:self.context_cache.popitem(last=False)
        return value, False

    @staticmethod
    def snap(graph, geometry, point):
        candidates = []
        for physical_id, (_, _, line) in geometry.items():
            arcs = [a for a in graph.physical.get(physical_id, []) if a.allowed]
            if arcs:
                candidates.append((line.distance(point), physical_id, arcs[0]))
        if not candidates:
            raise ValidationError("No walkable road nearby")
        distance, physical_id, edge = min(candidates, key=lambda item: (item[0], item[1]))
        if distance > MAX_SNAP_M:
            raise ValidationError(f"Nearest walkable road is {distance:.0f} m away. Click within {MAX_SNAP_M} m of a road.")
        start, _, line = geometry[physical_id]
        fraction = line.project(point, normalized=True)
        snapped = line.interpolate(fraction, normalized=True)
        if edge.from_node != start:
            fraction = 1 - fraction
        return Origin("map-click", edge_id=edge.edge_id, fraction=fraction), snapped, distance

    def query(self, lat=None, lon=None, preset=None, include_band_geometry=False, scenario='baseline', *, include_pixel_coverage=True):
        started = time.perf_counter()
        if self._state() != self.file_state:
            raise ValidationError("Input files changed. Restart the viewer to select a consistent snapshot.")
        if scenario!='baseline' and (not self.crossings or scenario not in self.crossings.penalties):
            raise ValidationError('Crossing scenario unavailable')
        if preset is not None:
            if preset != self.preset["id"]:
                raise ValidationError("Unknown station preset")
            lat, lon = self.preset["lat"], self.preset["lon"]
        if lat is None or lon is None or not math.isfinite(lat) or not math.isfinite(lon) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValidationError("Supply finite WGS84 latitude and longitude")
        key = (preset, lat, lon, include_band_geometry, scenario, include_pixel_coverage)
        if key in self.cache:
            self.cache.move_to_end(key)
            return dict(self.cache[key], cache_hit=True, timings_ms={'result_cache_lookup':round((time.perf_counter()-started)*1000,3)}, request_ms=round((time.perf_counter() - started) * 1000, 1))
        x, y = self.project.transform(lon, lat)
        if not (self.extent[0] <= x <= self.extent[2] and self.extent[1] <= y <= self.extent[3]):
            raise ValidationError("This point is outside the road dataset")
        stage = time.perf_counter()
        (graph,geometry,radius,prepared,snap_ids,snap_tree),context_hit = self.context(x,y)
        context_ms = (time.perf_counter()-stage)*1000
        timings = {'context_total':context_ms}
        if not context_hit:
            timings.update(self.last_graph_timings)
            timings['prepare_geometry_and_snap_index'] = max(0,context_ms-sum(self.last_graph_timings.values()))
        stage = time.perf_counter()
        if scenario!='baseline':
            overlay_key=(id(graph),scenario)
            if overlay_key not in self.scenario_graphs:
                # Keep the original graph alive alongside the overlay so IDs cannot be reused.
                self.scenario_graphs[overlay_key]=(graph,self.crossings.apply(graph,scenario))
                if len(self.scenario_graphs)>3:self.scenario_graphs.popitem(last=False)
            self.scenario_graphs.move_to_end(overlay_key)
            graph=self.scenario_graphs[overlay_key][1]
        timings['crossing_overlay']=(time.perf_counter()-stage)*1000
        stage = time.perf_counter()
        if preset:
            node = graph.dataset.nodes.get(self.preset["node_id"])
            if node is None:
                raise ValidationError("Station entrance is absent from the selected snapshot")
            origin, snapped, offset = Origin(self.preset["id"], node_id=node.node_id), Point(node.x, node.y), 0.0
        else:
            point = Point(x,y)
            nearby = {snap_ids[int(i)]:geometry[snap_ids[int(i)]] for i in snap_tree.query(point.buffer(MAX_SNAP_M+.001))}
            origin, snapped, offset = self.snap(graph, nearby, point)
        timings['snap'] = (time.perf_counter()-stage)*1000
        search_started = time.perf_counter()
        labels = DijkstraRouter(graph).search(origin, max(THRESHOLDS))
        search_ms = (time.perf_counter() - search_started) * 1000
        timings['search'] = search_ms
        stage = time.perf_counter()
        intervals = continuous_intervals(graph, origin, labels)
        timings['continuous_envelope'] = (time.perf_counter()-stage)*1000
        stage = time.perf_counter()
        bands = []
        for threshold in THRESHOLDS:
            total = 0.0
            for _,reference,a,b,ta,tb in intervals:
                lo,hi = sorted((ta,tb))
                fraction = 1.0 if threshold>=hi else 0.0 if threshold<=lo else (threshold-lo)/(hi-lo)
                total += (b-a)*reference.length_m*fraction
            bands.append({'minutes':threshold//60,'reachable_nodes':sum(v.time_s<=threshold for v in labels.values()),
                          'network_length_m':round(total,3)})
        timings['summary'] = (time.perf_counter()-stage)*1000
        stage = time.perf_counter()
        if include_band_geometry:
            bands = []
            full_coordinates = {}
            for threshold in THRESHOLDS:
                segments = graph.reachable_segments(origin, labels, threshold)
                features = []
                for segment in segments:
                    start, _, line = geometry[segment.physical_edge_id]
                    reference = graph.dataset.edges[segment.reference_edge_id]
                    a, b = segment.start_fraction, segment.end_fraction
                    if reference.from_node != start:
                        a, b = 1 - b, 1 - a
                    complete = a == 0 and b == 1
                    coordinates = full_coordinates.get(segment.physical_edge_id) if complete else None
                    if coordinates is None:
                        part = line if complete else substring(line, a, b, normalized=True)
                        px, py = part.xy
                        lons, lats = self.unproject.transform(px, py)
                        coordinates = [[round(lon, 7), round(lat, 7)] for lon, lat in zip(lons, lats)]
                        if complete:
                            full_coordinates[segment.physical_edge_id] = coordinates
                    features.append({"type": "Feature", "properties": {
                        "physical_edge_id": segment.physical_edge_id, "minutes": threshold // 60,
                        "reachable_length_m": round(segment.reachable_length_m, 3), "kind": reference.kind,
                        "start_fraction": segment.start_fraction, "end_fraction": segment.end_fraction,
                        "reference_edge_id": segment.reference_edge_id},
                        "geometry": {"type": "LineString", "coordinates": coordinates}})
                bands.append({"minutes": threshold // 60,
                              "reachable_nodes": sum(v.time_s <= threshold for v in labels.values()),
                              "network_length_m": round(math.fsum(s.reachable_length_m for s in segments), 3),
                              "geojson": {"type": "FeatureCollection", "features": features}})
        timings['legacy_band_geometry'] = (time.perf_counter()-stage)*1000
        stage = time.perf_counter()
        if self.street_coverage:
            for band,coverage in zip(bands,self.street_coverage.measure(intervals,geometry,THRESHOLDS)):
                band.update(coverage)
                band['parallel_length_removed_m']=round(band['network_length_m']-band['street_coverage_m'],3)
        timings['street_coverage']=(time.perf_counter()-stage)*1000
        stage = time.perf_counter()
        continuous = []; all_x = []; all_y = []; spans = []; coverage_lines = []
        for physical_id,reference,a,b,ta,tb in intervals:
            start,_,_ = geometry[physical_id]
            if reference.from_node != start:a,b,ta,tb = 1-b,1-a,tb,ta
            xy,distances = prepared[physical_id]
            total = distances[-1]; lo,hi = a*total,b*total
            def interpolate(distance):
                if distance<=0:return xy[0]
                if distance>=total:return xy[-1]
                i = bisect_right(distances,distance)-1
                u = (distance-distances[i])/(distances[i+1]-distances[i])
                return (xy[i][0]+(xy[i+1][0]-xy[i][0])*u,xy[i][1]+(xy[i+1][1]-xy[i][1])*u)
            left,right = bisect_right(distances,lo),bisect_left(distances,hi)
            points = [interpolate(lo),*xy[left:right],interpolate(hi)]
            if include_pixel_coverage:coverage_lines.append(LineString(points))
            ds = [lo,*distances[left:right],hi]
            coordinate_offset = len(all_x)
            all_x.extend(p[0] for p in points);all_y.extend(p[1] for p in points)
            spans.append((coordinate_offset,len(all_x)))
            continuous.append({'type':'Feature','properties':{
                'physical_edge_id':physical_id,'kind':reference.kind,'start_fraction':a,'end_fraction':b,
                'reachable_length_m':round((b-a)*total,6),'time_start_s':round(ta,6),'time_end_s':round(tb,6),
                'vertex_times_s':[round(ta+(tb-ta)*(d-lo)/(hi-lo),6) for d in ds]},
                'geometry':{'type':'LineString','coordinates':None}})
        timings['clip_and_vertex_times'] = (time.perf_counter()-stage)*1000
        stage = time.perf_counter()
        lons,lats = self.unproject.transform(all_x,all_y)
        timings['coordinate_transform'] = (time.perf_counter()-stage)*1000
        stage = time.perf_counter()
        for feature,(lo,hi) in zip(continuous,spans):
            feature['geometry']['coordinates'] = [[round(lons[i],7),round(lats[i],7)] for i in range(lo,hi)]
        timings['geojson_pack'] = (time.perf_counter()-stage)*1000
        stage = time.perf_counter()
        pixel_coverage = road_pixel_coverage(coverage_lines, snapped.x, snapped.y, self.unproject,
                                            crs=self.manifest['source']['crs']) if include_pixel_coverage else None
        timings['pixel_coverage'] = (time.perf_counter()-stage)*1000
        snapped_lon, snapped_lat = self.unproject.transform(snapped.x, snapped.y)
        if self._state() != self.file_state:
            raise ValidationError("Input files changed during the request; restart the viewer")
        result = {"name": self.preset["name"] if preset else "Selected road location",
                  "pixel_coverage":pixel_coverage,
                  "crossing_model":self.crossings.info(scenario) if scenario!='baseline' else {'scenario':'baseline','status':'no_extra_crossing_wait'},
                  "length_statistics":self.street_coverage.info() if self.street_coverage else {'method':'physical_network_intervals','routing_changed':False},
                  "requested": {"lat": lat, "lon": lon},
                  "origin": {**asdict(origin), "lat": snapped_lat, "lon": snapped_lon, "snap_distance_m": round(offset, 2)},
                  "context_cache_hit":context_hit,"timings_ms":{k:round(v,3) for k,v in timings.items()},
                  "road_cache":dict(self.last_road_cache),
                  "bands": bands, "search_ms": round(search_ms, 1), "cache_hit": False,
                  "continuous": {"type":"FeatureCollection","features":continuous},
                  "color_scale": {"palette":"magma","domain_minutes":[15,5],"clamp":True},
                  "request_ms": round((time.perf_counter() - started) * 1000, 1),
                  "metric_id": self.manifest["artifact_id"], "network_version": self.manifest["source"]["network_version"],
                  "algorithm": "bounded-dijkstra-original-floating-costs",
                  "local_graph_nodes": len(graph.dataset.nodes), "selection_radius_m": radius,
                  "near_dataset_edge": min(x-self.extent[0], self.extent[2]-x, y-self.extent[1], self.extent[3]-y) < radius,
                  "semantics": "Cumulative reachable road intervals. Length counts each physical interval once per threshold. Times start on the selected road; no off-network connector is inferred."}
        self.cache[key] = result
        if len(self.cache) > 12:
            self.cache.popitem(last=False)
        return result

    def encode_response(self, result, compressed):
        """Cache invariant JSON bytes while keeping per-request timings fresh.

        Use a single gzip member for browser compatibility. Compression remains
        per response; the expensive invariant JSON encoding is cached.
        """
        started=time.perf_counter()
        dynamic_keys={'cache_hit','request_ms','timings_ms','context_cache_hit'}
        prefix=json.dumps({k:result[k] for k in dynamic_keys if k in result},
                          allow_nan=False,separators=(',',':')).encode()[:-1]+b','
        key=id(result['continuous']);hit=key in self.wire_cache
        if hit:
            self.wire_cache.move_to_end(key)
            _,tail=self.wire_cache[key]
        else:
            tail=json.dumps({k:v for k,v in result.items() if k not in dynamic_keys},
                            allow_nan=False,separators=(',',':')).encode()[1:]
        encode_ms=(time.perf_counter()-started)*1000
        stage=time.perf_counter()
        body=prefix+tail
        if compressed:body=gzip.compress(body,compresslevel=1,mtime=0)
        gzip_ms=(time.perf_counter()-stage)*1000
        self.wire_cache[key]=(result['continuous'],tail)
        if len(self.wire_cache)>4:self.wire_cache.popitem(last=False)
        return body,{'json_ms':encode_ms,'gzip_ms':gzip_ms,'raw_bytes':len(prefix)+len(tail),'wire_cache_hit':hit}

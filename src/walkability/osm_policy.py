"""Shared pedestrian tag, width, grade and topology policies."""
import re

PUBLIC = {"yes", "designated", "permissive", "official"}

ROAD_CLASSES = {"motorway", "motorway_link", "trunk", "trunk_link", "primary",
                "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link",
                "unclassified", "residential", "living_street", "service", "road", "track"}

WALK_DEFAULT = (ROAD_CLASSES - {"motorway", "motorway_link", "trunk", "trunk_link"}) | {
    "footway", "pedestrian", "path", "steps"}

def walking_directions(tags: dict[str, str]) -> tuple[bool, bool, str]:
    """Conservative public-access research policy, not a legal access oracle."""
    t = {k: v.strip().lower() for k, v in tags.items()}
    highway, foot, access = t.get("highway", ""), t.get("foot", ""), t.get("access", "")
    if t.get("area") == "yes":
        return False, False, "area_requires_polygon_model"
    if highway in {"construction", "proposed", "abandoned", "disused", "motorway", "motorway_link"}:
        return False, False, "excluded_highway"
    if any(t.get(k) for k in ("access:conditional", "foot:conditional", "oneway:foot:conditional")):
        return False, False, "conditional_access_unresolved"
    if foot and foot not in PUBLIC:
        return False, False, "foot_restriction_or_unknown"
    if not foot and access and access not in PUBLIC:
        return False, False, "access_restriction_or_unknown"
    if not foot and t.get("motorroad") in {"yes", "1", "true"}:
        return False, False, "motorroad_requires_explicit_foot_permission"
    if not foot and highway not in WALK_DEFAULT:
        return False, False, "no_default_pedestrian_permission"
    if t.get("sidewalk") == "separate" or t.get("sidewalk:both") == "separate":
        return False, False, "use_separately_mapped_sidewalk"
    direction = t.get("oneway:foot", "no")
    if direction in {"yes", "1", "true"}:
        forward, reverse = True, False
    elif direction == "-1":
        forward, reverse = False, True
    elif direction in {"no", "0", "false", ""}:
        forward = reverse = True
    else:
        return False, False, "pedestrian_direction_unresolved"
    # General vehicle oneway does not impose a pedestrian direction.
    forward = forward and (not t.get("foot:forward") or t["foot:forward"] in PUBLIC)
    reverse = reverse and (not t.get("foot:backward") or t["foot:backward"] in PUBLIC)
    reason = "explicit_foot_permission" if foot else "assumed_public_highway"
    return forward, reverse, reason if forward or reverse else "directional_foot_restriction"

def grade(tags: dict[str, str]) -> tuple[str, str]:
    layer = tags.get("layer", "").strip()
    if not layer:
        if tags.get("bridge", "no") not in {"no", "false", "0", ""}:
            layer = "inferred_bridge"
        elif tags.get("tunnel", "no") not in {"no", "false", "0", ""}:
            layer = "inferred_tunnel"
        else:
            layer = "0"
    return layer, tags.get("level", "").strip() or "outdoor"

def width_metres(tags: dict[str, str]) -> tuple[str, str]:
    for key in ("width", "est_width"):
        value = tags.get(key, "").strip().lower()
        if re.fullmatch(r"\d+(?:\.\d+)?\s*(?:m|metres?|meters?)?", value):
            width = float(re.match(r"\d+(?:\.\d+)?", value)[0])
            if width > 0:
                return str(width), key
    return "", ""

class Components:
    def __init__(self):
        self.parent = {}
        self.size = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x], self.size[x] = x, 1
        while x != self.parent[x]:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            if self.size[a] < self.size[b]:
                a, b = b, a
            self.parent[b] = a
            self.size[a] += self.size[b]

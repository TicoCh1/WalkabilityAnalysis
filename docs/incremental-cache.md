# Incremental city vector and 10 m cache updates

`python -m walkability update-cache` applies metric native-road edits to a verified city release. It writes a new vector release and a complete format-2 cache inside a separate job directory. The registered base release is never overwritten. A change may influence several kilometres or a long network detour; there is no fixed invalidation radius.

```powershell
& .venv/Scripts/python.exe -m walkability update-cache --config config/shanghai-outer-ring.json --road-edits road-edits.json --output outputs/pipeline/shanghai/local-edit --dry-run
& .venv/Scripts/python.exe -m walkability update-cache --config config/shanghai-outer-ring.json --road-edits road-edits.json --output outputs/pipeline/shanghai/local-edit
```

`--dry-run` generates the updated vector, cell inventory, origins, anchors and influence plan, without routing or publishing updated timefields. The second invocation resumes the same owned job. `update-plan.json` records reuse/rebuild counts and reasons; `update-result.json` confirms validation and completion. `--base-cache PATH` selects a previous verified incremental cache for subsequent edits. Omit it to use the configured `cache.path`.

## Road edit contract

The input is a JSON document with `schema_version: 1`, optional `dataset`, and `roads` / `nodes` arrays. Coordinates use the selected city's metric CRS. Road identities come from the native vector's `physical_ids.json`; when that file is absent the explicit fallback is `physical:INDEX`. Node indices refer to `graph.bin` and remain identities even when two nodes have the same coordinates. Existing node and road indices are preserved. New identities append; removals leave tombstones.

```json
{
  "schema_version": 1,
  "dataset": "shanghai-outer-ring",
  "roads": [
    {
      "physical_id": "EXISTING_PHYSICAL_ID",
      "forward": {"move_s": 80, "delay_s": 15},
      "reverse": null
    }
  ]
}
```

Omitted properties retain their existing values. `forward` follows the physical polyline; `reverse` opposes it. Each enabled direction supplies positive `move_s` (total movement seconds for that road) and optional nonnegative `delay_s` (default zero when a direction is supplied). `null` disables that direction. Movement costs retain their values when geometry changes, so explicitly supply new costs if the intended length/speed policy changes.

Use `{"physical_id": "EXISTING_PHYSICAL_ID", "action": "remove"}` to remove a road. An upsert can supply `from_node`, `to_node` and `points: [[x, y], ...]`. A new road needs those properties and at least one enabled direction. Its polyline endpoints must match the declared native node identities. Node edits use `{"index": 123, "xy": [x, y]}`; appends must be consecutive. Moving an existing node requires explicit geometry edits for every incident road. No planar intersection or coordinate-based merging creates connectivity automatically.

These are edits to the retained eligible native graph. Acquisition-time tags and previously discarded road geometries are not recreated. To restore a previously filtered road, provide its geometry, endpoints and costs as an explicit upsert. The existing whole-component filtering policy is reapplied after editing; resulting removals participate in influence detection.

## Work that is reused

Only physically changed road geometry is rasterized. Untouched road/cell visit intervals are copied verbatim. Existing cell IDs remain stable; newly encountered cells append. Unreferenced cell tombstones do not enter the road-slot mask. Native `graph.bin`, `physical_ids.json`, `cells.bin` and a metric `roads.gpkg` with an RTree form the new vector release under `graphs/DATASET/`.

Origins, topology chains, anchors, dead-end aliases, boundary masks and compact indices are refreshed across the release. These metadata passes and output writes still scale with the city. Expensive routing and residual/rANS encoding run only for the selected fields. An unchanged field's original ANS stream and overflow values are copied, its anchor header is remapped, and its side metadata is grouped into new containers. The final cache is complete and contains its own field pack, rather than reading through a chain of parent cache packs.

`field-max-times.npy` records exact finite maxima for newly routed anchors and certified upper bounds for inherited legacy anchors. `geometry-cumulative.npy` preserves the exact per-road cumulative coordinates used during origin/anchor preparation. It prevents changes to an earlier road from moving unrelated later anchors through floating-point cancellation, including across repeated incremental edits. Neither optional index changes the format-2 quantizer or compressed field record format.

## Influence rule

A 3 km output window does not limit the route used to reach its pixels. Deletions or cost increases can change an old shortest path; additions or cost reductions can introduce a new one through roads far outside that window.

For each potentially reusable full anchor, the updater rejects changed source identities and windows overlapping the old or new changed geometry. It then runs one multi-source reverse search on the old directed graph, seeded at the tails of every changed old/new arc. This gives a lower bound on the unchanged prefix before a route first encounters an edited arc. If that prefix can arrive before the old field's finite arrival upper bound, the field is rebuilt. A conservative numerical margin includes ties. Original edge-interior departure costs and entry-delay waivers are preserved.

For a legacy cache without a bound index, the frozen residual curve, symbol upper interval edges and rounded absolute overflow values provide safe old-truth upper bounds. Only coarse routing candidates need their symbols decoded to tighten those bounds. No citywide routing pass is needed to upgrade a legacy release.

Finite bounds alone cannot protect previously unreachable pixels. If directed connectivity may expand, the updater compares source reachability on the old and edited SCC condensation graphs. Windows overlapping newly reachable physical roads are also rebuilt, even when the connection requires a very long route. Reachability masks are shared across source-component groups. Alias and reconstruction dependencies are regenerated from the edited topology, so an old alias is never silently reused as a new full field.

This rule deliberately overestimates some affected fields. A city-scale edit or a strategically important connection can legitimately invalidate most of a city; restricting such an update to a small radius would be incorrect.

## Validation, resumption and downstream products

The producer processes missing anchor IDs, rather than a contiguous suffix. Committed chunks and field counts are checkpointed; an interrupted uncommitted pack/index tail is discarded on resume. A byte budget guard applies to copied and newly generated field packs. Ownership protects configurations and source sizes/modification times; a changed edit document or base release requires a new output job. SHA verification is not used.

All newly generated streams receive decode/reencode and finite-count validation. Unchanged streams inherit the verified base's storage validation. Up to 32 affected-origin queries, plus the ordinary release sample, are checked against fresh exact native routing. The manifest distinguishes these inherited fields from freshly validated fields. A cache becomes reusable only after `status=complete` and `verification=passed`.

With the same configuration and output directory, `run --stages coverage,features,...` uses the new graph/cache. Coverage, descriptors, fitted layouts and terrain are not copied from the original job. Facility export refuses historical attachments for edited roads until a matching attachment release exists. This command updates the city vector/timefield release; it does not monitor QGIS edits or import a modified GeoPackage automatically.

Regression coverage lives in `tests/test_cache_update.py`. It checks cost/geometry/direction edits, additions, deletions, newly reachable targets, long-detour influence, no-op and chained updates, legacy releases, source guards, downstream selection and native interruption with an uncommitted tail. Incremental fields are compared with independent full native builds on the same edited graph/anchor inputs.

The [11-test regression record](incremental-regression-validation.json) also compares every road/cell visit against a fresh full native rasterization. In the [retained Shanghai city exercise](incremental-city-validation.json), one central directed road cost edit reused 55,594 of 60,914 full fields (91.3%) and rebuilt 5,320. Every resulting compressed field record matched a fresh full-city native build; 96 reconstructed origin queries also matched exactly. This measures routing reuse for that edit, not a general wall-time speedup guarantee.

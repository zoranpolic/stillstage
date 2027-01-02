# Manual caption protection (opt-in)

Add `caption_protection` to a **still shot** to protect author-marked action. Without this record, existing head-only caption placement and pixels remain unchanged. This feature does not detect hands or infer actor identities.

The record has `source_size: [width,height]`, `source_sha256` (full still-file SHA-256), `coverage` (`complete`, `partial`, or `unknown`) and `regions`. Each region has a unique `id`, `owner`, `rect: [x0,y0,x1,y1]`, and `frames: "all"` or `[start,end]`. Rectangles are half-open in original source pixels; intervals are half-open shot-local frames. Complete means the author declares the intended protection set, not that a detector found every action. Empty or partial metadata cannot establish action clearance. Source bytes/dimensions are checked before output and rechecked before layout.

An owner is `plate` (camera mapping only) or `actor:<name>` matching exactly one final actor's persisted `name` or `label`. Actor zones follow its original pivot and final transform, then the camera. Missing/ambiguous owners remain unknown. Automatic cutout components generally have no character labels: names in a descriptive annotation do not bind those components. Never guess by nearest box or ignore a held prop because it is classified as a prop.

At every cue frame across all intersected shots, try the existing band, the other band, then readable left/right insets. Check heads, marked regions and the full opaque caption panel. Insets retain the standard base font and at most two lines. No clean readable candidate means the existing placement remains, with unresolved diagnostics. Explicit top/bottom overrides stay put but still report collisions. No automatic gutter, picture shrink or timing rewrite is used.

Reports separately retain head status, combined status, action status, candidate bounds/readability and source/region provenance. An editorially accepted nonzero overlap is still a collision, never strict clearance. A small editorially accepted overlap can be retained with an explicit position override; no global tolerance is introduced. Unsupported transitions/viewports and per-cue gutter mapping are unknown. Global gutters retain their existing separate geometry report. Clip action tracks are outside this feature.

Descriptive acceptance notes with placeholder hashes and unbound character names are not executable input. Geometric clearance of supplied regions is not anatomy, unmarked-action, film-quality or release approval.


## Explicit prepared layers

For a merged cutout without character names, replace a region's owner string with:

```json
{"actor_index": 0, "layer_sha256": "<full layer-file SHA-256>", "bbox": [0, 0, 1600, 900], "base": [800, 900]}
```

Also add `prepared_scene_sha256` (full hash of the exact selected `scene.json`) to the protection record. Replace illustrative bounds/pivot with the scene's values. Indices are zero-based in the selected scene's actual `actors`, excluding framing extras. Bind full source hash/dimensions as before. Multiple regions may share one merged layer.

The selected scene, rendered and framing layer bytes, original bounds/pivot and final actor are checked around layout. Source/scene/layer replacement, reordering or safe-original staging without the bound actor remains unknown. No index remapping or alpha-majority ownership is attempted. Reports include expected binding and observed status. File checks are bounded freshness, not an atomic filesystem snapshot or proof that arbitrary custom backends read those bytes. New output folders may produce different scene bytes and need a new binding. Annotation evidence is attached to a context copy, preserving backend render/cache identities.

## Camera-only output and diagnostic scope

When the final `actual_mode` is `camera_only_original`, there is no moving cutout. Mark regions on that original picture with `owner: "plate"`. An actor binding cannot be silently carried across the safe replacement: it reports `unknown`, reason `safe_replaced`, beside `actual_mode`. Verify the final mode before authoring ownership; the story's object type does not establish which rendered layer contains it.

`action_status` measures only supplied action regions at the actual selected panel. `head_status` reports heads there; combined `status` remains collision/unknown if either requires attention. Action can be clear while the panel still covers a head. Insets balance two lines at the same font/line budget; centered/default captions retain previous wrapping. Valid existing inset overrides stay with honest diagnostics; invalid/unreadable requested insets raise controlled validation errors.

# Caption zone inspection

`stillstage caption-zones SPEC --shot NAME --layers DIR` prints JSON diagnostics for explicitly selected existing layers. Use inline `caption_protection` or `--regions proposed.json`, never both. This does not prepare images, run models, choose a final-cut cache, change a spec or accept an owner.

Prepared source and actor paths must be absolute. Actor PNGs must natively be eight-bit RGBA; sixteen-bit conversion is refused. Source and plate PNG dimensions must match the scene. Bounded captured bytes are hashed and decoded from the same payload, with input freshness checked before returning.

Coverage and owner candidates are numerical alpha observations, not semantic ownership or caption clearance. Every candidate needs author acceptance and verification against the actual final context. Explicitly selected layers are not proof they were used in a film.

The command writes only to stdout. Shell redirection can truncate a file before the command starts; never redirect into an input. Existing files, inputs, scenes and caches are not edited by the helper. There is no protected `--out` option in this first version.

Eligibility limits are four MiB per JSON, 128 MiB per encoded image, 16,777,216 pixels, 64 actors, 256 regions and a 512 MiB working-set estimate. The pixel/actor combination can be refused before reaching those individual maxima. This is an admission estimate, not a measured peak-memory guarantee.

## External region proposals

`--regions proposed.json` requires a JSON **object** with a `regions` list, not a bare list. For example, for a neutral image at least 4 by 4 pixels:

```json
{
  "regions": [
    {"id": "held-object", "kind": "held_prop", "rect": [1, 1, 4, 4], "frames": "all"}
  ]
}
```

Rectangles use source-pixel half-open `[x0, y0, x1, y1)` coordinates and must fit the selected source. `coverage` is optional; omitting it keeps coverage `unknown`. Add `"coverage": "partial"` only when that describes your authored coverage. Inline `caption_protection` and `--regions` remain mutually exclusive.

You do not need to invent source or layer hashes for an unbound proposal. The helper observes hashes from the selected existing inputs and prints draft owner candidates for explicit human review. That observation does not accept an owner, upgrade coverage or prove final-cut caption clearance.

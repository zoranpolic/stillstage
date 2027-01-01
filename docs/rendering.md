## Still-shot renderers

`stillstage cut --renderer fast2d` (the default) composites each frame with OpenCV: the plate cropped by the
camera, then each figure rotated and scaled about its base point. The Blender scene is flat layers under an
orthographic camera, so the geometry is the same; only edge resampling differs slightly (soft edges blend in
sRGB rather than linear light). `--renderer blender` renders through Blender instead. On one observed 7-shot,
33.5-second set on a single Mac, the whole cut took 80 s with fast2d against about 420 s with Blender; this is
one measurement, not a guarantee.

# Render backends

Commands below run from the repository root. [Documentation index](../README.md#documentation).

## Render farms

`--backend package.module:factory` swaps the local renderer for your own. The factory returns an object with
`render_stills(shots, out_dir, fps, res) -> list[str | None]`, one clip path per shot or `None` to fall back.


### Incremental recuts

`stillstage cut shots.json out/ --changed` opts into strengthened local still-clip
cache checks and adds `changed.reused` / `changed.rendered` index lists to the
report. Reuse requires matching source and override-mask contents, frames,
camera plan, fps, resolution, runtime identities and verified output bytes.
Caption-only edits reuse picture clips; joining, captions and final checks still
run. First use of this option can rebuild clips previously cached without it.
The option currently requires the local backend. Default cache behavior is
unchanged. Safety decisions and smear checks still run; a required safe retry
renders its corrected clip rather than claiming reuse.

Imported `kind: "clip"` shots also publish a content-verified receipt under `--changed`. Their source and
optional `after_still` bytes, shot settings (including frame/trim limits), FPS, resolution, renderer/cache
implementation and FFmpeg executable identity are bound. Unchanged output bytes are verified before reuse;
legacy outputs without a receipt are rendered once. Inputs and the encoder are checked again before any new
receipt is published. Normal cuts keep rendering imported clips as before. Talking and rig shots are not
covered by this cache. Captions, final assembly and QA still run; this is not a complete-cut cache or a
measured speedup claim. Per-shot `clip_cache_hit` and `changed.reused`/`changed.rendered` record these decisions.

### Automatic camera moves

A still shot without `preset` gets one from its composition. Faces (estimated head boxes, weighted by size)
pull the camera toward them (`pushL`/`pushR`) when they sit off centre; a centred group gets a slow `push`,
and a centred group spanning most of the frame a `pull` that reveals it. A lone figure near one edge pans
into the open side. The choice and its reason are recorded per shot (`preset_choice`) and shown on the
review sheet. It reads geometry only, not story: set `preset` wherever the scene calls for a specific move.

The additive `matting_cache` report gives the number of published entries, stored
bytes and decimal MB (1 MB = 1,000,000 bytes) under `STILLSTAGE_ALPHA_CACHE_DIR` when set, otherwise the output's `matting` folder.
This best-effort filesystem snapshot counts regular files named with a 64-character
lowercase hex key plus `.npz`; it does not load or validate array contents. Locks,
temporary files and quarantined corrupt entries are excluded. `scan_complete` is
false if scanning encounters an error; concurrent changes may affect the snapshot.
An absent cache reports zero without creating it.

Empty per-key `.lock` files intentionally persist. Never unlink them after unlocking:
a waiting process can retain the old inode while a new caller locks a replacement,
allowing two writers for the same key. These small coordination files are excluded
from the published-entry size report.

### Review-sheet reuse

Explicit `--changed` cuts may reuse `review-first.jpg` when its typed receipt, artifact SHA-256,
ordered selected clips, review plans/layers, risk labels and rendering dependencies still match.
Caption text and the joined movie are not review-sheet inputs. Caption sheets, clock checks and
edge QA still run on every cut. The first changed cut builds a fresh sheet; it does not promote
an older unreceipted JPEG. Hashing and the first cache warmup have a cost, so this is not a
blanket edit-speed guarantee. Missing frames, black decoded frames and incomplete masks are
shown as before but are never cached. Receipt failures are advisory.

Review-cache fingerprints include loaded Python pixel-reader code/defaults, the resolved NumPy,
OpenCV and Pillow imaging extensions, and the OS build. This binds a known pixel-reader scope,
not every transitive system library. Unknown callable or extension fingerprints bypass reuse.
An artifact-hash error after a successful build still publishes the JPEG, without a promotable
receipt; cache diagnostics disclose that error.

### Final QA and processing time

Supported captioned cuts can share one final-video decode for all-frame edge checks
and selected caption frames. The independent frame clock still uses the expected
spec count; stream completeness uses the actual scheduled film count. No-caption
or unsupported inputs use the legacy paths before decoding. A launched shared failure can recover once only with verified empty owned group,
joined readers and unchanged finished movie: a fresh strict all-frame edge decode
and independent clock must succeed. Unknown ownership/live readers/source changes
or failed strict recovery remain fatal; a later caption-JPEG write error remains advisory. Encoding and audio commands are unchanged.

`total_s` covers processing through caption/review sheets and matting metadata,
excluding final report JSON serialization/write and interpreter startup/shutdown.
In shared mode, `shared_final_decode_s` is inside final QA and includes caption
sampling; late `caption_sheet_s` covers JPEG assembly/write. Nested diagnostics
are not additive, and historical pre-sheet totals have a different scope.

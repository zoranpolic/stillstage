# Video pixel aspect ratio

Stillstage's stock video encoders explicitly declare square pixels (sample aspect
ratio `1:1`). FFmpeg uses a final `setsar=1` filter rather than an inferred
output display ratio. Some filters round odd requested dimensions: for example,
a 721px clip request can produce 1280×720 pixels. An output display ratio computed
from the request would then override square pixels incorrectly. The final filter
uses the actual negotiated frame dimensions and changes no pixel samples.
Final finishing also accepts file inputs whose dimensions may differ from `res`.
It therefore applies a final `setsar=1` identity filter after captions/gutters,
or a simple `setsar=1` video filter when there is no complex graph. This does not
scale, crop, convert pixel format or change frame rate. The two Blender scene
builders explicitly set both render pixel-aspect values to1. Existing
`setsar=1` filters elsewhere remain in place.

The declaration covers title cards, fast2d shots, frame-exact joins, final and
fused caption finishes, imported clips and held tails, talking shots, storyboard
parts, and full or resized rig video. Copies of a newly encoded talking or rig
part inherit its metadata. A caller-supplied `join_exact(encoder_cmd=...)` remains
an external encoder contract; the stock caller supplies `finish_command`, which
has the declaration. An arbitrary external command is not rewritten.

Movie bytes, encoded headers and packet bytes can change when metadata changes.
A decoded-pixel comparison should compare frame data records, timestamps and
counts, not complete `framemd5` text: its sample-aspect header may legitimately
change. Pixel equivalence must be checked within the same host/tool environment;
this is not a claim that different FFmpeg or Blender installations produce the
same compressed movie.

No existing movie is modified or normalized. Still render caches bind their
renderer source (including the Blender script); imported-clip receipts bind
`clips.py`, so old receipts cannot silently retain an output from before this
change. Layer preparation and raw matting code are unchanged. Talking and rig
parts are rendered into fresh staging outputs; storyboard parts are regenerated.
Watch revisions copy the newly built movie and keep earlier revisions intact.

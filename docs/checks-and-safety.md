# Checks and visual safety

Commands below run from the repository root. [Documentation index](../README.md#documentation).

## Checks

`report.json` is written for every cut:

- **clock**: encoded frames must equal the shot list's total. Joins decode every clip and pipe raw frames into
  one encoder, because the ffmpeg concat demuxer can drop or duplicate a frame at a join.
- **edges**: frames whose top or bottom strip is black, meaning the camera showed past the picture.
- **smear scan**: each still shot's source is aligned to sampled frames (ORB + partial affine), and 32-px blocks
  that lost most of their detail are flagged. Marked frames go to `out/smear/`. Run it alone with
  `stillstage smearscan shots.json out/`.

## Visual safety

Captions default to shot-aware placement. The planner checks explicit non-prop
actor head boxes through every camera/motion frame the caption spans, then chooses
the less obstructive top or bottom panel. Equal scores prefer bottom; missing head
metadata also uses bottom as an unverified heuristic. Background people outside
the detected actors remain unverified, even when detected-head overlap is clear. Set `"caption_pos": "top"` or
`"bottom"` on a caption to override it. `report.json` records collisions and
unknown coverage, including clips or missing actor metadata; an override does not
turn an unknown case into a certified safe placement.

The camera widens before shifting to retain complete non-prop figures, including
feet. Source edges and aspect ratio can make a full fit impossible; these frames
remain listed in the shot's framing diagnostics. Bounding boxes are geometry
heuristics, not semantic face or anatomy detection.

Still shots accept `"safe": "auto"` (default), `true` (force the original still
with camera-only motion), or `false` (explicitly allow cutout motion). Auto uses
prep alpha statistics and a smear check. The local backend retries a flagged
cutout once with the untouched source plate and no actor layers. It never loops
until a check passes. Risk and the actual render mode appear per shot in
`report.json`; the score is a policy heuristic, not a probability. Current policy
thresholds are 35% semi-transparent foreground or 8% discarded alpha mass; prep
implementations that expose only pixel fractions are identified separately.
Unknown stats conservatively use the original still. Custom render backends must
implement the corresponding safety/report interface; unsupported backends are
explicitly marked rather than assumed safe. Original-still fallback sacrifices
independent figure motion to preserve the source artwork.


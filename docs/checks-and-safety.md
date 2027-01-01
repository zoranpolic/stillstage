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
- **show-through** (before rendering, about half a second per shot): the rest frame and the frame of largest
  figure movement are drawn twice, over the filled background and over the untouched source. Patches where
  they differ are fill a viewer would see. `through_pct` counts fill seen *through* a figure (a translucent
  cutout); `revealed_pct` counts fill revealed *beside* a moved figure. Thin edge halos are ignored.
- **review sheet**: `review-first.jpg` holds the worst frame of every shot worth a look, with seen fill tinted
  magenta, then shots the smear scan still flags, then shots that fell back to the original still by themselves, with the
  reason (shots the shot list forced with `"safe": true` are left out). `report.json` lists the same shots under `review_first`. With nothing to review, no sheet is written.
- **caption sheet**: `captions.jpg` holds one small tile per caption from the finished cut, at the caption's
  middle frame, so a caption over hands or action is spotted in one look (fix it with a per-cue gutter).
- **machine**: CPU count and the 1-minute load average at start and end, so timings from a busy machine are
  not mistaken for tool speed.

## Visual safety

Captions default to shot-aware placement. The planner checks explicit non-prop
actor head boxes through every camera/motion frame the caption spans, then chooses
the less obstructive top or bottom panel. Equal scores prefer bottom; missing head
metadata also uses bottom as an unverified heuristic. Background people found by
any cutout model are checked too (see below); people no model finds remain unverified. Set `"caption_pos": "top"` or
`"bottom"` on a caption to override it. `report.json` records collisions and
unknown coverage, including clips or missing actor metadata; an override does not
turn an unknown case into a certified safe placement.

The camera widens before shifting to retain complete non-prop figures, including
feet. Source edges and aspect ratio can make a full fit impossible; these frames
remain listed in the shot's framing diagnostics. Bounding boxes are geometry
heuristics, not semantic face or anatomy detection.

Background people that no kept cutout contains stay in the background plate. Prep
records, from every cutout model's matte, the foreground regions outside the kept
figures (`framing_extra` in `scene.json`); they never move, but the camera and the
caption planner keep them in view like figures.

Still shots accept `"safe": "auto"` (default), `true` (force the original still
with camera-only motion), or `false` (explicitly allow cutout motion). Auto uses
prep alpha statistics and a smear check. The local backend retries a flagged
cutout once with the untouched source plate and no actor layers. It never loops
until a check passes. Risk and the actual render mode appear per shot in
`report.json`; the score is a policy heuristic, not a probability. Current policy
thresholds are 35% semi-transparent foreground or 8% discarded alpha mass; prep
implementations that expose only pixel fractions are identified separately.
Unknown stats conservatively use the original still. In auto mode a shot whose
show-through check finds more than 1% of the frame seen through a figure goes
straight to the original still, before any render (reason `show_through`). A shot
that would reveal more than 1% of fill beside its figures keeps moving but with
gentler idle motion (scaled to 0.6, then 0.35, recorded as `motion_scale`); it
stays on the review list, because less motion hides a poor fill without repairing it. Custom render backends must
implement the corresponding safety/report interface; unsupported backends are
explicitly marked rather than assumed safe. Original-still fallback sacrifices
independent figure motion to preserve the source artwork.


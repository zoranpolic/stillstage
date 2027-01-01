# Drafts

`stillstage cut shots.json out --draft` (or `stillstage quick art/ out/ --draft`) makes a fast preview:

- 540p with the fast 2D renderer, and the fastest x264 preset for the stills and the final film;
- the background behind each figure is filled at half resolution;
- actor layers are saved with fast PNG compression (larger files, identical pixels);
- the post-render smudge scan is skipped and reported as skipped, not passed.

The checks before rendering still run (show-through, motion damping, caption placement and framing), as
do the final frame-count and dark-edge checks. Shot timing is identical to a full-quality cut, so a draft
predicts its pacing exactly. Titles, imported clips and talking or rig shots keep their own encoder
settings.

An explicit `--res` or `--renderer` that conflicts with draft mode is rejected. From Python,
`cut(..., draft=True)` does the same; the defaults (1080p, fast 2D) are unchanged when `draft` is false.

The report's `draft_profile` records what the draft changed. A draft is for judging pacing and framing,
not a release: cut again without `--draft` for the full-quality film.

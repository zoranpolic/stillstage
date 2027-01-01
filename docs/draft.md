# Drafts

`stillstage cut shots.json out --draft` (or `stillstage quick art/ out/ --draft`) makes a fast preview:

- 540p with the fast 2D renderer, and the fastest x264 preset for the stills and the final film;
- the background behind each figure is filled at quarter resolution (a soft smear either way, mostly hidden behind the figure);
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

## Faster cutouts on a Mac (optional)

`STILLSTAGE_DRAFT_ACCEL=coreml` runs the cutout models through onnxruntime's CoreML provider for drafts
only. On a 10-core Apple M1 Max the full 81-shot test film drafted in 93 s instead of 110 s. Mattes
differ slightly from the CPU ones (in that film, one near-tied still picked the other model), so drafts
made this way are not byte-identical to CPU drafts, and the matte cache keeps them apart. Full-quality
cuts always use the CPU. Each run spends 10 to 20 seconds preparing the models first, so this only pays
off for long drafts: the seven-still test film took 30 s with it and 14 s without. Use it for drafts of
roughly 50 or more stills. If the models are not ready within `STILLSTAGE_COREML_TIMEOUT` seconds (default 60)
the draft uses the CPU. The timeout only bounds the wait: the unfinished preparation is not cancelled and
competes for the CPU and memory until it ends. The cut report lists `inference_provider_priority`, the first
provider registered for each model (parts of a graph CoreML cannot run still run on the CPU). Stills prepared
with acceleration are never reused by a later cut, with or without it; full-quality and CPU drafts keep their
usual reuse.

# Changelog

## 0.4.0

Faster drafts and a visible progress line. Default behaviour stays on the CPU.

- Drafts fill the background behind figures at quarter resolution (was half). On a 23-still sample of illustrated stills the fill was about 6x faster, with a mean difference of about 3.5/255 inside the filled area; on the full 81-shot test film every pre-render show-through value and motion decision was unchanged. These are observations on that material, not general bounds.
- Joining reads the next shots ahead while encoding (bounded by a byte budget), so shot decoders overlap the encode. Output is unchanged.
- Experimental, opt-in CoreML cutout inference for long drafts on macOS (`STILLSTAGE_DRAFT_ACCEL=coreml`). It has been measured on one Mac only, it can be slower on short drafts because of model compilation, and accelerated layers are never reused. The CPU remains the default.
- A CI job checks that the test suite passes without FFmpeg.
- A live progress line on the terminal (stills prepared and rendered, current stage); silent when the output is not a terminal.

## 0.3.0

Faster first cuts, and easier review.

### New
- `stillstage quick art/ out/ [--music song.wav] [--draft]`: plan and cut a folder of stills in one command.
  A draft goes to `out/draft/`; running again without `--draft` cuts the full-quality film from the same
  plan (including your edits to `out/shots.json`) and reuses the draft's cutouts.
- `stillstage plan` accepts a folder of stills (`--seconds` / `--total`).
- Draft mode (`--draft`): 540p, fast renderer and encoder, half-resolution background fill, a single encode.
- Automatic camera moves: a push toward the faces, a pan toward open space, or a pull back for wide groups.
- Caption gutter: `"caption_layout": "gutter"` keeps the whole picture above the captions; `"gutter": true` on
  one caption does this only for the shots under it.
- Review aids: `review-first.jpg` (shots to check first, with revealed fill tinted) and `captions.jpg` (one
  tile per caption).
- Show-through check before rendering; idle motion is damped when it would reveal filled background.
- Matting provenance (models and library versions) in the scene and cut reports.
- `framing_exclude_boxes` override for static scenery mistaken for a figure.

### Faster
- Model cutouts are cached and shared between draft and full-quality cuts (`out/matting/`).
- Shots start rendering as soon as their layers are ready; imported clips render alongside the stills.
- One set of model sessions is shared by all prep threads (less memory).
- Contiguous background plates for warping, one-pass dark-edge checks, and shorter frame sampling.

### Changed
- Prepared layers are keyed by the installed rembg, onnxruntime, numpy, Pillow and OpenCV versions, the platform, and the digest of each cutout weight file rembg would load (found the way rembg finds it, without downloading). Upgrading any of them prepares the stills again instead of reusing old layers; if a weight file cannot be located, prepared layers are not reused. Other changes (for example a different CPU with the same libraries) are not detected; use a fresh output folder if in doubt.
- Six prep/render workers by default (fewer on machines with under six cores); `--workers` still overrides.
- At most two cutout-model runs at once across those workers (`STILLSTAGE_INFER_CONCURRENCY`, 0 for no limit). On the full test film this kept the same output with about 2 GB lower peak memory.
- `rembg` is supported from 2.0.61 to 2.0.91.
- An empty preset in a CSV shot list now means "choose automatically".
- Single encode: joined frames go straight into the finishing encoder (captions and audio), so the film
  is encoded once instead of twice and there is no `raw.mp4`. On the comparison fixture this measured
  slightly higher quality against a lossless reference; it is not a universal quality guarantee. Frames,
  framing, caption timing, audio and frame counts are unchanged.

Apart from that deliberate encoding change, matched-environment regression checks found full-quality
films byte-identical before and after the speed changes. This is an observed result for those inputs and
settings, not a guarantee across model or library versions.

## 0.2.0

First public release.

# Changelog

## 0.8.2

First-run polish and safer output files. With default settings the pictures in a rendered movie are unchanged from 0.8.1; movie files now carry an explicit square-pixel tag.

- Output movies declare square pixels (SAR 1:1), set after the final frame size is known, so editors and strict
  tools read them correctly at any resolution. Pictures are unchanged; existing movies are not rewritten, but
  re-rendered files differ in their metadata bytes. See `docs/video-metadata.md`.
- `stillstage cut` ends with a one-line summary and the review-sheet path on stderr; the full JSON report stays
  on stdout.
- `stillstage presets` says what each camera preset does and how to set one in a shot list.
- `quick` stops with one clear line naming any unreadable image in the folder, and explains that HEIC photos
  need exporting as JPEG or PNG.
- An output resolution the encoder cannot use (for example an odd `--res 721`) is refused at once with one clear
  message, before any picture is prepared, instead of failing partway through the cut. See `docs/resolution.md`.
- `stillstage --version` prints the installed version. `doctor` now tells users who installed from GitHub how to add the cutout tools to that installation, as well as the source-checkout command.

## 0.8.1

A reveal map for authoring motion limits.

- `stillstage reveal-map SPEC --shot NAME --layers DIR [--scale S] --out guide.png` shows, on the original picture, where the still's motion would uncover filled-in background, using existing prepared layers. For each candidate scale (by default 1, 0.6 and 0.35), the JSON sidecar gives the source-grid uncovered area and, for a shot with `reveal_policy`, critical-region measurements using the cut renderer's native QA on that candidate plan. It does not prepare images, accept owners or change a spec, and it refuses to overwrite existing output. On the test film, on one Mac, the three checked shots took about 51, 24 and 3 seconds at full resolution. See `docs/reveal-map.md`.
- Normal rendered movie output is unchanged from 0.8.0 when the helper is not run. The map is a guide for choosing scales and regions, not final-cut clearance.

## 0.8.0

Captions that avoid author-marked hands and props, motion limits that protect marked structure from filled-in background, a talking-shot timing check, exact audio frame timing for lip-sync, a provenance record in each report, and a faster full-quality cut. Caption-protection and reveal policies are opt-in, and the new diagnostic commands run only when requested. With those policies absent, the movie output was byte-identical to 0.7.1 on the test film. Audio-derived mouth-state timing changes where the correction described below applies.

- A still shot may carry `caption_protection`: half-open source-pixel rectangles marking hands, held props or dishes, each owned by the plate or by a prepared layer bound by actor index, layer hash and original geometry, with the still's full hash and size. At every caption frame the layout keeps the existing place if it is clear, then tries the other band and readable side boxes at the normal font, with evenly broken lines; otherwise it keeps the existing place and reports the caption as unresolved. Explicit top or bottom overrides stay where they are, with collision warnings. Reports judge action separately from heads; a changed or replaced layer makes the binding unknown, never silently remapped, and reports the shot's actual mode. See `docs/caption-protection.md`.
- `stillstage caption-zones SPEC --shot NAME --layers DIR` prints, for each marked region, how much of it each prepared layer covers and a ranked owner suggestion that the author must accept; it never changes the spec. See `docs/caption-zones.md`.
- A still shot may carry `reveal_policy`: the same source-bound regions marking structure that must not be covered by filled-in background (a table end, a fence rail), a budget `max_critical_revealed_pct` and `on_exceeded`. Every final frame is measured, and background showing through a marked region must be zero. `report` keeps the shot's motion and records the excess; `safe_original` tries smaller motion in steps, then uses a camera move over the original picture, and says that motion was lost. See `docs/reveal-policy.md`.
- `stillstage talking-sync CUTDIR --spec PATH --vocals PATH` checks each talking shot's mouth openings against the vocal's loudness, after verifying the spec and pose tracks against the cut's report, and prints advisory JSON. A timing failure needs a confident offset (correlation at least 0.5 and more than one frame) or a mouth that stays closed over active audio; weak correlation, near-constant openings and peaks at the search edge are reported as unknown, and a low loud-open ratio is a warning. It is an activity check, not lip-sync approval. Reading WAV files needs the optional audio package: `pip install "stillstage[lipsync]"`. See `docs/talking-sync.md`.
- Mouth states from audio now use exact frame boundaries. At 44.1 kHz and 24 fps they no longer drift ahead of the audio (about 57 ms, 1.4 frames, by the end of a 3.5-minute song), so lip-sync output for 44.1 kHz audio changes; 48 kHz at 24 fps is unchanged. Only complete frames are emitted. Numeric FPS uses its decimal float representation without NTSC snapping. Calls are limited to 32 million input values, 100,000 states and 262,144 samples per window; invalid rates, shapes and nonfinite input are refused.
- Each report records its provenance: the hash of the parsed spec, snapshots of the package's Python-source hashes and bounded cache entry counts.
- Smear checks run on each still as soon as its clip renders, instead of after all clips; an early result is reused only for the same clip content and settings and only when its scan finished. On the test film, on one Mac, the smear stage fell from about 13 s to about 4 s.
- The review sheet is built while the final join encodes. On the test film, on one Mac, the full-quality cut into a new folder fell from about 148 s to about 142 s, with byte-identical output. A failed or interrupted cut now always waits for that sheet before it exits.

## 0.7.1

Faster full-quality cuts into new folders and faster drafts, with byte-identical full-quality output; a mouth-patch helper and smiling drawn mouths.

- The pre-render show-through check keeps a second copy of its result beside the cutout cache (in `gate/`), keyed on file contents instead of paths, so a new output folder reuses it: on the test film, 57 of 61 checks were reused and their summed time fell from 86 s to 5 s, with identical decisions and output.
- The filled background behind each still's figures is now cached beside the cutout cache (in its `fill/` folder), keyed on the still's pixels, the fill mask, the fill settings, the fill code and the OpenCV and NumPy versions. A new output folder no longer repeats the fill: on the 81-shot test film, summed preparation time fell from 392 s to 42 s and the full-quality cut from 187 s to 145 s, with byte-identical output. Damaged or altered entries are set aside and refilled, never used.
- The post-render smear check scans shots with one worker per core instead of four; on the test film that stage fell from about 15 s to about 13 s, with identical results.
- A re-cut hashes each shot's inputs once for both cache checks instead of twice. The check that refuses to keep a cache entry when an input changes during rendering still re-reads every file, and now has tests, as does an input edited just before the cache decision.
- Drafts warp still shots' plate and actors with bilinear instead of bicubic interpolation: about 11% lower summed per-shot render time on the 540p test film, with no difference visible in the frames compared. Normal cuts are unchanged. The report records the requested fast2d still-render setting as `draft_profile.warp_interpolation`; imported clips, rigs, talking shots and storyboards are not warped this way.
- `stillstage mouth-patch STILL --box x,y,w,h --mask MASK` makes the clean patch for drawn mouths from a hand-drawn binary mask and prints the hashes and shot fields to merge. The default fills the mask with one flat color; `--fill strokes` repaints only the old mouth's dark lines and keeps the rest of the skin, for masks large enough to hold an open mouth.
- Drawn mouths take `"mouth_smile"` (0 to 1) to curve the shapes into an upturned smile for characters whose own mouth smiles; 0, the default, keeps the straight shapes. Drawn-only settings on a warp shot are now refused instead of silently ignored.

## 0.7.0

Lip-sync from one song-length track, optional drawn mouths for cartoon stills, rig shots and camera-hint labels in storyboards.

- Talking shots can use `"mouth_mode": "drawn"`: simple drawn mouth shapes for cartoon stills, inside the binary alpha mask of an artist-prepared clean patch, bound by hash to both the patch and the source still. REST and MBP keep the original mouth exactly; the warp stays the default.
- `--camera-hints` (storyboards only, on `cut`, `quick` and `watch`) labels each still with its requested or automatic camera, in a band above the picture. The label says framing was not evaluated; storyboards without it are unchanged.
- Restricted flat RGBA rig storyboards show a static REST composite after pure preflight, with a hash-bound explicit preview fallback; no Blender, cutout model or animated performance is used.
- Talking shots can take their part of one song-length poses track: `"poses_align": "film"` uses the shot's place in the film (title and earlier shots included), and `"poses_start": N` gives an explicit offset. The track must cover the window at the same fps; it is never padded. The report lists each talking shot's window and the hash of the poses bytes that were checked; a poses file changed after that check stops the cut.
- A second cut into the same folder (including `--changed` and `watch` rebuilds) now re-renders talking shots instead of failing because their earlier part exists.
- Storyboards now include talking shots, shown as static images of their still with no mouth motion; their pose track must still validate. Unsupported rig profiles require a hash-bound explicit preview or are refused before output.

## 0.6.3

Serbian captions that render, a storyboard-first watch, and chosen fonts for watch and quick.

- Captions and titles without a chosen font (`--font` or `STILLSTAGE_FONT`) now use the first common system font that has every letter of the text, when one is installed. On macOS the first choice, Arial Rounded Bold, has no Cyrillic and no č, ć, đ or ž, so Serbian captions showed empty boxes; they now fall back to Arial Bold. Text the first choice already covers keeps it: the 81-shot English test film's storyboard was byte-identical. A chosen font is used as chosen.
- `stillstage watch --storyboard` publishes a model-free storyboard revision before each real preview.
- `stillstage watch --font PATH` uses one explicit font for both storyboard and real previews. The font's path and full contents are watched, so replacing or editing it makes a new revision; an invalid font is refused before watch starts.
- Each cut's `report.json` has an advisory `font_coverage` section: which font file was selected for each title line and caption, checked against its cmap, with a warning listing missing code points when a chosen font lacks letters. It never changes the chosen font or the output. See [font coverage report](docs/font-coverage-report.md).
- `quick --font PATH` passes a chosen font through the plan's cuts and follow-ons; it is recorded with the other quick options, so a different font needs `--overwrite` (or refine with `cut --font --changed`).
- `stillstage doctor` reports which caption font this machine would pick for Latin, Serbian Latin and Cyrillic samples, and warns when none has their letters. Advisory only: it does not change doctor's result.
- `quick` says it is reusing the earlier preview's plan, or that options differ from it, whether that preview was a storyboard or a draft.

## 0.6.2

A model-free storyboard preview, and quieter idle cutout threads.

- `cut --storyboard` and `quick --storyboard` make a model-free preview of order, timing and captions: each still is shown whole over a blurred copy of itself, captions sit beside the picture, and no cutout model, matte or layer is touched. It does not animate the actors in stills (imported footage plays), is never release-quality, and keeps its parts in their own folder. A storyboard refuses a folder that holds a draft or normal cut, and a draft or normal cut refuses a storyboard's folder. Rig and talking shots are refused before any output. On one Mac, the 81-shot test film's storyboard took about 13 s from nothing.
- With a rembg whose `new_session` accepts `sess_opts`, cutout sessions turn off onnxruntime's idle-thread spinning, which only changes how idle threads wait. Older rembg versions keep the default. The report's `inference_spinning` reads the setting back from each session and notes when the default was kept; `STILLSTAGE_ORT_SPINNING=1` keeps onnxruntime's default.

## 0.6.1

Quicker camera-move edits and lighter watch revisions.

- The review sheet reuses the tiles of shots that did not change. On one Mac, changing the camera move of one shot shown on the 81-shot test film's review sheet rebuilt one tile and reused nine: the sheet took about 1.3 s instead of 7 s, and the sheet and movie were byte-identical to a full rebuild.
- `stillstage watch` publishes each revision's movie and review images as copy-on-write clones where the filesystem supports them (APFS on macOS; btrfs or XFS on Linux), falling back to a plain copy. A clone initially shares its blocks with the work file, so a 293 MB draft revision took 0.004 s on one Mac; later builds cannot change a published revision, and a long revision history still uses disk as the work file is rewritten.
- New guide, [Working fast](docs/fast-edits.md): drafts, watch and changed-shot re-cuts, with measured times.

## 0.6.0

Faster edits. On one Mac, a warm caption-only edit of the 81-shot test film re-cuts in about 44 s at 1080p (about 72 s before these optimizations); a one-shot draft edit takes about 17 s in `stillstage watch`. Full-quality output is unchanged; drafts are smaller files.

- `stillstage watch` re-cuts each revision in one working directory with the changed-shots path (the draft profile at 540p), then copies the movie, report and review images into the revision's own directory. On the 81-shot test film on one Mac, a save after a one-shot edit rebuilt in about 17 s instead of a full cut of about 100 s.
- The final check and the caption sheet share one decode of the finished movie (edge bands and caption frames together); the independent frame-count check still runs on its own. A failed shared decode is recovered only after proof that its processes stopped and the movie is unchanged, with a strict re-check; anything else fails the cut. On the test film at 1080p, a caption-only edit re-cut went from about 52 s to 44 s with an identical movie, caption sheet and edge counts.
- `--changed` re-cuts reuse the review sheet when its selected shots, their inputs and the code that draws it are unchanged; final QA, the caption sheet and the whole-film checks still always run. On the test film at 1080p, a caption-only edit re-cut went from about 62 s to 52 s.
- The smear check keeps each unflagged result beside its clip, keyed by the clip and still contents, the sampling, the threshold, all package code, the pixel libraries and the ffmpeg build; unchanged clips are not decoded again. Only complete scans are kept (every sample decoded and measured, inputs unchanged during the scan); flagged results are always recomputed. On the 81-shot test film at 1080p on one Mac, a one-shot edit re-cut went from about 72 s to 62 s end to end with identical output.
- The report's `total_s` now includes the caption sheet, matting metadata and review sheet, with their own stage times (`caption_sheet_s`, `matting_metadata_s`, `review_sheet_s`) and a `timing_scope` note. On the test film it matches an external timer within 0.3 s.
- Drafts finish at a lighter quality setting (x264 crf 20 instead of 14, still ultrafast): on the 81-shot test film the draft shrank from about 500 MB to about 300 MB and encoded slightly faster; at 540p side-by-side crops looked the same.

## 0.5.0

Faster edit loops and an environment check. Output is unchanged.

- Faster re-cuts after an edit (`--changed`): the pre-render show-through check keeps its measured result beside the layers, keyed by every input it reads (the plan, scene, plate, figures, source still, all package code and the pixel libraries), validated on read and never kept when the check failed; and verified imported video clips are reused too. On the 81-shot test film on one Mac, re-cutting after a one-shot edit went from about 23 s to about 14 s of reported time (about 18 s end to end) with identical decisions and output.
- Stills whose every shot is marked `safe: true` are only ever shown camera-only from the original, so their background is no longer painted behind the figures. Their layers get a separate directory; a still used by any other shot keeps the normal fill. Output is unchanged.
- Full-quality cuts write figure PNGs with fast zlib compression (level 1, as drafts already did). Pixels are identical; on 20 test stills writing took about a third of the time and the files were about 55% larger.
- `stillstage doctor`: read-only environment check (Python, FFmpeg, rembg, onnxruntime and its providers, existing cutout weights, default workers) with a fix for each problem. It never downloads or runs a model.
- Corrected wording: `quick --music` splits the song evenly and moves each cut to a nearby rise in loudness; it does not detect beats or sections.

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

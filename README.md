# stillstage

Turn still pictures and a shot list into a moving, captioned first cut, with one command.

![Example first cut made from three drawn stills](docs/preview.gif)

stillstage is for storytellers who already have pictures (illustrations, comic panels, storyboards, generated art)
and want to see the film *move* before spending days or credits on full animation. Give it a shot list and it:

1. **cuts out the figures** in each still and fills the background behind them (rembg + OpenCV);
2. **stages each still in Blender**: figures sway and breathe, nearer figures get depth parallax, and the camera
   pushes, pulls or pans. Framing rules keep the camera inside the picture and lift it to keep the tops of detected figures in frame (as far as the cutout found them);
3. **plays video clips** for an exact number of frames, optionally ending on a held still;
4. **lip-syncs character rigs to a vocal track** (mouth poses and blinks from a separated vocal stem);
5. **adds a title card and captions** and joins everything **frame-exact**, so captions never drift;
6. **checks its own output**: frame count, black edges, and a *smear scan* that flags shots where the
   cutout left a blurred hole in the background.

It was built to speed up an animated music-video workflow. A 6-minute, 81-shot first cut renders in about
25 minutes on two machines, against days by hand. It is a first-cut tool: the motion is gentle idle acting and
camera work, not character animation.

## Install

Requirements: Python 3.10+, [Blender](https://www.blender.org/download/) and `ffmpeg` on your PATH. Tested with Blender 5.2.3 on macOS; other recent versions should work but are untested.

```bash
pip install "stillstage[all] @ git+https://github.com/zoranpolic/stillstage"
```

If Blender is not on your PATH, set `STILLSTAGE_BLENDER=/path/to/blender`. On macOS the app in
`/Applications` is found automatically. The cutout model (u2net, about 170 MB) downloads on first use.

## Try the example

```bash
git clone https://github.com/zoranpolic/stillstage && cd stillstage
pip install ".[all]"
stillstage cut examples/shots.json out/
```

You get `out/first-cut.mp4` and `out/report.json`:

```json
{"frames": 312, "encoded_frames": 312, "clock_ok": true,
 "dark_top_frames": 0, "dark_bottom_frames": 0, "smear_flagged": []}
```

The exit code is non-zero if the frame clock or the edge check fails.

## Five-minute walkthrough: CSV to first cut

Allow about five minutes to set up this small plan once dependencies are installed. That is a
walkthrough estimate, not a render-time promise: model downloads, CPU speed and Blender startup
can take longer. Start in a clone of this repository with Python 3.10+, Blender and ffmpeg installed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[cutout]"
ffmpeg -version
ffprobe -version
```

The repository includes three neutral, procedurally drawn stills in `examples/art/`. They need no
image generator or personal photos. This small camera-only illustration shows those source images;
it is made with Pillow, not a Blender render or a demonstration of cutout quality:

![Camera-only illustration of the three neutral example stills](docs/tutorial-preview.gif)

Open [`examples/tutorial-shots.csv`](examples/tutorial-shots.csv):

```csv
image,seconds,frames,caption,preset,name
art/scene1.png,2,,A quiet start,push,opening
art/scene2.png,,48,A wider view,panR,middle
art/scene3.png,2,,The final scene,hold,ending
```

Give each row exactly one duration: `seconds` or `frames`. At 24 fps, 2 seconds is 48 frames.
Seconds must land on a whole frame; use `frames` for timings that do not. Image paths are relative
to the CSV. Quote a caption containing commas. The explicit presets keep this example reproducible.

```bash
stillstage plan examples/tutorial-shots.csv tutorial/shots.json --fps 24
```

This writes a JSON plan with three shots, 144 frames (6 seconds) and shot-length captions. It does
not run a cutout model or Blender. Inspect it before rendering. The planner refuses to replace an
existing JSON unless you supply `--overwrite`; use that flag only when replacing your own plan.

```bash
stillstage cut tutorial/shots.json tutorial/cut --workers 1 --res 360
```

This is a small, silent draft. On first use, rembg may download its model weights; leave network
access and disk space available. Download size and startup time depend on the selected model and
cache state. Cached weights avoid a repeat download. CPU-only cutouts work, but can be slower.

Open `tutorial/cut/first-cut.mp4` and `tutorial/cut/report.json`. Check the image,
caption placement and transitions yourself, then inspect the frame count, black-edge checks and
smear flags. A passing report covers those checks, not artistic or anatomical quality. Render at
`--res 1080` in a new output directory when the draft looks right.

### Troubleshooting the walkthrough

- **Blender not found:** set the executable path, not the app directory. On macOS, for example:
  `export STILLSTAGE_BLENDER="/Applications/Blender.app/Contents/MacOS/Blender"`.
  On Linux, use the installed binary path. Run `"$STILLSTAGE_BLENDER" --version` to check it.
  The CLI searches this variable, PATH, then the usual macOS app location.
- **Missing rembg or ONNX Runtime:** activate the same environment used above and rerun
  `python -m pip install -e ".[cutout]"`. The ordinary `onnxruntime` dependency supports CPU execution;
  a CUDA installation is not required. Check availability without downloading a model using
  `python -c "import onnxruntime as ort; print(ort.get_available_providers())"` and look for
  `CPUExecutionProvider`. If using rembg programmatically, request
  `new_session('u2net', providers=['CPUExecutionProvider'])` for an explicitly CPU-only session.
  This concerns cutouts; Blender has its own rendering requirements.
- **First prep seems stalled or model download fails:** check network access, writable model-cache
  storage and rembg's error output. Installing the package does not pre-download weights. Run
  `stillstage prep examples/art/scene1.png tutorial/prep-check` separately to isolate prep
  from Blender. Choose a new directory if it already contains files.
- **Fractional frame error:** at 24 fps, `0.1` seconds is 2.4 frames and is rejected. Enter an integer
  frame count instead, leaving `seconds` blank. Do not fill both columns.
- **Cutout merges people or leaves a hole:** inspect the still and smear diagnostics, then use the
  shot-list overrides described below. Automatic segmentation is imperfect; a technical pass is
  not a substitute for viewing the draft.

## The shot list

```json
{
  "fps": 24,
  "title": {"text": "A Day at the Fair\nA stillstage example", "frames": 48},
  "shots": [
    {"name": "S01", "kind": "still", "src": "art/scene1.png", "frames": 96, "preset": "push"},
    {"name": "S02", "kind": "still", "src": "art/scene2.png", "frames": 72, "preset": "panR",
     "overrides": {"move": [1]}},
    {"name": "S03", "kind": "clip", "src": "clips/door.mp4", "frames": 60,
     "clip_seconds": 1.5, "after_still": "art/door-open.png"}
  ],
  "captions": [{"text": "Two friends arrive at the fair.", "start": 48, "end": 144}],
  "audio": "music/score.wav"
}
```

Paths are relative to the shot-list file. Caption `start`/`end` are frames on the whole film's clock
(title included). Audio is padded or trimmed to the film length.

**Shot kinds**

| kind | what it does |
|---|---|
| `still` | cutout + Blender staging with a camera `preset` |
| `clip` | first `clip_seconds` of a video, then `after_still` (or the last frame) held to exactly `frames` |
| `rig` | a layered character rig whose mouth follows a poses track, placed on a background plate (see [rigs](#rigs)) |

**Camera presets** (`stillstage presets`): `push`, `pull`, `panL`, `panR`, `pushL`, `pushR`, `hold`.

Omit `preset` (or use JSON `null`) to choose from the prepared composition. A single compact
component near the center gets `push`; an off-center compact component pans toward the larger
open side. Multiple components, wide or possibly merged components, and unknown/all-prop
segmentation get the conservative `hold` preset. This is a bounding-box heuristic, not person
recognition; a component may contain several people. An explicit preset always takes precedence.
Existing framing constraints can widen or clamp any selected move. `hold` retains its existing
subtle drift; it is not a locked-camera command. `motion` also auto-chooses when `--preset` is omitted.
The local backend records `preset_choice` (preset, mode, reason and uncertainty) for each still
in `report.json` under `shot_risk`, and in the motion plan.

**Cutout overrides** (per still shot, under `overrides`). Automatic cutouts are a starting point. When one is wrong, say so:

| key | meaning |
|---|---|
| `exclude_boxes` | `[[x, y, w, h], ...]`: pixels here are never part of a figure and keep their original pixels in the background |
| `props` | actor indexes that stay fixed to the background (only the camera moves them) |
| `move` | actor indexes that should move even though they are wider than tall (pets, people lying down) |
| `retain_background_mask` | path to a source-sized binary grayscale image: white pixels remain original in the plate and are excluded from moving cutouts |
| `protect_foreground_mask` | same mask format: white pixels veto retained-background selections; existing `exclude_boxes` still take priority |

These optional masks are explicit image-space selections, not inferred depth or verified segmentation.
Use only grayscale black (0) and white (255), with exactly the source dimensions. Review boundaries,
including ears, tails and overlapping figures; a mistaken selection can remove foreground from motion.
Mask paths in shot lists resolve relative to the shot JSON; direct `prep.prepare` calls resolve them relative
to the source image directory. Mask content changes invalidate the prepared-layer cache. Without these
options, preparation behavior is unchanged.


Actor indexes are listed in `out/layers/<hash>/scene.json`. Run `stillstage prep image.png layers/` to inspect a
single still (it refuses a non-empty folder unless you pass `--overwrite`).

### Offline override contact sheet

```bash
stillstage overrides layers/ override-review/
```

This reads an existing `scene.json`, its declared source image and actor PNGs only; it does not run
preparation, a model or a render. The output must be a fresh directory. Open `override-review/index.html`
locally to see the source with numbered cutout estimates, actor previews, prop/force-move selectors and
estimated bounding-box exclusions. Copy the JSON into a still shot's `overrides` object. Badges start at 1;
JSON actor indexes start at 0. All assets are local copies; no server or internet connection is needed.
The source and prepared layers stay unchanged. Selections are temporary until copied. Bounding-box
exclusions can affect overlapping actors, and preparing again with exclusions can change actor indexes.
Outlines describe existing cutout estimates, not verified anatomy or segmentation ground truth.

## Lip-sync

```bash
# separate the vocals first, for example with Demucs:  demucs --two-stems=vocals song.wav
stillstage visemes separated/htdemucs/song/vocals.wav poses.json --fps 24
```

`poses.json` holds one rig pose per frame (`REST`, `MBP`, `E`, `AI`, `O`) plus blinks. Poses come from loudness
and the low-band energy share, not phoneme recognition. It is meant for rough timing in a first cut, not accurate speech. A one- or two-frame silence between voiced frames becomes `MBP`, so the lips close between syllables.

## Rigs

A rig is a JSON manifest of layered PNG parts with pivots and mouth and blink states. See
[`stillstage/rig/schema.json`](stillstage/rig/schema.json) and the procedural sample rig in `examples/` (`stillstage cut examples/rig_shots.json out-rig/`; see `examples/README-rig.md`).

## Checks

`report.json` is written for every cut:

- **clock**: encoded frames must equal the shot list's total. Joins decode every clip and pipe raw frames into
  one encoder, because the ffmpeg concat demuxer can drop or duplicate a frame at a join.
- **edges**: frames whose top or bottom strip is black, meaning the camera showed past the picture.
- **smear scan**: each still shot's source is aligned to sampled frames (ORB + partial affine), and 32-px blocks
  that lost most of their detail are flagged. Marked frames go to `out/smear/`. Run it alone with
  `stillstage smearscan shots.json out/`.

## Render farms

`--backend package.module:factory` swaps the local renderer for your own. The factory returns an object with
`render_stills(shots, out_dir, fps, res) -> list[str | None]`, one clip path per shot or `None` to fall back.

## Limits

- Idle motion only: sway, breathing, parallax and camera. Figures do not walk, gesture or act.
- Automatic cutouts merge touching figures and props. Use overrides, and let the smear scan tell you where.
- Lip-sync is loudness-based, not phonetic.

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

## Plan shots from CSV

`stillstage plan plan.csv shots.json --fps 24` creates a shot list without rendering
or downloading models. Supply an `image` column and `seconds` or `frames` (both
headers may appear, but each row must populate exactly one timing field):

```csv
image,seconds,frames,caption,preset
art/scene1.png,1.5,,"Hello, world",push
art/scene2.png,,48,The next scene,panR
```

Frames must be positive whole numbers. Decimal seconds must convert exactly to
whole frames at the positive integer fps; fractional frames are rejected rather
than rounded. Optional `caption`, `preset` and `name` columns are supported.
Blank presets use `push`; blank names become `S001`, `S002`, and so on. Names must
be unique ignoring case and contain only ASCII letters, digits, underscores or
hyphens, starting with a letter or digit. Presets must match `stillstage presets`.
UTF-8 CSVs, including BOMs, quoted commas and multiline Unicode captions work.

Images must exist and resolve relative to the CSV. The JSON stores image paths
relative to its own location. Each nonblank caption spans its shot's cumulative
frame window, with an exclusive end frame. No title, audio or timing is invented.
Existing output is refused unless `--overwrite` is supplied; validation completes
before writing or creating missing output directories. Input CSVs and images are
protected against replacement, including through hardlink aliases.

The optional **Blender integration** GitHub Actions workflow runs only via
**Actions → Optional Blender integration → Run workflow**. It uses an Ubuntu
standard runner, Python 3.12, software graphics and the official Blender 5.2.3
Linux archive, verified against a pinned SHA-256 and the official checksum
manifest. It runs only `pytest -m blender --strict-markers`; the two neutral rig
render cases need no cutout model or downloaded model weights. This Linux
configuration has not yet been exercised on a hosted runner; the local tested
platform remains macOS with Blender 5.2.3. Ordinary unit-test CI stays separate.

### Frame-exact incoming transitions

A shot may declare `"transition": "cut"` (the default),
`"transition": {"type": "dissolve", "frames": 8}`, or
`"transition": {"type": "dip-to-black", "frames": 9}`.
The transition replaces the first N frames **inside the incoming shot's budget**;
it never overlaps or shortens the timeline. The previous shot's final displayed
frame is held as the outgoing image. The incoming shot continues advancing under
the transition, reaching its original frame N-1 at the end. Dissolves include both
endpoints; dips also include a full-black frame at index `(N-1)//2`.
This is an endpoint-hold transition rather than an overlapping moving crossfade.

Dissolves require at least 2 frames; dips require at least 3. Durations must be
integers and cannot exceed the incoming shot length. The first part cannot have
an incoming transition, unless a title card precedes the first shot. Transitions
are applied before captions and final audio; those retain their original frame
windows. `assemble.join_exact(..., transitions=[...])` accepts one declaration
per input part and checks actual decoded source lengths before opening the output.
Omitting transitions preserves ordinary straight-cut assembly.

### Preserve source composition

Use `"preset": "full"` for an explicit widest, static camera and identity actor
transforms. With `"safe": true`, this is an honest original-still hold, useful
when people in the background plate are absent from segmentation metadata. It
does not create acting or recover subjects already cropped in the source. A
fixed 16:9 output may still trim the source width when aspect ratios differ.
Caption clearance reports cover detected heads, not every person in the plate.

## Licenses

stillstage is GPL-3.0-or-later (its Blender scripts use Blender's Python API, which Blender requires to be
GPL-compatible). Dependencies keep their own licenses: rembg (MIT), OpenCV (Apache-2.0), Pillow (MIT-CMU),
NumPy (BSD). The u2net weights are downloaded by rembg at runtime from its model mirror and follow
[U-2-Net's Apache-2.0 license](https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE). They are not included here.
Demucs (MIT), if you use it for vocal separation, is a separate install. The example art in `examples/art/`
is drawn by `examples/make_example_art.py` and is covered by this repository's license.

Built by Zoran Polic with Claude Code and Codex.

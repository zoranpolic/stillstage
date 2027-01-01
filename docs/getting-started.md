# Getting started

Commands below run from the repository root. [Documentation index](../README.md#documentation).

## Install

Requirements: Python 3.10+ and `ffmpeg` on your PATH. Still shots render with the built-in 2D compositor
(`--renderer fast2d`, the default). [Blender](https://www.blender.org/download/) is needed only for rig shots and
`--renderer blender`; tested with Blender 5.2.3 on macOS, other recent versions should work but are untested.

```bash
pip install "stillstage[all] @ git+https://github.com/zoranpolic/stillstage"
```

If Blender is not on your PATH, set `STILLSTAGE_BLENDER=/path/to/blender`. On macOS the app in
`/Applications` is found automatically. The u2net model is about 170 MB and downloads on first use
when not cached. The current default tries `isnet-general-use` and `u2net`, selecting the cutout
with the better confidence heuristic per still; that score is not segmentation ground truth.
Both models may need separate first-use downloads and cache storage, so allow more time and disk
space than for u2net alone. Model selection does not guarantee a successful cutout.

Run `stillstage doctor` (or `stillstage doctor --json`) to check executable paths, cutout dependencies,
registered providers and existing model weights. It never downloads weights or runs inference; a successful
check does not certify a cutout. Missing items return exit code 1 with suggested fixes.

Doctor also reports advisory font-file coverage for basic Latin, Serbian Latin letters (`ČĆĐŠŽčćđšž`)
and a Serbian Cyrillic alphabet sample on the current host. It honors `STILLSTAGE_FONT`, even when that
choice lacks a sample; a cut using `--font` may choose a different file. Unknown or missing coverage
prints a warning without changing doctor readiness or its exit code. These cmap checks do not test
shaping or rendered glyphs, and no font is downloaded or rasterized.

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

While a cut runs in a terminal, one line on stderr shows how many stills are prepared and rendered and
which stage is running; it is cleared when the cut ends. Nothing extra is printed when the output is not a
terminal. `STILLSTAGE_PROGRESS=1` forces the line on and `STILLSTAGE_PROGRESS=0` turns it off.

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

![Camera-only illustration of the three neutral example stills](tutorial-preview.gif)

Open [`examples/tutorial-shots.csv`](../examples/tutorial-shots.csv):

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
  [shot-list overrides](shot-list.md#the-shot-list). Automatic segmentation is imperfect; a technical pass is
  not a substitute for viewing the draft.


## Watch a preview

`stillstage watch shots.json` polls input content once a second and builds a 540p
preview after one second without a change. `--out previews/`, `--res 360`,
`--poll 2`, `--debounce 2` and an explicit `--backend package.module:factory`
are optional; the default backend is local. Builds run serially. Each build re-cuts in one working
directory (`work/` inside the preview output) with the changed-shots path, so after the first build only
the shots you changed are rendered again; at 540p on the local backend it uses the draft profile. The movie,
report and review images are then copied into a fresh, uniquely named revision directory (no previous
preview is overwritten). Where the filesystem supports it (APFS, btrfs, XFS) the copies are copy-on-write
clones that initially share blocks with the work file; each rebuild writes new blocks, so a long revision
history still uses disk. Elsewhere each revision is a full copy. Spec, referenced source,
mask and JSON dependency content changes trigger builds, including same-size edits.
Inputs must be outside the preview output directory. Output files are not watched.

`--storyboard` adds a model-free 540p layout/timing storyboard before each real build. Its labelled
`storyboard-*` revisions and `work-storyboard/` directory are separate from real `preview-*` revisions
and `work/`. Real builds still use the requested backend/resolution. Storyboards show order, timing and
captions, not the real motion or release quality. After a stale storyboard the real build waits for stable
inputs; an unsupported/failed storyboard is reported without suppressing an otherwise valid real build.
This option is off by default.

Missing or malformed inputs are reported and watched for recovery. A failed build
is retried only after input content changes. Press Ctrl-C to stop; no daemon is
installed. Source hashing reads input bytes each poll, so large clips can cost I/O.
Keep the input files stable during a build. Inputs are checked again after a successful
build; a changed or unreadable dependency marks that revision STALE, with another preview
after valid inputs settle. Both the spec and its dependencies must stay outside the output tree.
This creates drafts only and grants no publication or creative approval. The usual
model-download and first-render requirements still apply.

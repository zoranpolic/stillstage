# Shot list reference

Commands below run from the repository root. [Documentation index](../README.md#documentation).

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
| `rig` | a layered character rig whose mouth follows a poses track, placed on a background plate (see [rigs](rigs.md#rigs)) |

**Camera presets** (`stillstage presets`): `full`, `push`, `pull`, `panL`, `panR`, `pushL`, `pushR`, `hold`.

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

## From a folder of stills

`stillstage plan art/ shots.json --total 24` writes a shot list from every still in `art/` (PNG, JPEG or
WebP, in name order), splitting 24 seconds into exact frames. Use `--seconds 4` for a fixed length per
still, or `--music song.wav` to split the song's length evenly and move each cut to a rise in loudness within three frames (not beat or section detection). Moves are left out, so
each shot's camera move is chosen from its picture at render time; add captions or moves by editing the
JSON. In a CSV plan, an empty `preset` also means "choose from the picture".

## One step: folder (and song) to first cut

`stillstage quick art/ out/ --music song.wav` plans the folder against the song (its length, cuts nudged
to nearby loudness rises, the song as soundtrack) and cuts it: `out/shots.json`, `out/first-cut.mp4`, `out/report.json` and,
when something needs a look, `out/review-first.jpg`. Without `--music` use `--seconds` or `--total`; `--draft` makes a 540p preview. quick refuses an
existing `out/shots.json` (it may hold your edits) unless `--overwrite`, and an output folder inside the
stills folder. Edit `out/shots.json` and run `stillstage cut out/shots.json out/` to refine; unchanged
shots are reused. With music the cut length is the song's length rounded to whole frames (within half a
frame). quick exits non-zero when the clock or edge checks fail.

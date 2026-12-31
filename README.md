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

**Cutout overrides** (per still shot, under `overrides`). Automatic cutouts are a starting point. When one is wrong, say so:

| key | meaning |
|---|---|
| `exclude_boxes` | `[[x, y, w, h], ...]`: pixels here are never part of a figure and keep their original pixels in the background |
| `props` | actor indexes that stay fixed to the background (only the camera moves them) |
| `move` | actor indexes that should move even though they are wider than tall (pets, people lying down) |

Actor indexes are listed in `out/layers/<hash>/scene.json`. Run `stillstage prep image.png layers/` to inspect a
single still (it refuses a non-empty folder unless you pass `--overwrite`).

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

## Licenses

stillstage is GPL-3.0-or-later (its Blender scripts use Blender's Python API, which Blender requires to be
GPL-compatible). Dependencies keep their own licenses: rembg (MIT), OpenCV (Apache-2.0), Pillow (MIT-CMU),
NumPy (BSD). The u2net weights are downloaded by rembg at runtime from its model mirror and follow
[U-2-Net's Apache-2.0 license](https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE). They are not included here.
Demucs (MIT), if you use it for vocal separation, is a separate install. The example art in `examples/art/`
is drawn by `examples/make_example_art.py` and is covered by this repository's license.

Built by Zoran Polic with Claude Code and Codex.

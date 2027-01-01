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
camera work, not character animation. These numbers describe one observed setup, not a timing
guarantee or a measured comparison of manual labor.

## Start here

See [installation and the included example](docs/getting-started.md#install), or follow the
[CSV-to-cut walkthrough](docs/getting-started.md#five-minute-walkthrough-csv-to-first-cut).
The walkthrough's five-minute estimate covers setup after dependencies are installed, not rendering.

## Documentation

- [Getting started and troubleshooting](docs/getting-started.md)
- [Shot lists, camera presets and cutout overrides](docs/shot-list.md)
- [CSV planning, transitions and preserving source composition](docs/planning.md)
- [Rigs and rough lip-sync](docs/rigs.md)
- [Checks, caption placement and visual safety](docs/checks-and-safety.md)
- [Custom render backends](docs/rendering.md)

## Limits

- Automatic still motion is limited to sway, breathing, parallax and camera; figures do not walk or act.
  Explicit [rig gesture tracks](docs/rig-gestures.md) provide limited 2D layer controls, including
  nods, tilts and arm waves, rather than automatic character performance.
- Automatic cutouts merge touching figures and props. Use overrides, and let the smear scan tell you where.
- Lip-sync is loudness-based, not phonetic.

## Licenses

stillstage is GPL-3.0-or-later (its Blender scripts use Blender's Python API, which Blender requires to be
GPL-compatible). Dependencies keep their own licenses: rembg (MIT), OpenCV (Apache-2.0), Pillow (MIT-CMU),
NumPy (BSD). The cutout weights are downloaded by rembg at runtime from its model mirror and are not included here: u2net follows
[U-2-Net's Apache-2.0 license](https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE), and isnet-general-use follows
[DIS's Apache-2.0 license](https://github.com/xuebinqin/DIS/blob/main/LICENSE.md).
Demucs (MIT), if you use it for vocal separation, is a separate install. The example art in `examples/art/`
is drawn by `examples/make_example_art.py` and is covered by this repository's license.

Built by Zoran Polic with Claude Code and Codex.

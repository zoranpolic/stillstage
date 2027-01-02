# stillstage

Turn a folder of still pictures (and a song) into a moving first cut, with one command.

![Example first cut made from three drawn stills](docs/preview.gif)

stillstage is for storytellers who already have pictures (illustrations, comic panels, storyboards, generated art)
and want to see the film *move* before spending days or credits on full animation.

```bash
stillstage quick art/ out/ --music song.wav            # plan + cut: out/first-cut.mp4
stillstage quick art/ out/ --music song.wav --draft    # 540p preview, faster
stillstage quick art/ out/ --music song.wav --storyboard   # order/timing check in seconds, no models
```

The song sets the length, cuts move to a nearby rise in loudness, each shot's camera move is chosen from its picture, and
`out/review-first.jpg` shows the frames worth checking. Edit `out/shots.json` (captions, moves, timing) and
run `stillstage cut out/shots.json out/ --changed` to refine; only the shots you changed are rendered again. Under the hood it:

1. **cuts out the figures** in each still and fills the background behind them (rembg + OpenCV);
2. **stages each still** with a fast 2D compositor (or Blender, optionally): figures sway and breathe, nearer figures get depth parallax, and the camera
   pushes, pulls or pans. Framing rules keep the camera inside the picture and lift it to keep the tops of detected figures in frame (as far as the cutout found them);
3. **plays video clips** for an exact number of frames, optionally ending on a held still;
4. **lip-syncs character rigs to a vocal track** (mouth poses and blinks from a separated vocal stem);
5. **adds a title card and captions** and joins everything **frame-exact**, so captions never drift;
6. **checks its own output**: frame count, black edges, a *show-through* check before rendering that
   keeps filled background from showing through or beside moving figures, and a *smear scan* that flags
   shots where the cutout left a blurred hole; risky shots fall back to the untouched still.

It was built to speed up an animated music-video workflow. On one 8-core laptop (Apple M1 Pro) a
6-minute-15-second, 81-shot first cut at 1080p took 7 minutes 8 seconds, and a 540p draft 2 minutes
36 seconds (each measured once, with other work on the machine), against days by hand. The three
included example stills with a 24-second song take about 7 seconds as a draft and 10 seconds at full
quality on a 10-core Apple M1 Max. Editing is faster than cutting: with `--changed`, only the shots you
changed are rendered again, so on the same M1 Max a one-shot draft edit of the 81-shot film re-cut in
about 17 seconds and a caption-only edit in about 44 seconds at 1080p (`stillstage watch` re-cuts this
way on every save).
It is a first-cut tool: the motion is gentle idle acting and
camera work, not character animation. These numbers describe one observed setup, not a timing
guarantee or a measured comparison of manual labor.

## Start here

See [installation and the included example](docs/getting-started.md#install), or follow the
[CSV-to-cut walkthrough](docs/getting-started.md#five-minute-walkthrough-csv-to-first-cut).
The walkthrough's five-minute estimate covers setup after dependencies are installed, not rendering.

## Documentation

- [Getting started and troubleshooting](docs/getting-started.md)
- [Working fast: storyboards, drafts, watch and changed-shot re-cuts](docs/fast-edits.md)
- [Shot lists, camera presets and cutout overrides](docs/shot-list.md)
- [CSV planning, transitions and preserving source composition](docs/planning.md)
- [Rigs and rough lip-sync](docs/rigs.md)
- [Caption fonts and the font coverage report](docs/font-coverage-report.md)
- [Checks, caption placement and visual safety](docs/checks-and-safety.md)
- [Protecting marked hands and props from captions](docs/caption-protection.md), with the [caption-zones helper](docs/caption-zones.md)
- [Protecting marked structure from filled-in background](docs/reveal-policy.md), with the [reveal-map helper](docs/reveal-map.md)
- [Checking talking-shot timing against the vocal](docs/talking-sync.md)
- [Report provenance](docs/report-provenance.md)
- [Drafts](docs/draft.md) and [talking shots in a cut](docs/talking-cut.md)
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

See [incremental recuts](docs/rendering.md#incremental-recuts) for `--changed` clip reuse.

### Reusing model mattes

`stillstage quick art/ out/ --draft` writes the draft to `out/draft/`; running the same command again
without `--draft` cuts the normal film into `out/` from the same plan (including any edits you made to
`out/shots.json`) and reuses the draft's mattes from `out/matting/`.

Local cuts keep exact model alpha arrays in `matting/` inside the output directory, shared between draft
and normal preparation. Set `STILLSTAGE_ALPHA_CACHE_DIR` to use a different writable cache directory.
Direct Python callers can opt in by passing `alpha_cache_dir` to `prepare`. Fill, actor layers and
framing are recomputed for the requested settings, so draft plate fills never replace normal fills.

Entries bind source bytes, decoded RGB, local model bytes and provider identity, matting-library versions,
and inference-affecting or unknown overrides. Current scene-only overrides (props, movement, actor/framing
exclusions and retained/protected masks) run downstream and do not invalidate raw mattes. Sessions without
a verifiable local model bypass the
cache. Entry hashes, dimensions and dtype are checked on reads; corrupt entries are retained under a
`.corrupt-` name and recomputed. Writers lock each key and publish atomically. No model is downloaded
while identifying a cache entry. This cache does not certify a matte or a finished cut visually.

The raw-matte namespace also binds the loaded inference adapter code and Python version. Adapter or
namespace changes require a fresh model result; existing entries are retained rather than migrated or
deleted. Install paths and line-number changes do not invalidate mattes. Fill and framing code outside
the adapter remain downstream, so their changes can reuse the same model results. Fingerprints use
canonical typed code values rather than interpreter object-reference bookkeeping. Older fingerprint
formats remain separate retained namespaces; no old entry is promoted into the current format.

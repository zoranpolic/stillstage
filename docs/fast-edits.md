# Working fast: storyboards, drafts, watch and changed-shot re-cuts

A first cut is rarely the last one. This page is the quickest route from stills to a film you are happy
with, and what each step costs. Times below were measured on one 10-core Apple M1 Max with an 81-shot,
6-minute test film (68 stills, 13 clips, 68 captions); they are observations, not guarantees.

## 0. Check order and timing with a storyboard (optional)

```
stillstage quick art/ out/ --music song.wav --storyboard
```

A storyboard runs no cutout model at all. Each still is shown whole, centred over a blurred copy of
itself, held for exactly its shot's frames, with captions in a band below the picture. It answers "are the
shots in the right order, for the right length, with the right words?" in seconds: the test film's
storyboard took about 13 s from nothing. It does not animate the actors in stills (imported footage plays as
normal), says nothing about final framing, and is never release-quality. It goes to `out/storyboard/`, so a later draft or full cut of the same folder
still starts from the same plan. Talking shots appear as static images of their still, with no mouth
motion; their pose track must still validate. Supported flat RGBA rig shots appear as a static REST composite, with no mouth, blink, idle,
gesture or camera performance. Their complete rig/track/placement still validates before output.
The first subset supports contained plates only; unsupported REST features, ear-weighted meshes,
ambiguous depth/visibility or clipped sprite rectangles are refused. A rig may declare
`"storyboard_preview": {"src": "approved-scene.png", "sha256": "<64 lowercase hex characters>"}`
as a hash-bound explicit scene fallback for an unsupported subset case.
When a rig is previewed, its inputs and the other declared shot inputs must remain outside the output
tree (including resolved aliases); rig names must be single filename components. It cannot bypass invalid
rig/track/assets and is never silently replaced by the plate alone. `report.json` lists the static
route, captured preview hash and ignored animation; this is layout review, not Blender parity.

`--camera-hints` (with `--storyboard`, on `cut`, `quick` and `watch`) adds a label above each still:
"Requested camera: push — framing not evaluated" for a shot with a preset, "Auto camera: pending actor
preparation" without one, and "Talking shot: mouth not animated here" for talking shots. The label sits in
its own band and the picture is contained below it, so it never covers the image. It states what was asked
for, not what the real cut will frame: a storyboard has no actor outlines, so it cannot know. The band grows, or the text shrinks (staying readable), to hold
a tall or wide font; a label that still cannot fit is refused before anything is written. Labels are
checked by the font coverage report and are not subtitles. Without the option, storyboards are unchanged.

## 1. Start with a draft

```
stillstage quick art/ out/ --music song.wav --draft
```

A draft is 540p with a lighter background fill, bilinear instead of bicubic still-image warps
(about 11% lower summed per-shot render time on the test film; no difference was visible in the 540p
frames compared, though that is a sample, not a guarantee) and ultrafast x264 at CRF 20. The test film drafted in about
107 s from nothing. Most of that is the one-time cutout of each still, which is cached: later cuts of the
same stills skip it.

For a chosen title/caption font, use `stillstage quick pictures/ out/ --storyboard --font /path/to/font.ttf`
(or `--draft`). Quick records the expanded absolute font path and forwards that same value to the cut.
Omitting `--font` keeps existing defaults. Adding, removing or changing this option after a quick preview
requires `--overwrite`, which plans again. To change only the font while preserving an edited plan, use
`stillstage cut out/shots.json out/refined --font /path/to/font.ttf --changed` instead. Replacing font bytes
at the same path does not change the CLI option; a follow-on cut reads them afresh. No new font selection
or fallback policy is introduced.

## 2. Edit with watch running

```
stillstage watch out/shots.json
```

Edit `out/shots.json` (captions, camera moves, timing) and save. Each save builds a new preview in its
own folder, re-rendering only the shots you changed. On the test film, a save after a one-shot edit took
about 17 s. Earlier previews are never overwritten.

For a model-free layout check before each real preview, opt in with
`stillstage watch out/shots.json --storyboard`. Each stable edit first publishes a labelled
`storyboard-*` revision, then the usual `preview-*` draft or normal cut. The storyboard uses its own
`work-storyboard/` folder at 540p; it does not replace the real preview or share its work cache.
If inputs change during the storyboard, the real build waits for the next stable input. A failed or
unsupported storyboard is reported and the real build may still proceed when inputs are unchanged.

To select a font explicitly for both previews, use
`stillstage watch out/shots.json --storyboard --font /path/to/verified-font.ttf`.
The font must be readable, valid and outside the preview output folder. Its path and full contents
are watched: changing it triggers a new revision, including a same-size edit. A font changed during
a build makes that result stale. An invalid or missing explicit font is rejected before watch starts.
If the font becomes invalid or missing while watch is running, watch waits for valid input and resumes
when it is restored, instead of silently switching to a fallback font. Omitting `--font` preserves the existing default selection.
Without a chosen font (`--font` or `STILLSTAGE_FONT`), each caption and title line uses the first
common system font that has all of its letters, when one is installed; otherwise the first available
font (or Pillow's built-in font) is used and some letters may be missing. On macOS, Arial Rounded Bold
has no Cyrillic and no č, ć, đ or ž, so Serbian text falls back to Arial Bold, while text Arial Rounded
Bold already covered keeps it. Each cut's `report.json` has an advisory `font_coverage` section that
checks the selected font files against the displayed text and warns when a chosen font lacks letters
(see [font coverage report](font-coverage-report.md)); it is a cmap check, not a trace of the glyphs
drawn. This does not change the system font or promise coverage of every script. Environment/system default
font files remain outside this explicit-font dependency tracking.

Without watch, the same thing by hand:

```
stillstage cut out/shots.json out/draft --draft --changed
```

## 3. Cut full quality when the edit is settled

```
stillstage cut out/shots.json out/ --changed
```

The first full-quality cut fills, at full size, the backgrounds that need a painted plate (shots that are
all forced to the safe camera-only mode keep the original still). That fill is the largest single
cost; the whole first full-quality cut of the test film took about 190 s once its cutouts were cached
(256 s from nothing). The fills and the pre-render show-through checks are kept beside the cutout cache
(in its `fill/` and `gate/` folders) and keyed by content, so a full-quality cut of the same stills into
a new folder reuses them: about 140 s for the test film, with byte-identical output. After that,
`--changed` re-cuts reuse every shot you did not touch: a caption-only edit took about 44 s at 1080p.

## What a re-cut still does every time

Reuse never skips the film-level checks: the frame-count check, the black-edge check and the caption
sheet run on every cut. Joining the shots into one movie (about 33 s at 1080p for the test film) is a
single full encode each time; it is what keeps captions and timing frame-exact.

In the draft edit loop this join is most of the wait. Changing one shot's camera move and re-cutting the
81-shot test film with `--changed` took about 12 s: about 7.5 s joining (about 4.3 s of it the encode
itself and about 1.4 s the 68 captions), about 2.4 s for the shots and about 1.7 s for the final checks.

Reused results are keyed by their inputs and by the code and libraries that made them, so a relevant
change (for example upgrading stillstage or its imaging libraries) makes the next re-cut rebuild the
affected results once. Cutout mattes are kept across unrelated changes. On the test film, the first
caption edit after a code change took about 79 s instead of 44 s.

## Long drafts on a Mac

For drafts of roughly 50 or more stills, `STILLSTAGE_DRAFT_ACCEL=coreml` can shorten the cutout stage;
see [Drafts](draft.md#faster-cutouts-on-a-mac-optional) for the trade-offs.

## See also

- [Drafts](draft.md): what the draft profile changes.
- [Incremental recuts](rendering.md#incremental-recuts): how `--changed` decides what to reuse.
- [Watch a preview](getting-started.md#watch-a-preview): watch options.

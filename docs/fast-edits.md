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
still starts from the same plan. Rig and talking shots are not supported in a storyboard and are refused
before anything is written.

## 1. Start with a draft

```
stillstage quick art/ out/ --music song.wav --draft
```

A draft is 540p with a lighter background fill and ultrafast x264 at CRF 20. The test film drafted in about
107 s from nothing. Most of that is the one-time cutout of each still, which is cached: later cuts of the
same stills skip it.

## 2. Edit with watch running

```
stillstage watch out/shots.json
```

Edit `out/shots.json` (captions, camera moves, timing) and save. Each save builds a new preview in its
own folder, re-rendering only the shots you changed. On the test film, a save after a one-shot edit took
about 17 s. Earlier previews are never overwritten.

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
(256 s from nothing). After that,
`--changed` re-cuts reuse every shot you did not touch: a caption-only edit took about 44 s at 1080p.

## What a re-cut still does every time

Reuse never skips the film-level checks: the frame-count check, the black-edge check and the caption
sheet run on every cut. Joining the shots into one movie (about 33 s at 1080p for the test film) is a
single full encode each time; it is what keeps captions and timing frame-exact.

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

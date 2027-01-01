# Rigs and rough lip-sync

Commands below run from the repository root. [Documentation index](../README.md#documentation).

## Lip-sync

```bash
# separate the vocals first, for example with Demucs:  demucs --two-stems=vocals song.wav
stillstage visemes separated/htdemucs/song/vocals.wav poses.json --fps 24
```

`poses.json` holds one rig pose per frame (`REST`, `MBP`, `E`, `AI`, `O`) plus blinks. Poses come from loudness
and the low-band energy share, not phoneme recognition. It is meant for rough timing in a first cut, not accurate speech. A one- or two-frame silence between voiced frames becomes `MBP`, so the lips close between syllables.

## Rigs

A rig is a JSON manifest of layered PNG parts with pivots and mouth and blink states. See
[`stillstage/rig/schema.json`](../stillstage/rig/schema.json) and the procedural sample rig in `examples/` (`stillstage cut examples/rig_shots.json out-rig/`; see `examples/README-rig.md`).


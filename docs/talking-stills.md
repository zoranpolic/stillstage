# Procedural talking stills (experimental)

`stillstage talking still.png poses.json frames --mouth-box 100 180 80 40`

The box is `[x, y, width, height]` in the original still's pixels, with a
half-open right/bottom edge. Use a tight mouth/lower-jaw rectangle with at least
8 pixels in each dimension. The existing `visemes` command produces the track:
`{"fps":24,"poses":["REST","E","AI","O","MBP"]}`. Frame count equals the
pose count; no hold, resampling, audio edit or inferred timing is introduced.
`--strength` is limited to 0..1. Output is a new directory of numbered lossless
RGBA PNG frames; existing output directories are refused.

`--estimate-mouth` is an optional alternative to the explicit rectangle. It
uses the installed OpenCV frontal-face cascade and requires exactly one face.
Its lower-face rectangle is only a heuristic, not a detected mouth landmark.
Inspect the returned rectangle before using it. Cartoon, profile, occluded and
multi-person stills should use an explicit box. No models are downloaded.

This is a small smooth inverse jaw/mouth warp using only existing pixels. It
cannot create a believable open interior from a closed mouth, reveal teeth,
rotate a head, or establish correct phonemes. The source mouth must be suitable
for small deformations. Blink flags are intentionally ignored. Every frame is
warped from the original source rather than from a previous frame, preventing
drift. Outside the rectangle and on its boundary, decoded RGBA pixels are exact
in the PNG output. Subsequent lossy encoding and camera movement do not preserve
that guarantee. Lip motion, likeness, anatomy and creative review remain open.
Use `kind: "talking"` in `cut` shot lists with explicit `src`, `poses`,
`mouth_box`, and `frames` fields. Relative source/pose paths resolve beside the
shot list. The pose count and fps must match the shot exactly; mismatches are
rejected rather than trimmed or held. `strength` is optional. MP4 output fits the
whole still into the standard canvas with letterboxing, without camera motion.
Existing MP4 paths are refused. Lossy MP4 encoding cannot preserve pixel identity.

To check a talking shot, inspect REST, E, AI, O and MBP samples against the still, then watch the motion.
Keep lossless PNGs if you need region-preservation checks.

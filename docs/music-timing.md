# Optional onset-aligned CSV plans

`stillstage plan input.csv shots.json --fps 24 --music supplied.wav --snap-frames 3`

Provide your existing audio as uncompressed integer PCM WAV: 8-bit unsigned or
16/24/32-bit signed little endian, mono or stereo. Compressed WAV and IEEE float
WAV are rejected. The file must cover the whole plan and at least two video
frames. No audio is copied into the plan, edited, generated, downloaded or
re-encoded. The output cannot replace the supplied WAV, including via hardlinks.

This conservative detector measures RMS energy in exact video-frame bins and
finds positive energy rises. It uses channel energy so opposite stereo phases
do not cancel. Frame zero is excluded. Rises below 25% of the strongest rise
(or three times the median rise, or an absolute numerical floor) are ignored.
Adjacent candidate bins become one onset: strongest rise wins, then earliest.
These are onset suggestions, not estimated beats, tempo or phoneme timings;
soft attacks and low-level events may be missed. Silence and constant signals
produce no suggestions. Only complete audio frame bins participate.

Interior cut boundaries may move at most `--snap-frames` (default 3). The nearest
feasible onset wins, with earlier onsets winning equal-distance ties. Boundaries
are processed left to right, requiring at least one frame after the previous
chosen boundary and before the next original boundary. Infeasible candidates
are skipped; when none remain, the original boundary stays. This deliberately
conservative collision policy does not promise a globally optimal alignment.
The total frame count, shot count/order and first/last endpoints are fixed.
CSV captions remain attached to their shots and their windows are rebased.

The JSON and CLI report `music_timing.onset_frames` and `boundary_shifts`,
including zero shifts. No audio source path is persisted. Omitting `--music`
keeps the original plan output unchanged. `--snap-frames` alone is rejected.
Review the suggestions against the supplied audio before rendering.

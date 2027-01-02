# Advisory talking activity diagnostic

`stillstage talking-sync CUTDIR --spec PATH --vocals PATH` prints finite JSON to stdout and one advisory summary to stderr. Existing inputs are read, no files written. The optional lipsync extra supplies SoundFile. No model, separation, ASR, generation or rendering.

Original spec bytes must match report provenance. Full track bytes must match recorded SHA. Report requires completed normal/draft mode and consistent exact clock. Limited cuts select a shot prefix, not partial windows. Title and film starts are included. Conflicts, stale tracks or unavailable windows refuse.

Vocal sample zero is explicitly assumed film zero including title. Current SHA is observed; historical reports do not authenticate these vocals, their trim or rendered soundtrack relationship. poses_start shifts track windows, never audio. No padding or resampling.

Per-shot RMS uses global rational sample boundaries. Separate windows compare binary activity: REST/MBP closed, E/AI/O open. Activity proxy only, not physical aperture, phonemes, rendered-mouth evidence or release approval. Silent/constant/short/ambiguous inputs remain unknown. Picture scoring unavailable.

Mono/stereo WAV limits:128MiB encoded,32million values, conservative256MiB decoded-working estimate. Long inputs may refuse before allocation; not measuredRSS. Stereo averaging can cancel anti-phase channels. No production-length admission or listening claim.

Do not redirect stdout into inputs: shell truncation precedes invocation. No protected file-output option. Freshness checks prove current consistency, not signed history or atomic transactions.

## Uncertainty guards

A non-dead window with a positive-opening fraction strictly below .1 or above .9 reports `unknown` with `low_opening_variance`. A best peak within one frame of the requested or effective support-limited lag boundary also stays unknown. Measurable lag/correlation are retained for inspection; uncertainty is neither an alignment certificate nor a confirmed timing defect.

A completely closed mouth during varying active audio retains the separate `dead_mouth` failure. Silent, constant or short signals retain their existing unknown outcomes. The default remains binary-v1 activity; no new graded weights or physical-aperture claim is introduced.


## Confidence and warnings

A measurable correlation below 0.5 reports `unknown` with `weak_correlation`,
while retaining the observed lag and correlation. A loud-open ratio below 0.6
adds `low_loud_open_ratio` to `warnings`; a warning alone neither fails the
check nor makes it unknown. Apart from the separate `dead_mouth` case, `fail`
requires correlation at least 0.5 and an absolute lag greater than one frame,
after the variance, ambiguity and near-edge uncertainty guards. Exactly 0.5
correlation and exactly one-frame lag are within the provisional pass threshold;
exactly 0.6 ratio does not warn. These remain activity heuristics, not evidence
of phoneme accuracy, actual rendered mouth movement or release approval.
Binary-v1 remains the default; graded activity is deferred.

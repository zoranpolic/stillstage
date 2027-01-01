# Font coverage diagnostics

Each cut's local `report.json` has an advisory `font_coverage` field. It checks the chosen font's supported
cmap mappings for displayed title lines and visible caption cues. An explicit font or `STILLSTAGE_FONT`
is still used as chosen: a missing code point produces a warning, not substitution or refusal. If the
normal system-font fallback is selected without coverage, the report notes `fallback_without_coverage`.
Unknown or unreadable mappings are reported as `unknown`; they do not fail an otherwise finished cut.

The statuses are `warning`, `no_missing_detected`, `unknown` and `not_applicable`. None certifies shaping,
combining sequences, glyph appearance or release quality. The cmap reader's supported formats and
limitations apply. Font selection and rendered text remain unchanged.

`fonts` identifies checked font bytes by SHA-256 and selection source (`explicit`, `environment`, `system`
or `builtin`), with checked `units`. The top-level `units` records each title line/caption index, font hash, status and
missing code points independently. Warnings list only actually affected units and Unicode code points
such as `U+0402`; they contain no raw font paths or caption/title text. Indices are zero-based: caption
`index` refers to the original spec, `visible_index` to the filtered visible cues, and title `index` to the
original line. Whitespace-only text and a zero-frame title do not need coverage checks.

Selection/font-byte snapshots are taken before caption measurement/title drawing and checked after
encoding and QA. A change or diagnostic failure yields `unknown`, never coverage success. Diagnostic
work is included in cut `total_s` and separately recorded as `stage_timings.font_coverage_s`. Existing
clock, edge and caption checks still run; `--changed` does not bypass this report. Watch revision reports
retain the same field. These are local technical diagnostics, not public-caption or metadata changes.

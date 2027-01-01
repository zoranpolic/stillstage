# Reserved caption gutter

Opt in with top-level `"caption_layout": "gutter"` in the shot list. Default
`overlay` behavior and its encoder arguments remain unchanged. Other values
are rejected before rendering.

The finished 16:9 picture is uniformly scaled to the largest even 16:9 rectangle
above every visible cue's bottom caption panel, then padded with the title-paper
color. The entire input picture is retained; no cropping, nonuniform stretch,
model inference or actor-pixel changes are introduced. Existing renderer framing
is retained, so this cannot restore parts already absent from that picture.

The tallest cue sets one constant reserved band for the whole cut, including
uncaptioned frames. Shared drawing geometry determines panel and glyph bounds.
Padding offsets are explicitly even, matching yuv420p chroma alignment and the
reported transform. Picture height must remain at least half the output height;
split longer cues rather than shrinking the picture below that limit.
Type smaller than resolution/30 is rejected instead of silently shrinking an
extremely long cue. Cue frame windows, film frame count and audio plumbing do not
change. `report.caption_layout` records half-open picture/band rectangles, scale,
gap and each cue's actual Pillow glyph bounds. Gutter mode intentionally ignores
per-cue top/bottom overrides and always uses bottom panels. No-cue cuts retain
the full picture and report a null band.

## Per-cue gutter

In the default overlay layout, set `"gutter": true` on one caption to use the gutter only for the shots that
caption spans (whole shots, so the picture never resizes mid-shot); every other shot keeps the full-size
picture. Use it where the review sheet or a viewing shows a caption covering hands or action. It is a
reviewer's choice: stillstage does not detect hands, and covering legs or props is common and harmless.

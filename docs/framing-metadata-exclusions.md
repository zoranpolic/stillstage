# Optional framing-only exclusions

`overrides.framing_exclude_boxes` is an optional list of source-pixel rectangles
`[x, y, width, height]`. Coordinates must be integers, origins nonnegative,
dimensions positive, and every rectangle wholly inside the source image.
An absent or empty list preserves default behavior.

These regions remove pixels only from static `framing_extra` detection. They
do not alter segmentation, actor RGBA, inpainting, plate pixels or risk scores.
Existing segmentation `exclude_boxes` retain their separate pixel behavior.
Excluding framing metadata can permit a camera crop; use reviewed source bounds
and verify the resulting framing. No real figure is automatically identified.

This is an optional software candidate, not an adopted film override. No source
art, film specification or existing matte is changed by introducing the API.

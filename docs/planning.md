# CSV planning and timeline options

Commands below run from the repository root. [Documentation index](../README.md#documentation).

## Plan shots from CSV

`stillstage plan plan.csv shots.json --fps 24` creates a shot list without rendering
or downloading models. Supply an `image` column and `seconds` or `frames` (both
headers may appear, but each row must populate exactly one timing field):

```csv
image,seconds,frames,caption,preset
art/scene1.png,1.5,,"Hello, world",push
art/scene2.png,,48,The next scene,panR
```

Frames must be positive whole numbers. Decimal seconds must convert exactly to
whole frames at the positive integer fps; fractional frames are rejected rather
than rounded. Optional `caption`, `preset` and `name` columns are supported.
Blank presets use `push`; blank names become `S001`, `S002`, and so on. Names must
be unique ignoring case and contain only ASCII letters, digits, underscores or
hyphens, starting with a letter or digit. Presets must match `stillstage presets`.
UTF-8 CSVs, including BOMs, quoted commas and multiline Unicode captions work.

Images must exist and resolve relative to the CSV. The JSON stores image paths
relative to its own location. Each nonblank caption spans its shot's cumulative
frame window, with an exclusive end frame. No title, audio or timing is invented.
Existing output is refused unless `--overwrite` is supplied; validation completes
before writing or creating missing output directories. Input CSVs and images are
protected against replacement, including through hardlink aliases.

The optional **Blender integration** GitHub Actions workflow runs only via
**Actions → Optional Blender integration → Run workflow**. It uses an Ubuntu
standard runner, Python 3.12, software graphics and the official Blender 5.2.3
Linux archive, verified against a pinned SHA-256 and the official checksum
manifest. It runs only `pytest -m blender --strict-markers`; the two neutral rig
render cases need no cutout model or downloaded model weights. This Linux
configuration has not yet been exercised on a hosted runner; the local tested
platform remains macOS with Blender 5.2.3. Ordinary unit-test CI stays separate.

### Frame-exact incoming transitions

A shot may declare `"transition": "cut"` (the default),
`"transition": {"type": "dissolve", "frames": 8}`, or
`"transition": {"type": "dip-to-black", "frames": 9}`.
The transition replaces the first N frames **inside the incoming shot's budget**;
it never overlaps or shortens the timeline. The previous shot's final displayed
frame is held as the outgoing image. The incoming shot continues advancing under
the transition, reaching its original frame N-1 at the end. Dissolves include both
endpoints; dips also include a full-black frame at index `(N-1)//2`.
This is an endpoint-hold transition rather than an overlapping moving crossfade.

Dissolves require at least 2 frames; dips require at least 3. Durations must be
integers and cannot exceed the incoming shot length. The first part cannot have
an incoming transition, unless a title card precedes the first shot. Transitions
are applied before captions and final audio; those retain their original frame
windows. `assemble.join_exact(..., transitions=[...])` accepts one declaration
per input part and checks actual decoded source lengths before opening the output.
Omitting transitions preserves ordinary straight-cut assembly.

### Preserve source composition

Use `"preset": "full"` for an explicit widest, static camera and identity actor
transforms. With `"safe": true`, this is an honest original-still hold, useful
when people in the background plate are absent from segmentation metadata. It
does not create acting or recover subjects already cropped in the source. A
fixed 16:9 output may still trim the source width when aspect ratios differ.
Caption clearance reports cover detected heads, not every person in the plate.


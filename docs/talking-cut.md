# Procedural talking shots in a cut

The existing public `cut` path accepts `kind: talking`. Supply a source image,
an explicit `mouth_box: [x, y, width, height]`, and a `poses` JSON path. Source
and pose paths resolve relative to the shot-list file. The track contains `fps`
and a `poses` list using REST, MBP, E, AI or O. Track fps must match the cut, and
pose count must equal the shot's frame budget. `visemes.poses_from_states` can
produce a compatible track from previously prepared states.

### One track for a whole song

A talking shot can take its part of a longer track instead of needing a track of exactly its own length:

- `"poses_align": "film"` uses the shot's position in the finished film: the title's frames plus every
  earlier shot's frames. Frame 0 of the track is frame 0 of the film, which is where the cut starts the
  supplied audio, so one track made from the song (`stillstage visemes vocals.wav song-poses.json`)
  serves every singing shot and stays in step when earlier shots get longer or shorter. Transitions
  blend over a shot's own first frames and do not move these positions.
- `"poses_start": N` takes frames N to N + frames from the track, for a track that does not start with
  the film.

Use one or the other, not both. Neither present keeps the rule above: the track's pose count must equal
the shot's frames. The track's fps must equal the shot list's, and the track must cover the whole window;
it is never resampled or padded with rest poses. A song stem trimmed so that it does not start where the
film's audio starts needs `poses_start`, because the cut has no audio-offset field to infer it from.
`report.json` lists each talking shot's track, the SHA-256 of the bytes that were checked (a normal cut stops if
the file changes before the shot renders), the alignment and the window used. Storyboards
check the same window, then show the still without mouth motion.

### Drawn mouths for cartoon stills (opt-in)

The default warp only moves the pixels already in the mouth box, which barely shows on a closed cartoon
mouth. `"mouth_mode": "drawn"` instead draws simple mouth shapes from the same pose track. Unlike the warp,
it paints new illustrated pixels, so it needs prepared, hash-bound inputs, all checked before anything is
written:

- `clean_patch`: an RGBA PNG exactly the size of `mouth_box`, relative to the shot list like `src`. Its
  RGB is the face with the mouth painted out; its alpha is the mask, the only pixels this mode may change.
  The mask must be binary (alpha 0 or 255): a soft edge would blend the old mouth back in.
- `clean_patch_sha256`: that file's SHA-256, so the patch cannot change after it was checked.
- `source_sha256`: the SHA-256 of the still the patch was made for, so an approved patch cannot be reused
  on a changed image of the same size. The source is hashed and decoded from one read, and those pixels
  are the ones rendered.
- `mouth_smile` (optional, 0 to 1, default 0): curves the shapes into an upturned smile, for a
  character whose own closed mouth smiles. At 0 the shapes are straight, as before.
- `mouth_colors` (optional): `{"line": [r, g, b], "inside": [r, g, b]}`.

`strength` belongs to the warp and is refused here; likewise the drawn-only settings (`clean_patch`,
`clean_patch_sha256`, `mouth_colors`, `mouth_smile`) are refused on a warp shot rather than ignored. REST and MBP show the artwork's own closed mouth
exactly. E, AI and O replace the masked pixels with the clean patch and draw one shape (a wide slit, an
open oval, a small round) centred in the box and clipped to the mask. Pixels outside the mask are
unchanged. Leave out of the mask any feature that should stay still between poses, such as a chin line below the
mouth, so only the mouth changes. Whether the old mouth disappears depends on the patch: whoever makes it must check that the
whole original mouth lies under its opaque part, which the tool cannot verify. The shapes are not fitted
to the face and have no teeth or tongue. Nothing turns this mode on automatically. It is illustrated
animation driven by a supplied track, not recovered facial motion or checked lip-sync: phonemes and
likeness are not verified, so look at the result before using it in anything shared. `watch` follows the
patch like any other input.

Talking clips use the ordinary exact-frame join, caption layout/rendering and
final clock/dark-edge checks. They bypass still-image segmentation and require
no cutout-model session. Their output is a bounded procedural mouth warp, not
phoneme recognition or a reconstructed speaking face. A passing clock or caption
diagnostic does not establish believable speech, anatomy or performance.

The integration test runs two talking shots and one caption through the real `cut` path on a small
procedural test image. It checks plumbing and frame counts, not how convincing the speech looks.

### Make a clean patch from a manual mask

`stillstage mouth-patch face.png --box 120,180,48,32 --mask mouth-mask.png --out clean-mouth.png`

This model-free helper replaces the manually masked pixels with the median RGB of
opaque pixels in a three-pixel square ring around the mask. It is a flat-color
repair aid, not recovered skin texture or automatic mouth detection. Inspect the
patch on the source face before using it: cover the whole old mouth, and avoid
including facial hair or unrelated features in the sampling ring. One flat color
only suits a small mask: over a mask big enough to hold an open mouth it shows as
a visible block wherever the skin is shaded.

`--fill strokes` is for that case. Inside the mask it repaints only the old
mouth's lines: pixels darker than the masked skin's median luminance by 30, grown
by two pixels, are inpainted (OpenCV TELEA) from nearby skin, while every other
masked pixel keeps its source color and shading. Dark areas outside the mask, such
as a moustache or hair, are replaced with skin color before inpainting so they
cannot bleed in. Leave out of the mask any line that should stay, such as a chin
line below the mouth. If no dark stroke is found it refuses rather than guess. It also refuses a source that is not fully opaque
within 12 pixels of the box, since hidden color under transparent pixels would steer
the repair. The dark-line rule is a heuristic, not mouth detection: a beard or
shadow inside an overbroad mask would be repainted too, so keep the mask to the
mouth and inspect the result.

The mask must have the box's exact size and be strictly binary. For 1/L/RGB
images, white means replace and black means preserve. For RGBA masks, **alpha**
255 means replace and alpha 0 means preserve; RGB is ignored. A fully opaque
RGBA black-and-white image therefore selects the whole box and is refused.
Soft, empty, or all-four-edge-touching masks are refused, as are out-of-image
boxes, nonopaque pixels being replaced, or fewer than four opaque ring samples.

The PNG contains copied source RGB outside the mask, median fill inside it, and
exactly the binary mask as alpha. The command prints the source, mask and patch
SHA-256 values and `shot_fields` to merge into an existing drawn-mouth shot;
keep its existing name, duration and pose track. Verification remains manual.
The destination must be new and its parent must exist. Without `--out`, the
helper uses `<source-stem>-mouth-patch.png` beside the source. It never overwrites
an existing destination, source or mask.

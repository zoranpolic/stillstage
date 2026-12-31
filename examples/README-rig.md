# Neutral rig example

The `assets/shape` character and plate are original geometric drawings created by
`make_rig_example.py`. They use no photographs, model weights or generated family
art. The images and example data are CC0-1.0; the generator and renderer code are
GPL-3.0-or-later.

From the repository root, with Blender and ffmpeg installed:

```sh
stillstage cut examples/rig_shots.json out/rig-example
```

Use a fresh output directory. This three-second, silent example cycles through
REST, E, AI, O and MBP, including two blinks. It tests supplied state selection,
not speech recognition or phoneme accuracy. No soundtrack is downloaded or made.

A rig shot names a manifest, a pose track and a placement. `frames` is the exact
output length. `poses_offset` is a zero-based **frame** offset, not seconds; the
renderer slices both pose and blink tracks and rejects a short track. The current
rig renderer accepts 24 fps. Shot-list paths resolve relative to the shot-list
file. Placement uses source pixels, with an output origin and scale on a
1920×1080 canvas.

The default camera is locked. An optional placement camera object such as
`{"zoom_start":1,"zoom_end":1.03,"anchor":[0.5,0.5]}` makes a small crop zoom.
It does not track a character or create acting. Idle head motion leaves the body
root and feet fixed. Source artwork still requires visual review. Keep blink and mouth sprites at
distinct layer depths: coplanar transparent quads can hide each other. The example
places the blink above the mouths and fills transparent blink pixels with the face
colour to limit dark edge fringes.

To regenerate the neutral assets, choose a new empty directory:

```sh
python examples/make_rig_example.py --out /path/to/new-shape
```

The generator refuses a nonempty destination. The included manifests bind asset
hashes. Requested blinks and blinks with an available selected asset are reported
separately; a rig without a blink asset does not acquire one automatically.

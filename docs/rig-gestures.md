# Explicit rig gesture data

Optional `gestures` is an inline list in a `kind: rig` shot, or in its placement JSON (never both). It creates no art. Omission retains the existing idle and staging config. An empty list creates no motion channels.

```json
{"gestures": [{"preset": "head_tilt", "node": "head", "start_frame": 12, "end_frame": 36, "amplitude_degrees": 6}]}
```

All five event fields are required. Frame windows are local to the rendered shot, zero based, start inclusive/end exclusive; `poses_offset` does not offset gestures. Integer windows must fit entirely within the shot and contain at least three frames. Same-node windows cannot overlap. Different nodes may act concurrently.

Presets are `head_nod` (maximum absolute amplitude 8 degrees), `head_tilt` (10), and `arm_wave` (25). Amplitudes must be finite, nonzero numbers; negative values reverse direction. Head nod is a single sine-squared screen-plane inclination pulse. Head tilt eases in during the first quarter, holds its amplitude through the middle half, then eases out during the final quarter. Both return exactly to zero at the window endpoints: **neither is true 3D head pitch or a newly illustrated view**. Arm wave uses a sine wave with a sine envelope and exact zero endpoints.

Head events require an existing `head` node. Arm waves require an existing `arm`, `left_arm`, `right_arm`, `l_arm`, `r_arm`, or `arm_left/right/l/r` node directly owning an existing rig part; an arm may not parent body/torso/head. There is no missing-arm fallback. Ownership is the manifest's existing node/part binding, not a pixel/anatomy certification. Use independently reviewed rigs with anatomically separated arm layers. Unsupported presets/nodes, ownership, windows and amplitudes raise visible errors before staging or launching Blender.

Each active window replaces that node's idle angle; outside the window the original idle remains. Use zero idle if the boundary must meet stationary rest continuously. Compiled `gesture_tracks` contain exact frame-length degree arrays keyed by actor-qualified bone name, with null meaning existing idle. They are copied into portable config and repeated in `scene-audit.json`; the packed scene contains the applied quaternion keys. Renderer validation rejects missing bones, wrong lengths and nonfinite/out-of-range compiled values.

For persisted-scene integration review, use a neutral pre-existing split-arm rig, zero idle and a 9-frame `arm_wave` window; inspect the arm quaternion at first/middle/last and both signed lobes, verify root/torso keys stay zero, and compare the audit's exact channels to the staged config. Inspect the saved scene's actual bone ownership and rendered layer contact separately. No gesture request certifies anatomy, contact, story performance or lip sync.

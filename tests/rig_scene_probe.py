# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only integration probe, executed by Blender rather than pytest."""
import json
import sys
from pathlib import Path
import bpy

scene_path, config_path, report_path = map(Path, sys.argv[sys.argv.index("--") + 1:])
config = json.loads(config_path.read_text())
bpy.ops.wm.open_mainfile(filepath=str(scene_path))
scene = bpy.context.scene
for frame in range(config["frames"]):
    scene.frame_set(frame + 1)
    for actor in config["actors"]:
        pose = actor["track"]["poses"][frame]
        blink = actor["track"]["blink"][frame]
        for selector in actor["fragment"]["sprite_states"]:
            assert (not scene.objects[selector["sprite"]].hide_render) == (pose in selector["states"])
        for selector in actor["fragment"]["sprite_blinks"]:
            assert (not scene.objects[selector["sprite"]].hide_render) == blink
    camera = config.get("camera")
    if camera is None:
        assert abs(scene.camera.data.ortho_scale - 1.92) < 1e-6
        assert scene.camera.animation_data is None
    else:
        fraction = frame / (config["frames"] - 1) if config["frames"] > 1 else 0
        zoom = camera["zoom_start"] + fraction * (camera["zoom_end"] - camera["zoom_start"])
        expected = [(camera["anchor"][0] - .5) * 1.92 * (1 - 1 / zoom),
                    -(camera["anchor"][1] - .5) * 1.08 * (1 - 1 / zoom), 5]
        assert abs(scene.camera.data.ortho_scale - 1.92 / zoom) < 1e-6
        assert max(abs(a - b) for a, b in zip(scene.camera.location, expected)) < 1e-6
report_path.write_text(json.dumps({"visibility_matches_track": True, "camera_matches": True}))

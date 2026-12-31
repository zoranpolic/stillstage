# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional neutral integration: Blender and FFmpeg, never cutout models."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import pytest
from stillstage.rig import render
from rig_fixtures import make_placement, make_rig, make_track

@pytest.mark.blender
@pytest.mark.parametrize("with_blink", [True, False])
def test_neutral_render_exact_clock_and_persisted_poses(tmp_path, with_blink):
    blender = os.environ.get("STILLSTAGE_BLENDER") or shutil.which("blender")
    if not blender or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Blender, FFmpeg and FFprobe are required")
    rig = make_rig(tmp_path / "neutral", with_blink=with_blink)
    track = make_track(tmp_path / "track.json", blink=[False, True, False, False, False, True])
    camera = {"zoom_start": 1, "zoom_end": 1.03, "anchor": [.25, .75]} if with_blink else None
    placement = make_placement(tmp_path / "placement.json", tmp_path / "plate.png", camera=camera)
    job = tmp_path / "render with spaces"
    output = render(rig, track, placement, job, blender=blender, samples=1)
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(output)], text=True))
    video = [stream for stream in probe["streams"] if stream["codec_type"] == "video"]
    assert len(video) == 1
    assert (video[0]["width"], video[0]["height"], int(video[0]["nb_read_frames"])) == (1920, 1080, 6)
    assert video[0]["r_frame_rate"] == "24/1"
    assert not [stream for stream in probe["streams"] if stream["codec_type"] == "audio"]
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(output), "-f", "null", "-"], check=True)
    audit = json.loads((job / "out/scene-audit.json").read_text())
    assert audit["requested_blink_frames"]["shape"] == 2
    assert audit["applied_blink_frames"]["shape"] == (2 if with_blink else 0)
    result = tmp_path / "persisted.json"
    helper = Path(__file__).with_name("rig_scene_probe.py")
    subprocess.run([blender, "--background", "--factory-startup", "--python-exit-code", "7", "--python", str(helper), "--", str(job / "out/scene.blend"), str(job / "inputs/config.json"), str(result)], check=True)
    assert json.loads(result.read_text()) == {"visibility_matches_track": True, "camera_matches": True}

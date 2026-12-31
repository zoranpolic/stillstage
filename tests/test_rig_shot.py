# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact shot windows and output preservation using a fake renderer."""
import importlib
import json
from pathlib import Path
import pytest
from stillstage import util
from rig_fixtures import make_placement, make_rig, make_track

@pytest.fixture
def setup(tmp_path, monkeypatch):
    module = importlib.import_module("stillstage.rig.render")
    rig = make_rig(tmp_path / "neutral")
    track = make_track(tmp_path / "track.json", blink=[False, True, True, False, True, False])
    place = make_placement(tmp_path / "place.json", tmp_path / "plate.png")
    shot = {"kind": "rig", "manifest": str(rig), "poses": str(track), "placement": str(place), "frames": 3, "poses_offset": 2}
    target = tmp_path / "output with spaces.mp4"
    seen = []
    def fake_render(manifest, poses, placement, outdir, **kwargs):
        seen.append((json.loads(Path(poses).read_text()), json.loads(Path(placement).read_text())))
        path = Path(outdir) / "out/render.mp4"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"fixture output")
        return path
    monkeypatch.setattr(module, "render", fake_render)
    monkeypatch.setattr(util, "find_blender", lambda: "fixture-blender")
    monkeypatch.setattr(util, "count_frames", lambda path: 3)
    return module, shot, target, seen

def test_exact_pose_and_blink_window(setup):
    module, shot, target, seen = setup
    assert module.render_shot(shot, target) == str(target)
    assert seen[0][0] == {"fps": 24, "poses": ["AI", "O", "MBP"], "blink": [True, False, True]}
    assert seen[0][1]["seconds"] == 3 / 24
    receipt = json.loads((target.with_name(target.name + ".rig-work") / "shot-receipt.json").read_text())
    assert receipt["frames"] == 3 and receipt["poses_offset_frames"] == 2

@pytest.mark.parametrize("key,value", [("frames", 0), ("frames", True), ("frames", 2.5), ("poses_offset", -1), ("poses_offset", .5), ("poses_offset", 5), ("kind", "clip"), ("samples", True)])
def test_invalid_shot(setup, key, value):
    module, shot, target, seen = setup
    shot[key] = value
    with pytest.raises(ValueError):
        module.render_shot(shot, target)
    assert seen == [] and not target.exists()

@pytest.mark.parametrize("fps,res", [(25, 1080), (True, 1080), (24, 719), (24, 2160)])
def test_invalid_clock_or_resolution(setup, fps, res):
    module, shot, target, seen = setup
    with pytest.raises(ValueError):
        module.render_shot(shot, target, fps=fps, res=res)
    assert seen == []

def test_existing_target_preserved(setup):
    module, shot, target, seen = setup
    target.write_bytes(b"keep")
    with pytest.raises(ValueError):
        module.render_shot(shot, target)
    assert target.read_bytes() == b"keep" and seen == []

def test_concurrent_target_preserved(setup, monkeypatch):
    module, shot, target, seen = setup
    def concurrent(*args, **kwargs):
        source = target.with_name("fixture source.mp4")
        source.write_bytes(b"new")
        target.write_bytes(b"unrelated concurrent file")
        return source
    monkeypatch.setattr(module, "render", concurrent)
    with pytest.raises(FileExistsError):
        module.render_shot(shot, target)
    assert target.read_bytes() == b"unrelated concurrent file"

def test_render_failure_propagates(setup, monkeypatch):
    module, shot, target, seen = setup
    def fail(*args, **kwargs):
        raise RuntimeError("fixture failure")
    monkeypatch.setattr(module, "render", fail)
    with pytest.raises(RuntimeError, match="fixture failure"):
        module.render_shot(shot, target)
    assert not target.exists()

def test_wrong_final_clock_rejected(setup, monkeypatch):
    module, shot, target, seen = setup
    monkeypatch.setattr(util, "count_frames", lambda path: 4)
    with pytest.raises(RuntimeError, match="clock mismatch"):
        module.render_shot(shot, target)
    assert target.is_file()
    assert not (target.with_name(target.name + ".rig-work") / "shot-receipt.json").exists()

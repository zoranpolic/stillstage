# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact pose tracks, staging and subprocess refusal; no external processes run."""
import importlib
import json
from pathlib import Path
import subprocess

import pytest
from stillstage.rig import stage_job, validate_camera, validate_track
from rig_fixtures import make_placement, make_rig, make_track

@pytest.fixture
def inputs(tmp_path):
    rig = make_rig(tmp_path / "rig with spaces")
    track = make_track(tmp_path / "track.json")
    placement = make_placement(tmp_path / "placement.json", tmp_path / "plate.png")
    return rig, track, placement

def test_track_normalizes_numeric_fps_without_retiming():
    data = {"fps": 24.0, "poses": ["REST", "E", "AI", "O", "MBP", "REST"], "blink": [False] * 6}
    result = validate_track(data, .25)
    assert result == dict(data, fps=24, frames=6)

@pytest.mark.parametrize("fps", [25, 23.976, True, float("nan"), float("inf"), "24"])
def test_invalid_fps(fps):
    with pytest.raises(ValueError):
        validate_track({"fps": fps, "poses": ["REST"], "blink": [False]}, 1 / 24)

@pytest.mark.parametrize("seconds", [0, -1, .1, True, float("nan"), float("inf")])
def test_invalid_duration(seconds):
    with pytest.raises(ValueError):
        validate_track({"fps": 24, "poses": ["REST"], "blink": [False]}, seconds)

@pytest.mark.parametrize("poses,blink", [([], []), (["UNKNOWN"], [False]), ([1], [False]), (["REST"], [0]), (["REST"], []), (["REST"], None)])
def test_invalid_track_schema(poses, blink):
    with pytest.raises(ValueError):
        validate_track({"fps": 24, "poses": poses, "blink": blink}, 1 / 24)

def test_exact_length_requires_no_padding_or_truncation():
    data = {"fps": 24, "poses": ["REST"] * 6, "blink": [False] * 6}
    for seconds in (5 / 24, 7 / 24):
        with pytest.raises(ValueError):
            validate_track(data, seconds)

@pytest.mark.parametrize("camera", [None, [], {"pan": 1}, {"zoom_end": .99}, {"zoom_start": 1.26}, {"zoom_end": True}, {"zoom_end": float("nan")}, {"anchor": [0]}, {"anchor": [0, 2]}, {"anchor": [True, .5]}])
def test_invalid_camera(camera):
    with pytest.raises(ValueError):
        validate_camera(camera)

def test_default_and_explicit_camera(inputs, tmp_path):
    first = stage_job(*inputs, tmp_path / "locked")
    default = json.loads((first / "inputs/config.json").read_text())
    assert "camera" not in default
    placement = json.loads(inputs[2].read_text())
    placement["camera"] = {"zoom_start": 1, "zoom_end": 1.03, "anchor": [.25, .75]}
    inputs[2].write_text(json.dumps(placement))
    second = stage_job(*inputs, tmp_path / "moving")
    moving = json.loads((second / "inputs/config.json").read_text())
    assert moving["camera"] == placement["camera"]
    assert moving["actors"][0]["track"] == default["actors"][0]["track"]
    assert moving["frames"] == default["frames"] == 6
    assert "--python-exit-code 7" in (second / "job.sh").read_text()
    for sprite in moving["actors"][0]["fragment"]["sprites"]:
        assert not Path(sprite["path"]).is_absolute()
        assert (second / "inputs" / sprite["path"]).is_file()

def test_existing_output_preserved_without_launch(inputs, tmp_path, monkeypatch):
    module = importlib.import_module("stillstage.rig.render")
    destination = tmp_path / "occupied"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_text("keep")
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not launch"))
    with pytest.raises(ValueError):
        module.render(*inputs, destination, blender="fixture-blender")
    assert sentinel.read_text() == "keep"

def test_subprocess_failure_propagates(inputs, tmp_path, monkeypatch):
    module = importlib.import_module("stillstage.rig.render")
    def fail(command, **kwargs):
        assert kwargs["check"] is True
        assert command[command.index("--python-exit-code") + 1] == "7"
        raise subprocess.CalledProcessError(7, command)
    monkeypatch.setattr(module.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        module.render(*inputs, tmp_path / "failed", blender="fixture-blender")

def test_success_without_video_is_rejected(inputs, tmp_path, monkeypatch):
    module = importlib.import_module("stillstage.rig.render")
    monkeypatch.setattr(module.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0))
    with pytest.raises(RuntimeError, match="expected video"):
        module.render(*inputs, tmp_path / "missing", blender="fixture-blender")

def test_subprocess_argv_is_portable_and_not_shell(inputs, tmp_path, monkeypatch):
    module = importlib.import_module("stillstage.rig.render")
    seen = []
    def succeed(command, **kwargs):
        seen.append(command)
        assert isinstance(command, list)
        assert kwargs["check"] is True
        assert "shell" not in kwargs
        assert command[-2:] == ["inputs/config.json", "out"]
        path = Path(kwargs["cwd"]) / "out/render.mp4"
        path.parent.mkdir()
        path.write_bytes(b"fixture output, not real video")
    monkeypatch.setattr(module.subprocess, "run", succeed)
    output = module.render(*inputs, tmp_path / "output with spaces", blender="blender with spaces")
    assert output.is_file()
    assert seen[0][0] == "blender with spaces"

def test_bundled_neutral_example_loads_and_stages(tmp_path):
    from stillstage.rig import load_rig
    example = Path(__file__).resolve().parents[1] / "examples/assets/shape"
    rig = load_rig(example / "rig.json")
    assert rig.character_id == "shape"
    stage = stage_job(example / "rig.json", example / "poses.json", example / "placement.json", tmp_path / "example")
    config = json.loads((stage / "inputs/config.json").read_text())
    assert config["frames"] == 72
    assert config["seconds"] == 3

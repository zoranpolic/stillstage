# SPDX-License-Identifier: GPL-3.0-or-later
"""Neutral portable-rig contracts; no downloads or external art."""
import copy
import hashlib
import json
from pathlib import Path
import pytest
from PIL import Image
from stillstage.rig import RigError, instantiate, load_rig, merge_instances, pack_rig, resolve_pose
from rig_fixtures import make_rig

@pytest.fixture
def manifest(tmp_path):
    return make_rig(tmp_path / "source with spaces")

def test_generic_closed_states_have_distinct_art(manifest):
    rig = load_rig(manifest)
    for pose in ("REST", "MBP", "AI", "E", "O"):
        assert "mouth_" + pose.lower() in resolve_pose(rig, pose)["visible_parts"]

def test_preserved_rest_has_no_overlay(tmp_path):
    rig = load_rig(make_rig(tmp_path / "preserved", preserve_rest=True))
    for pose in ("REST", "MBP"):
        selected = resolve_pose(rig, pose)
        assert not selected["visible_features"]
        assert not any(p.startswith("mouth_") for p in selected["visible_parts"])

def test_missing_blink_is_not_applied(tmp_path):
    rig = load_rig(make_rig(tmp_path / "no blink", with_blink=False))
    selected = resolve_pose(rig, "REST", blink=True)
    assert selected["blink_requested"] is True
    assert selected["blink_applied"] is False
    assert "blink" not in selected["visible_parts"]
    assert instantiate(rig)["sprite_blinks"] == []

def test_blink_independent_of_mouth(manifest):
    rig = load_rig(manifest)
    for pose in ("REST", "MBP", "E", "AI", "O"):
        assert "blink" in resolve_pose(rig, pose, blink=True)["visible_parts"]
        assert "blink" not in resolve_pose(rig, pose)["visible_parts"]

def test_transform_namespace_and_no_mutation(manifest):
    rig = load_rig(manifest)
    before = copy.deepcopy(rig.data)
    one = instantiate(rig, actor_id="first", origin=(10, 20), scale=2)
    assert all(s["rect"] == [10., 20., 1024., 1024.] for s in one["sprites"])
    assert all(s["name"].startswith("first__") for s in one["sprites"])
    assert rig.data == before
    assert len(merge_instances([one, instantiate(rig, actor_id="second")])["bones"]) == 4
    with pytest.raises(RigError):
        merge_instances([one, one])

@pytest.mark.parametrize("scale", [0, -1, True, float("nan"), float("inf")])
def test_bad_transform(manifest, scale):
    with pytest.raises(RigError):
        instantiate(load_rig(manifest), scale=scale)

def test_unknown_pose(manifest):
    with pytest.raises(RigError):
        resolve_pose(load_rig(manifest), "unknown")

def test_pack_is_relative_and_hash_verified(manifest, tmp_path):
    before = manifest.read_bytes()
    packed = pack_rig(load_rig(manifest), tmp_path / "portable")
    assert manifest.read_bytes() == before
    for asset in json.loads(packed.read_text())["assets"]:
        assert not Path(asset["path"]).is_absolute()
        assert hashlib.sha256((packed.parent / asset["path"]).read_bytes()).hexdigest() == asset["sha256"]
    assert load_rig(packed).character_id == "shape"

def test_pack_preserves_occupied_destination(manifest, tmp_path):
    destination = tmp_path / "occupied"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(RigError):
        pack_rig(load_rig(manifest), destination)
    assert sentinel.read_text() == "keep"

def test_changed_asset_rejected(manifest):
    asset = manifest.parent / json.loads(manifest.read_text())["assets"][0]["path"]
    asset.write_bytes(asset.read_bytes() + b"changed")
    with pytest.raises(RigError):
        load_rig(manifest)

def test_rgb_asset_rejected_with_updated_hash(manifest):
    data = json.loads(manifest.read_text())
    asset = manifest.parent / data["assets"][0]["path"]
    Image.open(asset).convert("RGB").save(asset)
    data["assets"][0]["sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(data))
    with pytest.raises(RigError):
        load_rig(manifest)

@pytest.mark.parametrize("change", [
    lambda d: d.update(schema="unsupported/v9"),
    lambda d: d["nodes"][1].update(parent="missing"),
    lambda d: d["parts"][0].update(asset="missing"),
    lambda d: d["mouth_states"].update(AI=["missing"]),
    lambda d: d["assets"][0].update(image_size=[1, 1]),
])
def test_bad_schema_references(manifest, change):
    data = json.loads(manifest.read_text())
    change(data)
    manifest.write_text(json.dumps(data))
    with pytest.raises(RigError):
        load_rig(manifest)

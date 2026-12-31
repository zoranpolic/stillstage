# SPDX-License-Identifier: GPL-3.0-or-later
"""Neutral, locally generated test geometry; no downloads or external images."""
import hashlib
import json
import runpy
from pathlib import Path

from PIL import Image

EXAMPLE_GENERATOR = Path(__file__).resolve().parents[1] / "examples" / "make_rig_example.py"


def make_rig(directory, *, with_blink=True, preserve_rest=False):
    directory = Path(directory)
    runpy.run_path(str(EXAMPLE_GENERATOR))["create"](directory)
    manifest = directory / "rig.json"
    data = json.loads(manifest.read_text())
    if not with_blink:
        data["blink"] = None
        data["parts"] = [part for part in data["parts"] if part["id"] != "blink"]
    if preserve_rest:
        data["existing_pixel_likeness_only"] = True
        head = Image.open(directory / "head.png").convert("RGBA")
        head.alpha_composite(Image.open(directory / "mouth_rest.png").convert("RGBA"))
        head.save(directory / "head.png")
        for asset in data["assets"]:
            if asset["id"] == "head":
                asset["sha256"] = hashlib.sha256((directory / asset["path"]).read_bytes()).hexdigest()
        data["mouth_states"]["REST"] = []
        data["mouth_states"]["MBP"] = []
        data["parts"] = [part for part in data["parts"] if part["id"] not in ("mouth_rest", "mouth_mbp")]
    manifest.write_text(json.dumps(data, indent=2))
    return manifest


def make_track(path, poses=None, blink=None, fps=24.0):
    poses = ["REST", "E", "AI", "O", "MBP", "REST"] if poses is None else poses
    data = {"fps": fps, "poses": poses, "blink": [False] * len(poses) if blink is None else blink}
    Path(path).write_text(json.dumps(data))
    return Path(path)


def make_placement(path, plate, *, seconds=0.25, camera=None):
    Image.new("RGB", (320, 180), (210, 225, 235)).save(plate)
    data = {"plate": str(plate), "origin": [560, 50], "scale": 1.5, "seconds": seconds,
            "canvas": [1920, 1080], "plate_fit": "contain",
            "idle": {"head_degrees": 0, "tail_degrees": 0, "period_s": 3}}
    if camera is not None:
        data["camera"] = camera
    Path(path).write_text(json.dumps(data))
    return Path(path)

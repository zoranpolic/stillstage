# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable existing-pixel rigs and exact pose-driven rendering."""

from .loader import (
    RigAsset,
    RigError,
    POSES,
    load_rig,
    pack_rig,
    instantiate,
    merge_instances,
    resolve_pose,
)
from .render import (
    validate_track,
    validate_camera,
    validate_placement,
    stage_job,
    render,
    render_shot,
)

__all__ = [
    "RigAsset",
    "RigError",
    "POSES",
    "load_rig",
    "pack_rig",
    "instantiate",
    "merge_instances",
    "resolve_pose",
    "validate_track",
    "validate_camera",
    "validate_placement",
    "stage_job",
    "render",
    "render_shot",
]

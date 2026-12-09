"""World-distance near clipping for native MuJoCo camera observations."""

from __future__ import annotations

import math

MAX_NEAR_DISTANCE_METRES = 0.002


def configure_native_near_clip(model) -> None:
    """Cap the assembled model's near distance while preserving a smaller one.

    MuJoCo multiplies ``vis.map.znear`` by ``stat.extent``. Apply this policy
    after scene assembly and before creating a native renderer. It changes
    only the visual near factor; far clipping, depth units, camera calibration,
    collision geometry and dynamics retain their existing definitions.
    """
    extent = float(model.stat.extent)
    factor = float(model.vis.map.znear)
    if not math.isfinite(extent) or extent <= 0:
        raise ValueError("Native rendering requires a finite positive model extent.")
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("Native rendering requires a finite positive near factor.")
    if factor * extent > MAX_NEAR_DISTANCE_METRES:
        model.vis.map.znear = MAX_NEAR_DISTANCE_METRES / extent

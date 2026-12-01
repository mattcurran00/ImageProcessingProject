"""Waldo-finding pipeline.

This module holds the shared helpers (image resolution, downscaling, box
coordinate mapping). Detector adapters and the CLI driver are added in later
tasks.
"""

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


RESOURCES_DIR = Path(__file__).resolve().parent.parent / "resources"


def resolve_image(name: str, root: Path = RESOURCES_DIR) -> Path:
    """Find an image by filename anywhere under ``root``.

    An exact basename match is preferred. If several files match, the first
    (sorted) is returned and the choice is printed. If none match, a
    ``FileNotFoundError`` is raised whose message lists some available names.
    """
    root = Path(root)
    matches = sorted(p for p in root.rglob(name) if p.is_file())

    if not matches:
        available = sorted({p.name for p in root.rglob("*") if p.is_file()})
        preview = ", ".join(available[:15])
        more = "" if len(available) <= 15 else f", ... ({len(available)} total)"
        raise FileNotFoundError(
            f"No image named {name!r} under {root}. Available: {preview}{more}"
        )

    if len(matches) > 1:
        print(f"Multiple matches for {name!r}; using {matches[0]}")

    return matches[0]


def downscale(scene: np.ndarray, max_dim: int = 1200) -> Tuple[np.ndarray, float]:
    """Shrink ``scene`` so its largest side is at most ``max_dim``.

    Returns the (possibly unchanged) image and the scale factor ``f`` such that
    ``original_coord = detected_coord / f``. An image already within ``max_dim``
    is returned unchanged with ``f = 1.0``.
    """
    height, width = scene.shape[:2]
    largest = max(height, width)
    if largest <= max_dim:
        return scene, 1.0

    f = max_dim / largest
    new_w = round(width * f)
    new_h = round(height * f)
    resized = cv2.resize(scene, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, f


def map_box(
    box: Tuple[int, int, int, int],
    factor: float,
    bounds: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    """Map a box from downscaled space back to original pixels and clip it.

    ``box`` is divided by ``factor`` (so coordinates grow back to original
    resolution) and clipped to ``bounds = (W, H)`` so the box stays inside the
    image.
    """
    x, y, w, h = box
    width, height = bounds

    x = round(x / factor)
    y = round(y / factor)
    w = round(w / factor)
    h = round(h / factor)

    x = max(0, min(x, width))
    y = max(0, min(y, height))
    w = max(0, min(w, width - x))
    h = max(0, min(h, height - y))

    return x, y, w, h

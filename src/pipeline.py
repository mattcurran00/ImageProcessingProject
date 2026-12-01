"""Waldo-finding pipeline.

This module holds the shared helpers (image resolution, downscaling, box
coordinate mapping). Detector adapters and the CLI driver are added in later
tasks.
"""

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from detection import Detection
import waldo_candidates
import histogram
import template_search
import head_search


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


# --- Rendering ---------------------------------------------------------------

DISPLAY_H = 720            # height the scene is scaled to for display
CELL_W, CELL_H = 240, 170  # size of one method's cell in the crop strip
CAPTION_H = 22             # caption bar height within a cell
MIN_BOX = 22               # smallest box edge drawn on the scene (display px)
CROP_CONTEXT = 1.8         # padding multiplier around a pick for its zoom crop

# BGR colors per method; unknown methods fall back to gray.
METHOD_COLORS = {
    "color": (0, 0, 255),
    "histogram": (0, 215, 255),
    "fullbody": (0, 220, 0),
    "head": (255, 140, 0),
}


def _put_caption(cell: np.ndarray, text: str, color: Tuple[int, int, int]) -> None:
    """Draw a caption bar with ``text`` along the bottom of ``cell`` in place."""
    h, w = cell.shape[:2]
    cv2.rectangle(cell, (0, h - CAPTION_H), (w, h), (32, 32, 32), cv2.FILLED)
    cv2.putText(cell, text, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                color, 1, cv2.LINE_AA)


def _crop_cell(scene: np.ndarray, det, color: Tuple[int, int, int]) -> np.ndarray:
    """Build one strip cell: a padded zoom crop around ``det`` captioned, or a
    "no detection" placeholder when ``det`` is None."""
    cell = np.full((CELL_H, CELL_W, 3), 40, dtype=np.uint8)
    if det is None:
        _put_caption(cell, "no detection", (180, 180, 180))
        return cell

    H, W = scene.shape[:2]
    x, y, w, h = det.box
    cx, cy = x + w / 2.0, y + h / 2.0
    half = max(w, h, 24) * CROP_CONTEXT / 2.0
    x1 = max(0, int(cx - half))
    y1 = max(0, int(cy - half))
    x2 = min(W, int(cx + half))
    y2 = min(H, int(cy + half))
    crop = scene[y1:y2, x1:x2]
    if crop.size == 0:
        crop = scene[max(0, y):y + max(1, h), max(0, x):x + max(1, w)]
    if crop.size == 0:
        crop = scene[:1, :1]

    inner_h = CELL_H - CAPTION_H
    resized = cv2.resize(crop, (CELL_W, inner_h), interpolation=cv2.INTER_NEAREST)
    cell[:inner_h] = resized
    _put_caption(cell, f"{det.method} {det.score:.2f}", color)
    return cell


def render_result(scene: np.ndarray, detections) -> np.ndarray:
    """Render a composite: the scene with each detector's top pick boxed, next
    to a vertical strip of zoomed crops (one cell per method).

    ``detections`` maps a method name to a ``Detection`` or ``None``. ``scene``
    is not mutated.
    """
    H, W = scene.shape[:2]
    scale = DISPLAY_H / H
    disp_w = max(1, round(W * scale))
    display = cv2.resize(scene, (disp_w, DISPLAY_H), interpolation=cv2.INTER_AREA)

    for method, det in detections.items():
        if det is None:
            continue
        color = METHOD_COLORS.get(method, (160, 160, 160))
        x, y, w, h = det.box
        # Box in display coordinates, expanded to a minimum visible size.
        cx, cy = (x + w / 2.0) * scale, (y + h / 2.0) * scale
        dw = max(w * scale, MIN_BOX)
        dh = max(h * scale, MIN_BOX)
        x1 = max(0, int(cx - dw / 2)); y1 = max(0, int(cy - dh / 2))
        x2 = min(disp_w, int(cx + dw / 2)); y2 = min(DISPLAY_H, int(cy + dh / 2))
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        cv2.putText(display, f"{method} {det.score:.2f}", (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # Build the crop strip: one fixed cell per method key, stacked vertically.
    cells = [_crop_cell(scene, det, METHOD_COLORS.get(method, (160, 160, 160)))
             for method, det in detections.items()]
    strip = np.vstack(cells) if cells else np.zeros((DISPLAY_H, 1, 3), dtype=np.uint8)

    canvas_h = max(DISPLAY_H, strip.shape[0])
    left = np.zeros((canvas_h, disp_w, 3), dtype=np.uint8)
    left[:DISPLAY_H] = display
    right = np.zeros((canvas_h, strip.shape[1], 3), dtype=np.uint8)
    right[:strip.shape[0]] = strip
    return np.hstack([left, right])


# --- Driver ------------------------------------------------------------------

DETECTORS = [
    ("color", waldo_candidates),
    ("histogram", histogram),
    ("fullbody", template_search),
    ("head", head_search),
]


def run(name: str, output: Path = None):
    """Run every detector on the named image and render their top picks.

    Resolves ``name`` under ``resources/``, downscales for speed, runs each
    ``detect`` adapter on the downscaled scene, maps boxes back to original
    pixels, and renders the composite — saved to ``output`` or shown in a
    window. Returns the detections dict keyed by method.
    """
    path = resolve_image(name)
    scene = cv2.imread(str(path))
    if scene is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    print(f"Searching for Waldo in {path} ...", flush=True)
    H, W = scene.shape[:2]
    small, factor = downscale(scene)

    detections = {}
    for method, module in DETECTORS:
        det = module.detect(small)
        if det is not None:
            mapped = map_box(det.box, factor, (W, H))
            det = Detection(method, mapped, det.score)
            print(f"{method}: box={mapped} score={det.score:.3f}")
        else:
            print(f"{method}: no detection")
        detections[method] = det

    composite = render_result(scene, detections)
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), composite):
            raise OSError(f"Could not write output image: {output}")
        print(f"Saved result to {output}")
    else:
        cv2.imshow("Where's Waldo - detector picks", composite)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return detections


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Find Waldo in a resources/ image.")
    parser.add_argument("name", help="Image filename found under resources/ (e.g. Waldo_4.png)")
    parser.add_argument("--output", type=Path, help="Save the result image instead of showing a window")
    args = parser.parse_args()
    run(args.name, output=args.output)


if __name__ == "__main__":
    main()


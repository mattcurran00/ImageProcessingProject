"""Combined Waldo finder: colour isolation proposes regions, template matching ranks them.

Colour isolation (``ColorSpaceIsolation``) is good at saying *where* Waldo's
red/white stripes and blue trousers co-occur, but hands back several unranked
boxes. Template matching gives a similarity score, but over a whole busy scene
it fires on every patch of red/white noise.

Chaining them fixes both: we only run the template inside the colour
candidates, so the template's false positives are killed, and every colour
candidate gets a confidence score we can rank and draw.

Run with ``python combined.py`` from the ``src`` directory, or
``python src/combined.py <scene> --output out.png`` from the repo root.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from ColorSpaceIsolation import ColorSpaceIsolation


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = BASE_DIR / "resources/img/extractedimages/Waldo_6.png"
DEFAULT_TEMPLATE = BASE_DIR / "resources/img/templates/CroppedTemplate.png"

# Template is ~30x39; candidate torsos vary a lot, so try shrinking and growing it.
SCALES = [0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0]
# How much to grow each colour candidate before matching, so the template has room.
PADDING = 14


def _best_in_region(region, template, scales):
    """Return (score, (x, y), (w, h)) for the best template hit inside a region."""
    region_h, region_w = region.shape[:2]
    best_score = -1.0
    best_loc = None
    best_size = None

    for scale in scales:
        resized = cv2.resize(template, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_AREA)
        t_h, t_w = resized.shape[:2]
        if t_h > region_h or t_w > region_w:
            continue

        response = cv2.matchTemplate(region, resized, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(response)
        if max_val > best_score:
            best_score = max_val
            best_loc = max_loc
            best_size = (t_w, t_h)

    return best_score, best_loc, best_size


def find_waldo(scene, template, scales=SCALES, padding=PADDING):
    """Colour-isolate candidate regions, then score each with template matching.

    Returns ``(results, mask)`` where ``results`` is a list of
    ``(score, (x, y, w, h))`` sorted best-first in scene coordinates, and
    ``mask`` is the colour-isolation mask (for the reveal).
    """
    mask, boxes = ColorSpaceIsolation().getMaskAndPositions(scene)
    scene_h, scene_w = scene.shape[:2]
    results = []

    for (x, y, w, h) in boxes:
        x0 = max(0, x - padding)
        y0 = max(0, y - padding)
        x1 = min(scene_w, x + w + padding)
        y1 = min(scene_h, y + h + padding)
        region = scene[y0:y1, x0:x1]

        score, loc, size = _best_in_region(region, template, scales)
        if loc is None:
            continue

        match_x, match_y = loc
        t_w, t_h = size
        results.append((score, (x0 + match_x, y0 + match_y, t_w, t_h)))

    results.sort(key=lambda item: item[0], reverse=True)
    return results, mask


def reveal(scene, mask):
    """Grey out everything except the colour-isolated regions (colour reveal)."""
    gray = cv2.cvtColor(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    colour_part = cv2.bitwise_and(scene, scene, mask=mask)
    gray_part = cv2.bitwise_and(gray, gray, mask=cv2.bitwise_not(mask))
    return cv2.bitwise_or(colour_part, gray_part)


def annotate(scene, results, mask=None, top_k=6):
    """Draw ranked matches (best green, rest orange) over the colour reveal."""
    output = reveal(scene, mask) if mask is not None else scene.copy()
    for rank, (score, (x, y, w, h)) in enumerate(results[:top_k], start=1):
        color = (0, 255, 0) if rank == 1 else (0, 190, 255)
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        cv2.putText(output, f"#{rank} {score:.2f}", (x, max(y - 5, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output", type=Path,
                        help="Save annotated image instead of opening a window")
    args = parser.parse_args()

    scene = cv2.imread(str(args.scene))
    template = cv2.imread(str(args.template))
    if scene is None:
        parser.error(f"Could not read scene image: {args.scene}")
    if template is None:
        parser.error(f"Could not read template image: {args.template}")

    print(f"Finding Waldo in {args.scene}...", flush=True)
    results, mask = find_waldo(scene, template)

    if not results:
        print("No colour candidates found - nothing to match against.")
        return

    for rank, (score, box) in enumerate(results[:6], start=1):
        print(f"#{rank}: score={score:.3f}, box={box}")

    output = annotate(scene, results, mask)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), output):
            parser.error(f"Could not write output image: {args.output}")
        print(f"Saved annotated image to {args.output}")
    else:
        cv2.imshow("Combined Waldo detection", cv2.resize(output, None, fx=0.5, fy=0.5))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

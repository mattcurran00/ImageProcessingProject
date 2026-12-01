"""Search for the full-body Waldo reference with masked multi-scale matching.

The transparent pixels around ``fullbody.png`` are ignored while matching.
Run with ``.venv/bin/python python/template_search.py``.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from detection import Detection


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = BASE_DIR / "resources/img/extractedImages/Waldo_4.png"
DEFAULT_TEMPLATE = BASE_DIR / "resources/img/templates/fullbody.png"


def candidates(scene, template, top_k=12):
    if template.ndim != 3 or template.shape[2] != 4:
        raise ValueError("Template must be an RGBA image with transparency")

    alpha = template[:, :, 3]
    points = cv2.findNonZero(alpha)
    x0, y0, width, height = cv2.boundingRect(points)
    reference = template[y0:y0 + height, x0:x0 + width, :3]
    mask = alpha[y0:y0 + height, x0:x0 + width]
    scene_h, scene_w = scene.shape[:2]
    results = []

    # Image figures are small, so search a broad range of template scales.
    for target_h in (32, 38, 45, 54, 64, 76, 90, 108, 128):
        target_w = round(width * target_h / height)
        if target_h > scene_h or target_w > scene_w:
            continue
        resized = cv2.resize(reference, (target_w, target_h), interpolation=cv2.INTER_AREA)
        resized_mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        response = cv2.matchTemplate(
            scene, resized, cv2.TM_SQDIFF_NORMED, mask=resized_mask
        )

        # Preserve a few local minima per scale; nearby detections are removed below.
        work = response.copy()
        for _ in range(4):
            min_val, _, min_loc, _ = cv2.minMaxLoc(work)
            results.append((1.0 - float(min_val), min_loc[0], min_loc[1], target_w, target_h))
            px, py = min_loc
            work[max(0, py - target_h // 2):py + target_h // 2 + 1,
                 max(0, px - target_w // 2):px + target_w // 2 + 1] = 1.0

    results.sort(key=lambda item: item[0], reverse=True)
    selected = []
    for item in results:
        _, x, y, width, height = item
        cx, cy = x + width / 2, y + height / 2
        if any(
            abs(cx - (sx + sw / 2)) < min(width, sw) * 0.55
            and abs(cy - (sy + sh / 2)) < min(height, sh) * 0.55
            for _, sx, sy, sw, sh in selected
        ):
            continue
        selected.append(item)
        if len(selected) >= top_k:
            break
    return selected


def detect(scene):
    """Return the full-body template detector's best guess, or None if none."""
    template = cv2.imread(str(DEFAULT_TEMPLATE), cv2.IMREAD_UNCHANGED)
    if template is None:
        raise FileNotFoundError(f"Could not read full-body template: {DEFAULT_TEMPLATE}")
    results = candidates(scene, template)
    if not results:
        return None
    score, x, y, w, h = results[0]
    return Detection("fullbody", (x, y, w, h), float(score))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output", type=Path, help="Save annotated image instead of opening a window")
    args = parser.parse_args()
    scene = cv2.imread(str(args.scene))
    template = cv2.imread(str(args.template), cv2.IMREAD_UNCHANGED)
    if scene is None:
        parser.error(f"Could not read scene image: {args.scene}")
    if template is None:
        parser.error(f"Could not read template image: {args.template}")

    print(f"Matching full-body template in {args.scene}...", flush=True)
    try:
        matches = candidates(scene, template)
    except ValueError as error:
        parser.error(str(error))
    output = scene.copy()
    for rank, (score, x, y, width, height) in enumerate(matches, start=1):
        color = (0, 255, 0) if rank == 1 else (0, 190, 255)
        cv2.rectangle(output, (x, y), (x + width, y + height), color, 2)
        cv2.putText(output, f"#{rank} {score:.3f}", (x, max(y - 5, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        print(f"#{rank}: score={score:.3f}, box=({x}, {y}, {width}, {height})")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), output):
            parser.error(f"Could not write output image: {args.output}")
        print(f"Saved annotated image to {args.output}")
    else:
        cv2.imshow("Waldo template matches", cv2.resize(output, None, fx=0.5, fy=0.5))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""Find likely Waldo locations using spatially aware HSV histograms.

Run from any directory with ``python3 python/histogram.py [scene.png]``.
The default scene is resources/img/extractedImages/Waldo_4.png.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from detection import Detection


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE = BASE_DIR / "resources/img/templates/CroppedTemplate.png"
DEFAULT_SCENE = BASE_DIR / "resources/img/extractedImages/Waldo_4.png"

# A 2D H/S histogram is less sensitive to lighting changes than BGR, while
# dropping value makes the comparison less sensitive to shadows.
HIST_BINS = (18, 24)
HIST_RANGES = (0, 180, 0, 256)
GRID = (2, 2)


def hsv_histogram(patch):
    return cv2.calcHist([patch], [0, 1], None, HIST_BINS, HIST_RANGES)


def compare_spatial_histograms(template_hsv, roi_hsv):
    """Compare matching grid cells so color placement contributes to the score."""
    scores = []
    rows, cols = GRID
    height, width = template_hsv.shape[:2]

    for row in range(rows):
        y0, y1 = row * height // rows, (row + 1) * height // rows
        ry0, ry1 = row * roi_hsv.shape[0] // rows, (row + 1) * roi_hsv.shape[0] // rows
        for col in range(cols):
            x0, x1 = col * width // cols, (col + 1) * width // cols
            rx0, rx1 = col * roi_hsv.shape[1] // cols, (col + 1) * roi_hsv.shape[1] // cols
            reference = hsv_histogram(template_hsv[y0:y1, x0:x1])
            candidate = hsv_histogram(roi_hsv[ry0:ry1, rx0:rx1])
            cv2.normalize(reference, reference, alpha=1, norm_type=cv2.NORM_L1)
            cv2.normalize(candidate, candidate, alpha=1, norm_type=cv2.NORM_L1)
            # Bhattacharyya distance is in [0, 1]; convert it to a higher-is-better score.
            scores.append(1.0 - cv2.compareHist(reference, candidate, cv2.HISTCMP_BHATTACHARYYA))

    return float(np.mean(scores))


def find_candidates(scene, template, step=12, top_k=10):
    scene_hsv = cv2.cvtColor(scene, cv2.COLOR_BGR2HSV)
    template_hsv = cv2.cvtColor(template, cv2.COLOR_BGR2HSV)
    template_h, template_w = template.shape[:2]
    aspect = template_w / template_h
    candidates = []

    # Keep the template's tall aspect ratio while allowing moderate size changes.
    for scale in (0.75, 0.9, 1.0, 1.25, 1.6, 2.0):
        height = max(9, round(template_h * scale))
        width = max(7, round(height * aspect))
        if height > scene.shape[0] or width > scene.shape[1]:
            continue

        for y in range(0, scene.shape[0] - height + 1, step):
            for x in range(0, scene.shape[1] - width + 1, step):
                roi = scene_hsv[y:y + height, x:x + width]
                score = compare_spatial_histograms(template_hsv, roi)
                candidates.append((score, x, y, width, height))

    candidates.sort(key=lambda item: item[0], reverse=True)

    # Histogram windows overlap heavily. Keep only spatially distinct peaks.
    selected = []
    for candidate in candidates:
        _, x, y, width, height = candidate
        center = (x + width / 2, y + height / 2)
        if any(
            abs(center[0] - (sx + sw / 2)) < min(width, sw) * 0.6
            and abs(center[1] - (sy + sh / 2)) < min(height, sh) * 0.6
            for _, sx, sy, sw, sh in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) == top_k:
            break

    return selected


def detect(scene):
    """Return the histogram detector's best guess, or None if it finds none."""
    template = cv2.imread(str(DEFAULT_TEMPLATE))
    if template is None:
        raise FileNotFoundError(f"Could not read histogram template: {DEFAULT_TEMPLATE}")
    results = find_candidates(scene, template)
    if not results:
        return None
    score, x, y, w, h = results[0]
    return Detection("histogram", (x, y, w, h), float(score))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output", type=Path, help="Save annotated output instead of opening a window")
    args = parser.parse_args()

    template = cv2.imread(str(args.template))
    scene = cv2.imread(str(args.scene))
    if template is None:
        parser.error(f"Could not read template image: {args.template}")
    if scene is None:
        parser.error(f"Could not read scene image: {args.scene}")

    print(f"Scanning {args.scene} for Waldo (this can take a little while)...", flush=True)
    candidates = find_candidates(scene, template)
    output = scene.copy()
    for rank, (score, x, y, width, height) in enumerate(candidates, start=1):
        color = (0, 255, 0) if rank == 1 else (0, 190, 255)
        cv2.rectangle(output, (x, y), (x + width, y + height), color, 2)
        cv2.putText(output, f"{score:.3f}", (x, max(y - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        print(f"#{rank}: score={score:.4f}, box=({x}, {y}, {width}, {height})")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), output):
            parser.error(f"Could not write output image: {args.output}")
        print(f"Saved annotated image to {args.output}")
    else:
        preview = cv2.resize(output, None, fx=0.5, fy=0.5)
        cv2.imshow("Histogram candidates", preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""Locate likely Waldo figures from their red/white top and blue trousers.

This uses HSV color masks and integral images, independently of histogram.py.
Run with ``.venv/bin/python python/waldo_candidates.py``.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from detection import Detection


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = BASE_DIR / "resources/img/extractedImages/Waldo_4.png"


def integral(mask):
    return cv2.integral(mask, sdepth=cv2.CV_32S)


def count(integral_mask, x, y, width, height):
    return int(
        integral_mask[y + height, x + width]
        - integral_mask[y, x + width]
        - integral_mask[y + height, x]
        + integral_mask[y, x]
    )


def color_masks(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 85, 65), (12, 255, 255))
    red |= cv2.inRange(hsv, (168, 85, 65), (179, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 160), (179, 90, 255))
    blue = cv2.inRange(hsv, (88, 75, 45), (125, 255, 255))
    return tuple(integral(mask) for mask in (red, white, blue))


def find_candidates(image, step=4, top_k=15):
    red_i, white_i, blue_i = color_masks(image)
    image_h, image_w = image.shape[:2]
    candidates = []

    # Waldo's body is tall. Search plausible figure heights and retain that ratio.
    for height in (44, 54, 66, 80, 96, 116, 140):
        width = round(height * 0.53)
        if height > image_h or width > image_w:
            continue

        # Test color placement within the figure: red/white clothing above blue.
        zones = (
            (0.08, 0.31),   # hat and head
            (0.29, 0.66),   # striped shirt
            (0.58, 0.96),   # trousers
        )
        for y in range(4, image_h - height + 1, step):
            for x in range(0, image_w - width + 1, step):
                zone_counts = []
                for top, bottom in zones:
                    zy = y + round(top * height)
                    zh = max(1, round((bottom - top) * height))
                    zone_counts.append((
                        count(red_i, x, zy, width, zh) / (width * zh),
                        count(white_i, x, zy, width, zh) / (width * zh),
                        count(blue_i, x, zy, width, zh) / (width * zh),
                    ))

                hat_red, hat_white, _ = zone_counts[0]
                shirt_red, shirt_white, shirt_blue = zone_counts[1]
                _, _, pants_blue = zone_counts[2]

                # Waldo's shirt has several horizontal red and white bands.
                shirt_top = y + round(0.31 * height)
                shirt_bottom = y + round(0.64 * height)
                band_height = max(1, (shirt_bottom - shirt_top) // 4)
                bands = []
                for band in range(4):
                    by = shirt_top + band * band_height
                    bh = band_height if band < 3 else shirt_bottom - by
                    area = width * bh
                    bands.append((
                        count(red_i, x, by, width, bh) / area,
                        count(white_i, x, by, width, bh) / area,
                    ))
                band_colors = ["r" if red > white else "w" for red, white in bands]
                band_strength = [max(red, white) for red, white in bands]
                stripe_coverage = sum(value > 0.06 for value in band_strength) / 4
                alternations = sum(
                    band_colors[i] != band_colors[i + 1]
                    and band_strength[i] > 0.06
                    and band_strength[i + 1] > 0.06
                    for i in range(3)
                ) / 3

                # Reward the sequence of red/white near the top, red/white in
                # the shirt, and blue lower down. Ignore weak color evidence.
                score = (
                    0.10 * min(hat_red / 0.12, 1.0)
                    + 0.08 * min(hat_white / 0.12, 1.0)
                    + 0.14 * min(shirt_red / 0.24, 1.0)
                    + 0.14 * min(shirt_white / 0.22, 1.0)
                    + 0.19 * min(pants_blue / 0.24, 1.0)
                    + 0.20 * stripe_coverage
                    + 0.20 * alternations
                    - 0.10 * min(shirt_blue / 0.20, 1.0)
                )
                if (shirt_red > 0.025 and shirt_white > 0.025 and pants_blue > 0.035
                        and stripe_coverage >= 0.5):
                    candidates.append((score, x, y, width, height))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = []
    for candidate in candidates:
        _, x, y, width, height = candidate
        cx, cy = x + width / 2, y + height / 2
        if any(
            abs(cx - (sx + sw / 2)) < min(width, sw) * 0.6
            and abs(cy - (sy + sh / 2)) < min(height, sh) * 0.6
            for _, sx, sy, sw, sh in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) >= top_k:
            break
    return selected


def detect(scene):
    """Return the color detector's single best guess, or None if it finds none."""
    results = find_candidates(scene)
    if not results:
        return None
    score, x, y, w, h = results[0]
    return Detection("color", (x, y, w, h), float(score))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--output", type=Path, help="Save annotated image instead of opening a window")
    parser.add_argument("--top", type=int, default=15, help="Number of candidate boxes to display")
    args = parser.parse_args()

    image = cv2.imread(str(args.scene))
    if image is None:
        parser.error(f"Could not read scene image: {args.scene}")

    print(f"Searching color patterns in {args.scene}...", flush=True)
    candidates = find_candidates(image, top_k=max(1, args.top))
    output = image.copy()
    for rank, (score, x, y, width, height) in enumerate(candidates, start=1):
        color = (0, 255, 0) if rank == 1 else (0, 190, 255)
        cv2.rectangle(output, (x, y), (x + width, y + height), color, 2)
        cv2.putText(output, f"#{rank} {score:.2f}", (x, max(y - 5, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        print(f"#{rank}: score={score:.3f}, box=({x}, {y}, {width}, {height})")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), output):
            parser.error(f"Could not write output image: {args.output}")
        print(f"Saved annotated image to {args.output}")
    else:
        cv2.imshow("Waldo color candidates", cv2.resize(output, None, fx=0.5, fy=0.5))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

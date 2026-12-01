"""Live magnifying-glass overlay for Waldo puzzle images.

Move the mouse over the window to zoom in on the area under the cursor.
Press any key to exit.

Usage:
    python src/magnifier.py [image_path]
"""

import argparse
import sys
from pathlib import Path

import cv2


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = BASE_DIR / "resources/img/samples/waldo.jpg"

PATCH_RADIUS = 32      # half-side of source region captured around cursor (px)
OVERLAY_SIZE = 200     # displayed overlay inset dimensions (px)
OVERLAY_MARGIN = 12    # gap from window edge (px)
BORDER_COLOR = (20, 20, 20)
MAX_DISPLAY_DIM = 900  # scale image so longest edge <= this (px)


def _scale_to_display(image):
    """Return (scaled, sx, sy) fitting the image to MAX_DISPLAY_DIM."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= MAX_DISPLAY_DIM:
        return image.copy(), 1.0, 1.0
    scale = MAX_DISPLAY_DIM / longest
    nw, nh = int(w * scale), int(h * scale)
    scaled = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    return scaled, w / nw, h / nh


def _draw_magnifier(frame, source, cx, cy, sx, sy):
    """Draw a zoomed inset and region indicator onto frame in-place.

    sx, sy: source_dim / frame_dim — how many source pixels per display pixel.
    """
    src_h, src_w = source.shape[:2]
    frame_h, frame_w = frame.shape[:2]

    src_cx = int(cx * sx)
    src_cy = int(cy * sy)

    x0 = max(0, src_cx - PATCH_RADIUS)
    y0 = max(0, src_cy - PATCH_RADIUS)
    x1 = min(src_w, src_cx + PATCH_RADIUS)
    y1 = min(src_h, src_cy + PATCH_RADIUS)
    patch = source[y0:y1, x0:x1]
    if patch.size == 0:
        return

    zoomed = cv2.resize(patch, (OVERLAY_SIZE, OVERLAY_SIZE), interpolation=cv2.INTER_LINEAR)

    # Top-right inset
    ox = frame_w - OVERLAY_SIZE - OVERLAY_MARGIN
    oy = OVERLAY_MARGIN
    frame[oy:oy + OVERLAY_SIZE, ox:ox + OVERLAY_SIZE] = zoomed

    # Overlay border
    cv2.rectangle(frame,
                  (ox - 2, oy - 2),
                  (ox + OVERLAY_SIZE + 1, oy + OVERLAY_SIZE + 1),
                  BORDER_COLOR, 2)

    # Indicator rectangle on the main image showing the captured region
    ind_x0 = max(0, int(x0 / sx))
    ind_y0 = max(0, int(y0 / sy))
    ind_x1 = min(frame_w - 1, int(x1 / sx))
    ind_y1 = min(frame_h - 1, int(y1 / sy))
    cv2.rectangle(frame, (ind_x0, ind_y0), (ind_x1, ind_y1), BORDER_COLOR, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=DEFAULT_IMAGE)
    args = parser.parse_args()

    source = cv2.imread(str(args.image))
    if source is None:
        sys.exit(f"Could not read image: {args.image}")

    display, sx, sy = _scale_to_display(source)
    win_name = f"Magnifier — {args.image.name}"
    cv2.namedWindow(win_name)

    pos = [display.shape[1] // 2, display.shape[0] // 2]

    def on_mouse(event, x, y, flags, param):
        pos[0], pos[1] = x, y

    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        frame = display.copy()
        _draw_magnifier(frame, source, pos[0], pos[1], sx, sy)
        cv2.imshow(win_name, frame)
        if cv2.waitKey(16) != -1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

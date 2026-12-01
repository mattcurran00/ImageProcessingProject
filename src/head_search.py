"""Search for Waldo's face using the existing cropped head template."""

import argparse
from pathlib import Path

import cv2

from detection import Detection


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = BASE_DIR / "resources/img/extractedImages/Waldo_4.png"
DEFAULT_TEMPLATE = BASE_DIR / "resources/img/templates/Waldo4Face.png"


def find_heads(scene, template, top_k=15, min_x=670):
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    scene_gray = cv2.cvtColor(scene[:, min_x:], cv2.COLOR_BGR2GRAY)
    template_h, template_w = template_gray.shape
    scene_h, scene_w = scene_gray.shape
    matches = []

    # Faces in the puzzle are tiny; try a range of head heights in scene pixels.
    for target_h in (7, 8, 9, 10, 12, 14, 16, 19, 22, 26):
        target_w = round(template_w * target_h / template_h)
        if target_h > scene_h or target_w > scene_w:
            continue
        resized = cv2.resize(template_gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
        response = cv2.matchTemplate(scene_gray, resized, cv2.TM_CCOEFF_NORMED)
        work = response.copy()
        # Keep several strong local peaks at each scale.
        for _ in range(8):
            _, score, _, loc = cv2.minMaxLoc(work)
            x, y = loc
            matches.append((float(score), x + min_x, y, target_w, target_h))
            work[max(0, y - target_h):y + target_h + 1,
                 max(0, x - target_w):x + target_w + 1] = -1

    matches.sort(key=lambda item: item[0], reverse=True)
    selected = []
    for item in matches:
        _, x, y, width, height = item
        cx, cy = x + width / 2, y + height / 2
        if any(
            abs(cx - (sx + sw / 2)) < min(width, sw) * 0.65
            and abs(cy - (sy + sh / 2)) < min(height, sh) * 0.65
            for _, sx, sy, sw, sh in selected
        ):
            continue
        selected.append(item)
        if len(selected) >= top_k:
            break
    return selected


def detect(scene):
    """Return the head template detector's best guess, or None if it finds none.

    Uses min_x=0 so arbitrary images are not cropped (the 670 default is
    specific to one book page's sidebar).
    """
    template = cv2.imread(str(DEFAULT_TEMPLATE))
    if template is None:
        raise FileNotFoundError(f"Could not read head template: {DEFAULT_TEMPLATE}")
    results = find_heads(scene, template, min_x=0)
    if not results:
        return None
    score, x, y, w, h = results[0]
    return Detection("head", (x, y, w, h), float(score))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output", type=Path, help="Save annotated output instead of opening a window")
    parser.add_argument("--min-x", type=int, default=670,
                        help="Ignore pixels left of this x coordinate (default excludes Waldo's sidebar illustration)")
    args = parser.parse_args()
    scene = cv2.imread(str(args.scene))
    template = cv2.imread(str(args.template))
    if scene is None:
        parser.error(f"Could not read scene image: {args.scene}")
    if template is None:
        parser.error(f"Could not read face template: {args.template}")

    print(f"Searching for the head template in {args.scene}...", flush=True)
    matches = find_heads(scene, template, min_x=max(0, args.min_x))
    output = scene.copy()
    for rank, (score, x, y, width, height) in enumerate(matches, 1):
        color = (0, 255, 0) if rank == 1 else (0, 190, 255)
        # Enlarge boxes for visibility; matching is still done on the head crop.
        cv2.rectangle(output, (x - width, y - height),
                      (x + 2 * width, y + 2 * height), color, 2)
        cv2.putText(output, f"#{rank} {score:.2f}", (x, max(y - height, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        print(f"#{rank}: score={score:.3f}, head=({x}, {y}, {width}, {height})")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), output):
            parser.error(f"Could not write output image: {args.output}")
        print(f"Saved annotated image to {args.output}")
    else:
        cv2.imshow("Waldo face candidates", cv2.resize(output, None, fx=0.5, fy=0.5))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

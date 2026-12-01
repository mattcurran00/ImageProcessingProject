import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import waldo_candidates, histogram, template_search, head_search
from detection import Detection

SCENE = str(Path(__file__).resolve().parent.parent / "resources/img/extractedimages/Waldo_4.png")

def _check(det, scene):
    assert det is None or isinstance(det, Detection)
    if det is not None:
        x, y, w, h = det.box
        H, W = scene.shape[:2]
        assert 0 <= x and 0 <= y and x + w <= W and y + h <= H and w > 0 and h > 0
        assert isinstance(det.score, float)

def test_each_detector_returns_valid_detection_or_none():
    scene = cv2.imread(SCENE)
    for mod in (waldo_candidates, histogram, template_search, head_search):
        _check(mod.detect(scene), scene)

def test_color_detector_returns_none_on_blank_image():
    blank = np.full((200, 200, 3), 128, dtype=np.uint8)
    assert waldo_candidates.detect(blank) is None

def test_detector_method_labels():
    scene = cv2.imread(SCENE)
    labels = {m: mod.detect(scene) for m, mod in
              [("color", waldo_candidates), ("histogram", histogram),
               ("fullbody", template_search), ("head", head_search)]}
    for name, det in labels.items():
        if det is not None:
            assert det.method == name

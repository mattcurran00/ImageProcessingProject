import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import pipeline
from detection import Detection

def _scene():
    return np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)

def test_render_returns_image_and_does_not_mutate_scene():
    scene = _scene()
    before = scene.copy()
    dets = {"color": Detection("color", (10, 10, 40, 80), 0.6),
            "histogram": None, "fullbody": None, "head": None}
    out = pipeline.render_result(scene, dets)
    assert out.ndim == 3 and out.shape[2] == 3 and out.size > 0
    assert np.array_equal(scene, before)

def test_render_handles_all_none():
    out = pipeline.render_result(_scene(),
        {"color": None, "histogram": None, "fullbody": None, "head": None})
    assert out.size > 0  # strip still has four "no detection" cells

def test_render_handles_tiny_box():
    scene = _scene()
    dets = {"head": Detection("head", (150, 150, 6, 7), 0.4),
            "color": None, "histogram": None, "fullbody": None}
    out = pipeline.render_result(scene, dets)  # must not raise on tiny/edge crop
    assert out.size > 0

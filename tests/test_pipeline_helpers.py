import numpy as np
from pathlib import Path
import pytest
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import pipeline
from detection import Detection

def test_detection_fields():
    d = Detection(method="color", box=(1, 2, 3, 4), score=0.5)
    assert d.method == "color" and d.box == (1, 2, 3, 4) and d.score == 0.5

def test_resolve_image_exact_basename():
    p = pipeline.resolve_image("waldo.jpg")
    assert p.name == "waldo.jpg" and p.exists()

def test_resolve_image_missing_raises():
    with pytest.raises(FileNotFoundError):
        pipeline.resolve_image("not_a_real_file_xyz.png")

def test_downscale_caps_largest_dimension():
    big = np.zeros((2400, 600, 3), dtype=np.uint8)
    out, f = pipeline.downscale(big, max_dim=1200)
    assert max(out.shape[:2]) == 1200 and f == pytest.approx(0.5)

def test_downscale_noop_when_small():
    small = np.zeros((100, 80, 3), dtype=np.uint8)
    out, f = pipeline.downscale(small, max_dim=1200)
    assert out.shape == small.shape and f == 1.0

def test_map_box_scales_and_clips_to_bounds():
    # detected at factor 0.5 → doubled; clipped so x+w <= W, y+h <= H
    box = pipeline.map_box((10, 10, 100, 100), factor=0.5, bounds=(150, 150))
    x, y, w, h = box
    assert (x, y) == (20, 20) and x + w <= 150 and y + h <= 150

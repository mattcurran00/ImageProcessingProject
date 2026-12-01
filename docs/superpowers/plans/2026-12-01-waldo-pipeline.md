# Waldo-Finding Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A single terminal command that takes an image name from `resources/`, runs all four OpenCV Waldo detectors on it, and shows each detector's top pick as labeled boxes plus a strip of zoomed crops.

**Architecture:** A shared `Detection` record and a `src/pipeline.py` driver. Each existing detector module gains a `detect(scene_bgr) -> Detection | None` adapter that wraps its existing ranking code and returns the #1 pick. The pipeline resolves the image, downscales it for speed, runs the four adapters, maps boxes back to original coordinates, and renders one composite image.

**Tech Stack:** Python 3, OpenCV 5 (`cv2`), NumPy, in the existing `.venv`. Tests with pytest.

**Spec:** `docs/superpowers/specs/2026-12-01-waldo-pipeline-design.md`

## Global Constraints

- No machine learning — OpenCV image-processing only.
- Do not break the standalone `main()` of any existing detector script.
- Top-pick logic must not be duplicated: each detector's `detect` and its `main()` call the same existing ranking function.
- `Detection.box` is `(x, y, w, h)` in the coordinate space of the scene passed to `detect`; the pipeline owns downscale and the map back to original pixels.
- Run everything with the project venv: `.venv/bin/python`, `.venv/bin/pytest`.

## Review Focus

- **Image name not found / ambiguous:** a typo'd or missing name should print a clear error (and nearby candidates), not a stack trace. Pinned in Task 1.
- **A detector returns no pick:** color detector returns `None` on a non-Waldo image; the renderer must draw no box and show a "no detection" cell, not crash or misalign. Pinned in Tasks 2 and 3.
- **Box clipped to image bounds after downscale map-back:** a mapped/expanded box must stay inside the original image so crop extraction never produces an empty array. Pinned in Task 1.
- **Template larger than a tiny scene:** template detectors skip scales bigger than the scene; on a very small image they may yield `None` — treated like any missing pick. Pinned in Task 2.
- **Non-RGBA full-body template:** `template_search` requires an alpha channel; `detect` must load with `IMREAD_UNCHANGED` so the existing code path works. Pinned in Task 2.

---

### Task 1: Foundation — `Detection`, image resolution, downscale & box mapping

**Files:**
- Create: `src/detection.py`
- Create: `src/pipeline.py` (helpers only this task)
- Create: `tests/test_pipeline_helpers.py`

**Interfaces:**
- Produces:
  - `detection.Detection` — `NamedTuple` with `method: str`, `box: tuple[int, int, int, int]`, `score: float`.
  - `pipeline.resolve_image(name: str, root: Path = RESOURCES_DIR) -> Path` — recursive filename search; exact basename match preferred; raises `FileNotFoundError` with nearby names in the message if none; if several match, returns the first and prints which.
  - `pipeline.downscale(scene: np.ndarray, max_dim: int = 1200) -> tuple[np.ndarray, float]` — returns the (possibly) shrunk image and the factor `f` such that `original_coord = detected_coord / f`. If already within `max_dim`, returns the image unchanged with `f = 1.0`.
  - `pipeline.map_box(box, factor, bounds) -> tuple[int,int,int,int]` — divides box by `factor` and clips to `bounds = (W, H)` so it stays inside the image.
  - `pipeline.RESOURCES_DIR` — `Path(__file__).resolve().parent.parent / "resources"`.

- [ ] **Step 1: Install pytest into the venv**

Run: `.venv/bin/pip install pytest`
Expected: pytest installs successfully.

- [ ] **Step 2: Write failing tests** in `tests/test_pipeline_helpers.py`

```python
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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_pipeline_helpers.py -v`
Expected: FAIL (module `pipeline`/`detection` or functions not defined).

- [ ] **Step 4: Implement `src/detection.py`** — the `Detection` NamedTuple as specified in Interfaces.

- [ ] **Step 5: Implement the helpers in `src/pipeline.py`** — `RESOURCES_DIR`, `resolve_image`, `downscale`, `map_box` with the signatures above. `downscale` uses `cv2.resize` with `INTER_AREA`. `resolve_image` uses `Path.rglob`.

- [ ] **Step 6: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_pipeline_helpers.py -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add src/detection.py src/pipeline.py tests/test_pipeline_helpers.py
git commit -m "feat: pipeline foundation (Detection, image resolution, downscale)"
```

---

### Task 2: Detector adapters — `detect()` on each of the four modules

**Files:**
- Modify: `src/waldo_candidates.py` (add `detect`)
- Modify: `src/histogram.py` (add `detect`)
- Modify: `src/template_search.py` (add `detect`)
- Modify: `src/head_search.py` (add `detect`)
- Test: `tests/test_detectors.py`

**Interfaces:**
- Consumes: `detection.Detection` (Task 1).
- Produces, in each module, `detect(scene: np.ndarray) -> Detection | None`:
  - `waldo_candidates.detect` — calls existing `find_candidates(scene)`, returns the top `(score, x, y, w, h)` as `Detection("color", (x,y,w,h), score)`, or `None` if the list is empty.
  - `histogram.detect` — loads `DEFAULT_TEMPLATE` (`CroppedTemplate.png`) with `cv2.imread`, calls existing `find_candidates(scene, template)`, returns top as `Detection("histogram", ...)`, else `None`.
  - `template_search.detect` — loads `DEFAULT_TEMPLATE` (`fullbody.png`) with `cv2.IMREAD_UNCHANGED`, calls existing `candidates(scene, template)`, returns top as `Detection("fullbody", ...)`, else `None`.
  - `head_search.detect` — loads `DEFAULT_TEMPLATE` (`Waldo4Face.png`), calls existing `find_heads(scene, template, min_x=0)`, returns the raw head box as `Detection("head", (x,y,w,h), score)`, else `None`.

Each module's existing `main()` must be refactored to source its top pick(s) from the same ranking call `detect` uses (no duplicated selection logic).

- [ ] **Step 1: Write failing tests** in `tests/test_detectors.py`

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_detectors.py -v`
Expected: FAIL (`detect` not defined).

- [ ] **Step 3: Implement `detect` in each module** per the Interfaces block, refactoring each `main()` to use the same ranking call. Guard template detectors against an unreadable template file by raising a clear error (file is a committed resource, so this is a sanity guard, not a runtime path).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_detectors.py -v`
Expected: PASS

- [ ] **Step 5: Verify standalone scripts still run** (no regression to `main()`)

Run: `.venv/bin/python src/waldo_candidates.py --output /tmp/wc.png && .venv/bin/python src/histogram.py --output /tmp/h.png && .venv/bin/python src/template_search.py --output /tmp/t.png && .venv/bin/python src/head_search.py --output /tmp/hd.png`
Expected: four images written, no errors.

- [ ] **Step 6: Commit**

```bash
git add src/waldo_candidates.py src/histogram.py src/template_search.py src/head_search.py tests/test_detectors.py
git commit -m "feat: add detect() adapter to each detector"
```

---

### Task 3: Renderer — composite scene + zoomed-crop strip

**Files:**
- Modify: `src/pipeline.py` (add `render_result`)
- Test: `tests/test_render.py`

**Interfaces:**
- Consumes: `detection.Detection` (Task 1).
- Produces: `pipeline.render_result(scene: np.ndarray, detections: dict[str, Detection | None]) -> np.ndarray` — returns a BGR composite: the scene (scaled to a fixed display height, e.g. 720) with one labeled, color-coded box per present detection (boxes smaller than a minimum draw size are expanded around their center for visibility), and a vertical strip on the right with one fixed cell per method key — a padded zoomed crop around the pick captioned `method score`, or a "no detection" caption for a `None` value. Does not mutate `scene`.

- [ ] **Step 1: Write failing tests** in `tests/test_render.py`

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_render.py -v`
Expected: FAIL (`render_result` not defined).

- [ ] **Step 3: Implement `render_result`** per Interfaces. Layout math (display height, strip width, zoom padding, per-method colors, fonts) is the builder's choice; the crop must clip to image bounds (reuse the clipping idea from `map_box`) so tiny/edge boxes never produce an empty array.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_render.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline.py tests/test_render.py
git commit -m "feat: composite renderer for detector top picks"
```

---

### Task 4: CLI wiring — end-to-end `pipeline.py`

**Files:**
- Modify: `src/pipeline.py` (add `run` + `main`)
- Test: `tests/test_pipeline_e2e.py`

**Interfaces:**
- Consumes: all of the above.
- Produces:
  - `pipeline.run(name: str, output: Path | None = None) -> dict[str, Detection | None]` — resolves the image, downscales, runs the four `detect` adapters on the downscaled scene, maps each returned box back to original coordinates via `map_box`, renders with `render_result` on the original-resolution scene, and either saves to `output` or shows a `cv2` window. Returns the detections dict (keys `color`, `histogram`, `fullbody`, `head`) for testing. Prints a one-line per-method summary (`method: box score`, or `no detection`).
  - `pipeline.main()` — argparse: positional `name`, optional `--output PATH`; calls `run`.

- [ ] **Step 1: Write failing test** in `tests/test_pipeline_e2e.py`

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import pipeline

def test_run_writes_output_and_returns_detections(tmp_path):
    out = tmp_path / "result.png"
    dets = pipeline.run("Waldo_4.png", output=out)
    assert out.exists() and out.stat().st_size > 0
    assert set(dets.keys()) == {"color", "histogram", "fullbody", "head"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_pipeline_e2e.py -v`
Expected: FAIL (`run` not defined).

- [ ] **Step 3: Implement `run` and `main`** per Interfaces; `detect` runs on the downscaled scene, boxes map back with `map_box(box, factor, bounds=(W, H))`, render uses the original scene. Add the `if __name__ == "__main__": main()` guard.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_pipeline_e2e.py -v`
Expected: PASS

- [ ] **Step 5: Full suite + a real end-to-end run**

Run: `.venv/bin/pytest -v && .venv/bin/python src/pipeline.py Waldo_4.png --output /tmp/waldo_result.png`
Expected: all tests pass; `/tmp/waldo_result.png` written showing the scene with labeled boxes and the crop strip.

- [ ] **Step 6: Commit**

```bash
git add src/pipeline.py tests/test_pipeline_e2e.py
git commit -m "feat: end-to-end Waldo pipeline CLI"
```

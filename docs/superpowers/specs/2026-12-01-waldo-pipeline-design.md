# Waldo-Finding Pipeline — Design

## Intent and why

The project has four standalone OpenCV detectors for finding Waldo in puzzle
images, each a separate script with its own `main()`, hardcoded defaults, and
display code. Running them means launching four scripts by hand, each on its
own baked-in image.

This design adds a single terminal pipeline: the user types the name of an
image that lives under `resources/`, and the pipeline runs every detector on
that one image, then shows each detector's single best guess for where Waldo
is — the full scene with all four guesses boxed and labeled, plus a strip of
zoomed-in crops so the user can see each pick up close.

The spirit is exploratory ("try top pick and see how it goes"): the goal is to
compare how the methods perform on a chosen image, not to declare one
authoritative answer.

## Goals

- One entry point: `python src/pipeline.py <image-name>`.
- Resolve `<image-name>` by searching under `resources/` so the user can type
  just a filename (e.g. `Waldo_4.png`, `waldo.jpg`).
- Run all four detectors on the chosen scene.
- Each detector returns its single top pick: a bounding box and a score.
- Render one result view: the scene with all four top picks boxed and labeled
  by method name + score, alongside a vertical strip of zoomed crops (one per
  method).
- Keep each existing script runnable on its own.

## Non-goals

- No machine learning. OpenCV image-processing only.
- No fusion/voting into a single consensus location — each method speaks for
  itself (explicitly chosen).
- No hard "found / not found" gate in this version (see Constraints). Scores
  are shown so the user can judge confidence.
- No new detection techniques; this wires up what already exists.

## Anti-goals

- Don't break the standalone `main()` of any existing script.
- Don't duplicate the top-pick logic in two places — the pipeline and the
  script's own `main()` must call the same core function.

## Constraints

- The histogram and both template detectors always return ranked candidates,
  so their top pick is always defined. The color detector (`waldo_candidates.py`)
  has a hard gate and *can* return nothing on a non-Waldo image, so `detect` may
  return `None` for it — the renderer must handle a missing pick (see below).
  There is no reliable not-found signal without ML, so scores are shown and the
  user judges confidence; a confidence threshold is left as possible future work.
- Template detectors (`template_search.py`, `head_search.py`) are tuned to the
  extracted book pages and may score poorly on other images. That is accepted —
  the scores will show it.
- Python 3 with the existing `.venv` (OpenCV 5, numpy). Display via `cv2`
  windows, consistent with the current scripts.

## Approaches considered

- **A — Shared interface + driver (chosen).** Give each detector a common
  `detect(scene_bgr) -> Detection | None` core function returning its top pick
  (box, score). A new `src/pipeline.py` imports all four, runs them, and renders
  the combined view. Each script's `main()` is refactored to call its own
  `detect`. Clean, fast (one process, image loaded once), no duplicated top-pick
  logic.
- **B — Orchestrator shells out.** A driver runs each existing script as a
  subprocess with `--output` and collects saved images. Rejected: slow (four
  Python starts, image reloaded four times) and the top-pick logic stays trapped
  inside each `main()`, violating the no-duplication anti-goal.

## The how, as decided

- **New file:** `src/pipeline.py`.
- **Shared contract:** a small `Detection` record — method name, box
  `(x, y, w, h)` in original-scene pixels, score (float, higher = better). Each
  detector module exposes a function that takes a BGR scene and returns its
  single best `Detection` (or `None` if it genuinely produces nothing, as the
  color detector can). The box is the detector's *true* matched region — in
  particular `head_search` returns its raw head box, not the enlarged display
  box its `main()` draws. Making small boxes visible and giving the crop context
  is a render concern (below), not baked into the box.
- **Detectors wired in:** color (`waldo_candidates`), histogram (`histogram`),
  full-body template (`template_search`), head template (`head_search`).
  Template modules keep their default template files as module constants.
- **Image resolution:** recursive filename search under `resources/`. Exact
  filename match preferred; if none, error listing nearby names. If multiple
  match, use the first and print which one.
- **Performance:** before running detectors, downscale the scene so its largest
  dimension is at most ~1200 px, remember the scale factor, and map every
  returned box back to original-scene coordinates for display. Keeps the
  brute-force sliding-window detectors interactive on large images; a tunable
  starting point.
- **Rendering:** a single composite image — scene (scaled to fit) on the left
  with a color-coded, labeled box per method that returned a pick; small boxes
  are expanded to a minimum draw size so they stay visible. A vertical strip on
  the right holds one cell per method: a *padded* zoomed crop around its top
  pick captioned by method + score, or a "no detection" placeholder for a method
  that returned `None`. Shown in one `cv2` window; `--output <path>` saves it to
  a file instead.

## Left to the builder

- Exact composite layout math (crop zoom factor, strip width, font sizes,
  per-method colors).
- How each detector's existing ranking is factored so `main()` and the pipeline
  share it (helper vs. `detect` calling into existing code).
- Score normalization for display only — scores from different methods are on
  different scales and are shown as-is, labeled by method; no cross-method
  comparison is implied.
- `head_search`'s `min_x` sidebar crop currently defaults to 670 (specific to
  one page). In the pipeline it should default to 0 so arbitrary images aren't
  cropped; builder to confirm wiring.

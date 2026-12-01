import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import pipeline

def test_run_writes_output_and_returns_detections(tmp_path):
    out = tmp_path / "result.png"
    dets = pipeline.run("Waldo_4.png", output=out)
    assert out.exists() and out.stat().st_size > 0
    assert set(dets.keys()) == {"color", "histogram", "fullbody", "head"}

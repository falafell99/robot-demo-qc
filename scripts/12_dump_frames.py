"""Save a 4-frame strip (ext1 camera) per episode for manual error analysis."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA
from qc.frames import sample_frames, grid
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for u in sys.argv[2:]:
    v = f"{DATA}/droid_eps/{u}/ext1.mp4"
    if os.path.exists(v):
        grid(sample_frames(v, 4, size=(400, 225)), cols=4).save(f"{out}/{u}.jpg", quality=80)

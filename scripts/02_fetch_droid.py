"""Download trajectory.h5 + ext1 and wrist MP4 for each sampled DROID episode."""
import os, sys, subprocess, argparse
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA, DROID_GCS

ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--no_video", action="store_true")
a = ap.parse_args()
df = pd.read_csv(a.csv)

def fetch(r):
    d = os.path.join(DATA, "droid_eps", r.uuid); os.makedirs(d, exist_ok=True)
    base = f"{DROID_GCS}/{r.lab}"
    todo = [(f"{base}/{r.rel_dir}/trajectory.h5", "trajectory.h5")]
    if not a.no_video:
        todo += [(f"{base}/{r.ext1_mp4}", "ext1.mp4"), (f"{base}/{r.wrist_mp4}", "wrist.mp4")]
    for src, name in todo:
        dst = os.path.join(d, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 0: continue
        p = subprocess.run(["gsutil", "-q", "cp", src, dst], capture_output=True, text=True)
        if p.returncode: return f"FAIL {r.uuid} {name}: {p.stderr[-200:]}"
    return "ok"

with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(fetch, [r for _, r in df.iterrows()]))
bad = [x for x in res if x != "ok"]
print("done", len(res) - len(bad), "failed", len(bad)); print("\n".join(bad[:10]))

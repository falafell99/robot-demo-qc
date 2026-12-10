"""Run the VLM judge on sampled episodes. Resumable: appends to results/vlm_<tag>.csv and saves embeddings."""
import os, sys, argparse, time, zlib
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA, RESULTS
from qc.frames import sample_frames, grid
from qc.vlm import Judge, PROMPT, PROMPT_FAILMODE
ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("tag")
ap.add_argument("--instr_col", default="task"); ap.add_argument("--n_frames", type=int, default=4)
ap.add_argument("--cam", default="ext1"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--grid", action="store_true", help="tile frames 4 per image")
ap.add_argument("--prompt", default="default", choices=["default", "failmode"])
a = ap.parse_args()
df = pd.read_csv(a.csv)
if a.limit: df = df.head(a.limit)
out = f"{RESULTS}/vlm_{a.tag}.csv"; embdir = f"{DATA}/emb_{a.tag}"; os.makedirs(embdir, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)
done = set(pd.read_csv(out).key) if os.path.exists(out) else set()
J = Judge()
for _, r in df.iterrows():
    key = f"{r.uuid}|{r[a.instr_col]}"
    if key in done: continue
    vid = os.path.join(DATA, "droid_eps", r.uuid, f"{a.cam}.mp4")
    if not os.path.exists(vid): continue
    t0 = time.time(); frames = sample_frames(vid, a.n_frames)
    if a.grid: frames = [grid(frames[i:i + 4]) for i in range(0, len(frames), 4)]
    p, mass, lat, emb, ntok = J.score(frames, r[a.instr_col], PROMPT_FAILMODE if a.prompt == "failmode" else PROMPT)
    np.save(f"{embdir}/{r.uuid}__{zlib.crc32(str(r[a.instr_col]).encode())}.npy", emb.astype(np.float16))
    row = pd.DataFrame([dict(key=key, uuid=r.uuid, instruction=r[a.instr_col], p_yes=p, yes_no_mass=mass,
                             model_sec=lat, total_sec=time.time() - t0, n_tokens=ntok)])
    row.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
print("done", out)

"""VLM judge on UCSD pick-and-place (transfer set). Uses the 4 stored frames per episode."""
import os, sys, argparse, zlib
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA, RESULTS
from qc.vlm import Judge
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--n", type=int, default=300)
ap.add_argument("--instr_col", default="task"); ap.add_argument("--csv", default=f"{DATA}/ucsd_episodes.csv")
a = ap.parse_args()
df = pd.read_csv(a.csv)
if "split_sample" not in df:  # balanced sample, human-labelled episodes always included
    hum = df[df.labeled_by == "human"]
    rest = df[df.labeled_by != "human"]
    k = (a.n - len(hum)) // 2
    df = pd.concat([hum, rest[rest.good == 1].sample(k, random_state=0), rest[rest.good == 0].sample(k, random_state=0)])
out = f"{RESULTS}/vlm_{a.tag}.csv"; embdir = f"{DATA}/emb_{a.tag}"; os.makedirs(embdir, exist_ok=True)
done = set(pd.read_csv(out).key) if os.path.exists(out) else set()
J = Judge()
for _, r in df.iterrows():
    key = f"{r.uuid}|{r[a.instr_col]}"
    if key in done: continue
    frames = [Image.open(f"{DATA}/ucsd_frames/{r.uuid}_{k}.png") for k in range(4)]
    p, mass, lat, emb, ntok = J.score(frames, r[a.instr_col])
    np.save(f"{embdir}/{r.uuid}__{zlib.crc32(str(r[a.instr_col]).encode())}.npy", emb.astype(np.float16))
    pd.DataFrame([dict(key=key, uuid=r.uuid, instruction=r[a.instr_col], good=r.good, p_yes=p, yes_no_mass=mass,
                       model_sec=lat, n_tokens=ntok)]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
print("done", out)

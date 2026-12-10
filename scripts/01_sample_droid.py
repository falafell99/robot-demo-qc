"""Build a matched success/failure sample of DROID episodes.
For each sampled failure, pick a success from the same lab and the same task string
(falling back to same task string, then same lab). Writes data/droid_sample_<N>.csv."""
import json, glob, os, sys, random, argparse
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA, is_contact_rich

ap = argparse.ArgumentParser(); ap.add_argument("--n_per_class", type=int, default=200)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--exclude", default="")
a = ap.parse_args()
rng = random.Random(a.seed)

def load(d, label):
    rows = []
    for p in glob.glob(os.path.join(DATA, "droid_meta", d, "*.json")):
        m = json.load(open(p))
        folder_fail = m["hdf5_path"].startswith("failure/")
        if folder_fail != (not m["success"]):
            continue  # 12 contradictory episodes: drop
        rows.append(dict(uuid=m["uuid"], lab=m["lab"], user_id=m["user_id"], scene_id=m["scene_id"],
                         task=m["current_task"].strip(), length=m["trajectory_length"], good=label,
                         rel_dir=os.path.dirname(m["hdf5_path"]), ext1_mp4=m["ext1_mp4_path"],
                         wrist_mp4=m["wrist_mp4_path"]))
    return pd.DataFrame(rows)

F = load("fail_json", 0); S = load("succ_json_v2", 1)
F = F[F.lab.isin(S.lab.unique())]
F = F[~F.task.str.lower().str.contains("anything you like")]
excl = set(pd.read_csv(a.exclude).uuid) if a.exclude else set()
F = F[~F.uuid.isin(excl)]; S = S[~S.uuid.isin(excl)]
fails = F.sample(frac=1, random_state=a.seed)
used, pairs = set(), []
for _, f in fails.iterrows():
    for cond in [(S.lab == f.lab) & (S.task == f.task), (S.lab == f.lab)]:  # strict same-lab matching (v2)
        cand = S[cond & ~S.uuid.isin(used)]
        if len(cand):
            s = cand.sample(1, random_state=rng.randrange(10**9)).iloc[0]
            used.add(s.uuid); pairs.append((f, s)); break
    if len(pairs) >= a.n_per_class: break
df = pd.DataFrame([r for p in pairs for r in p])
df["contact_rich"] = df.task.map(is_contact_rich)
df["lab"] = df["lab"].astype(str)
out = os.path.join(DATA, f"droidv2_sample_{a.n_per_class}.csv")
df.to_csv(out, index=False)
print(out, len(df), df.good.value_counts().to_dict(), "contact_rich:", df.contact_rich.mean().round(3))
print("same-task matches:", sum(p[0].task == p[1].task for p in pairs), "/", len(pairs))

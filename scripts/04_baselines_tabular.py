"""Trivial + proprio baselines on a DROID sample. Out-of-fold (5-fold, grouped by scene)."""
import os, sys, json, time, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import metrics, far_at_recall, RESULTS
from qc.proprio import GROUPS
from qc.cv import oof_scores
ap = argparse.ArgumentParser(); ap.add_argument("sample"); ap.add_argument("feats"); ap.add_argument("tag")
a = ap.parse_args()
S = pd.read_csv(a.sample).drop(columns=["length"])
df = S.merge(pd.read_csv(a.feats), on="uuid")
y = df.good.values; g = df.scene_id.values
fcols = [c for c in df.columns if c not in S.columns]
sets = {
  "always_accept": None,
  "length (logreg)": ("logreg", GROUPS["length"]),
  "motion stats (logreg)": ("logreg", GROUPS["motion"]),
  "proprio+gripper (GBM)": ("gbm", [c for c in fcols if not c.startswith("tau")]),
  "proprio+gripper+torque (GBM)": ("gbm", fcols),
}
rows, scores = [], {}
for name, spec in sets.items():
    t0 = time.time()
    s = np.ones(len(y)) if spec is None else oof_scores(df[spec[1]].values, y, g, spec[0])
    lat = (time.time() - t0) / len(y)
    scores[name] = s
    for sub, mask in [("all", np.ones(len(y), bool)), ("contact_rich", df.contact_rich.values), ("other", ~df.contact_rich.values)]:
        m = metrics(y[mask], s[mask]); m.update(method=name, subset=sub,
             FAR_at_80pct_good_kept=far_at_recall(y[mask], s[mask]) if spec else 1.0,
             sec_per_episode_cv=lat); rows.append(m)
res = pd.DataFrame(rows)
os.makedirs(RESULTS, exist_ok=True)
res.to_csv(f"{RESULTS}/m2_tabular_{a.tag}.csv", index=False)
pd.DataFrame({"uuid": df.uuid, "good": y, **scores}).to_csv(f"{RESULTS}/scores_tabular_{a.tag}.csv", index=False)
pd.set_option("display.width", 200)
print(res[["method","subset","n","bal_acc","AUC","FAR","FAR_at_80pct_good_kept"]].round(3).to_string(index=False))

"""Shortcut / confound checks for the proprio classifier on the 3,000-episode DROID sample."""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA, RESULTS, metrics, SAMPLE, FEATS
from qc.cv import oof_scores, make_model
from qc.proprio import droid_features
S = pd.read_csv(SAMPLE).drop(columns=["length"])
F = pd.read_csv(FEATS); F = F[[c for c in F.columns if not c.startswith("c_")]]; d = S.merge(F, on="uuid").reset_index(drop=True)
fc = [c for c in F.columns if c != "uuid"]; y = d.good.values
rows = []
def rec(name, s, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    r = metrics(y[m], s[m]); r["check"] = name; rows.append(r); print(f"{name:60s} AUC={r['AUC']:.3f} bal_acc={r['bal_acc']:.3f} n={r['n']}")
base = oof_scores(d[fc].values, y, d.scene_id.values); rec("A. grouped by scene (main)", base)
rec("B. grouped by operator (user_id)", oof_scores(d[fc].values, y, d.user_id.values))
# C. leave-one-lab-out
s = np.zeros(len(y))
for tr, te in LeaveOneGroupOut().split(d, y, d.lab):
    s[te] = make_model("gbm").fit(d[fc].values[tr], y[tr]).predict_proba(d[fc].values[te])[:, 1]
rec("C. leave-one-lab-out", s)
for lab in sorted(d.lab.unique()):
    m = (d.lab == lab).values
    if len(set(y[m])) > 1 and m.sum() >= 60: print(f"     lab {lab:9s} n={m.sum():4d} AUC={roc_auc_score(y[m], s[m]):.3f}")
# D. within length quintiles (removes length as an explanation)
q = pd.qcut(d.length, 5, labels=False).values
aucs = [roc_auc_score(y[q == k], base[q == k]) for k in range(5)]
print("D. AUC within each length quintile:", np.round(aucs, 3)); rows.append(dict(check="D. mean AUC within length quintiles", AUC=float(np.mean(aucs))))
# E. only the first half / first quarter of each episode
for frac in [0.5, 0.25]:
    Fh = pd.DataFrame([droid_features(f"{DATA}/droid_eps/{u}/trajectory.h5", frac) for u in d.uuid])
    rec(f"E. features from first {int(frac*100)}% of each episode only", oof_scores(Fh[fc].values, y, d.scene_id.values))
# F. feature importance proxy: drop end-of-episode features
end_feats = [c for c in fc if c in ("grip_final", "grip_closed_at_end", "speed_q3", "tau_ext_last20_mean", "net_disp", "start_end_ratio")]
rec("F. without end-state features " + str(end_feats), oof_scores(d[[c for c in fc if c not in end_feats]].values, y, d.scene_id.values))
pd.DataFrame(rows).to_csv(f"{RESULTS}/m3_robustness_proprio.csv", index=False)

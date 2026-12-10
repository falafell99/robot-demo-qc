"""Bootstrap 95% CIs (resampling episodes) for M4 off-instruction AUCs; appends to results/auc_bootstrap_ci.csv rows tagged M4."""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = os.path.join(os.path.dirname(__file__), "..", "results")
s = pd.read_csv(f"{R}/m4_offinstr_scores.csv")
rng = np.random.default_rng(0)
rows = []
for kind in ["swap", "flip"]:
    d = s[s.variant.isin(["correct", kind])]
    d = d[d.uuid.isin(s[s.variant == kind].uuid)]
    eps = d.uuid.unique()
    auc = lambda x: roc_auc_score(x.matches, x.p_yes)
    by = {u: g for u, g in d.groupby("uuid")}
    boots = []
    for _ in range(2000):
        b = pd.concat([by[u] for u in rng.choice(eps, len(eps))])
        if b.matches.nunique() == 2: boots.append(auc(b))
    rows.append(dict(dataset="DROID offinstr", method="VLM zero-shot (Gemma-4-E2B, 4 frames)", subset=f"correct vs {kind}",
                     n=len(eps), AUC=auc(d), lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5)))
out = pd.DataFrame(rows); print(out.round(3).to_string())
out.to_csv(f"{R}/m4_offinstr_ci.csv", index=False)
print("correct-instruction p_yes median", s[s.variant=="correct"].p_yes.median(), "share >0.5", (s[s.variant=="correct"].p_yes>0.5).mean())

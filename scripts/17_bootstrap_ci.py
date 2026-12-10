"""95% bootstrap CIs (1,000 resamples of episodes) for AUC of the main methods."""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import RESULTS, SAMPLE
rng = np.random.default_rng(0); rows = []
def ci(name, y, s, subset):
    y = np.asarray(y); s = np.asarray(s, float); m = ~np.isnan(s); y, s = y[m], s[m]; b = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) > 1: b.append(roc_auc_score(y[i], s[i]))
    rows.append(dict(dataset=name.split("|")[0], method=name.split("|")[1], subset=subset, n=len(y),
                     AUC=roc_auc_score(y, s), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
P = pd.read_csv(f"{RESULTS}/m3_scores_pilotv2.csv")
v8 = f"{RESULTS}/vlm_pilotv2_grid8.csv"
if os.path.exists(v8): P = P.merge(pd.read_csv(v8)[["uuid", "p_yes"]].rename(columns={"p_yes": "VLM zero-shot 8f"}), on="uuid", how="left")
for c in ["proprio+gripper+torque (GBM)", "VLM zero-shot (Gemma-4-E2B, 4 frames)", "VLM zero-shot 8f", "VLM embedding probe (logreg)", "Fusion: proprio+torque+VLM (GBM stack)"]:
    if c in P:
        for sub, m in [("all", np.ones(len(P), bool)), ("contact-rich", P.contact_rich.values.astype(bool)), ("other", ~P.contact_rich.values.astype(bool))]:
            ci(f"DROID pilot|{c}", P.good[m], P[c][m], sub)
S = pd.read_csv(f"{RESULTS}/scores_tabular_v2_3000.csv").merge(pd.read_csv(SAMPLE)[["uuid", "contact_rich"]], on="uuid")
for c in ["proprio+gripper+torque (GBM)", "motion stats (logreg)", "length (logreg)"]:
    for sub, m in [("all", np.ones(len(S), bool)), ("contact-rich", S.contact_rich.values.astype(bool)), ("other", ~S.contact_rich.values.astype(bool))]:
        ci(f"DROID 3000|{c}", S.good[m], S[c][m], sub)
r = pd.DataFrame(rows); r.to_csv(f"{RESULTS}/auc_bootstrap_ci.csv", index=False)
print(r.round(3).to_string(index=False))

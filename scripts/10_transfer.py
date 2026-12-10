"""Transfer DROID -> UCSD pick-and-place. Models trained on DROID only, applied to UCSD unchanged
(features z-scored within each dataset, which uses unlabeled UCSD statistics)."""
import os, sys, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA, RESULTS, metrics, far_at_recall, SAMPLE, PILOT, FEATS
from qc.cv import make_model, oof_scores
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def z(X):
    X = np.asarray(X, float); X = (X - np.nanmean(X, 0)) / (np.nanstd(X, 0) + 1e-9); return np.nan_to_num(X)
D = pd.read_csv(SAMPLE).drop(columns=["length"]).merge(pd.read_csv(FEATS), on="uuid")
U = pd.read_csv(f"{DATA}/ucsd_episodes.csv")
ccols = [c for c in U.columns if c.startswith("c_")]
rows = []
def add(name, y, s, subset, note=""):
    m = metrics(y, s); m.update(method=name, subset=subset, note=note, **{"FAR@80%good": far_at_recall(y, s)}); rows.append(m)
subsets = {"all (1,355)": np.ones(len(U), bool), "human-labelled (50)": (U.labeled_by == "human").values,
           "no 'noisy' disclaimer": (U.disclaimer == "none").values}
# 1) proprio (robot-agnostic) GBM trained on DROID
gb = make_model("gbm").fit(z(D[ccols]), D.good)
s = gb.predict_proba(z(U[ccols]))[:, 1]
for k, m in subsets.items(): add("common proprio GBM, trained on DROID", U.good.values[m], s[m], k)
# in-domain reference (UCSD 5-fold CV, NOT transfer)
s_in = oof_scores(U[ccols].values, U.good.values, np.arange(len(U)), "gbm")
for k, m in subsets.items(): add("common proprio GBM, trained on UCSD (in-domain CV, reference)", U.good.values[m], s_in[m], k)
# 2) VLM zero-shot and DROID-trained VLM probe on UCSD sample
vp = f"{RESULTS}/vlm_ucsd300.csv"
if os.path.exists(vp):
    V = pd.read_csv(vp).merge(U[["uuid", "labeled_by", "disclaimer"] + ccols], on="uuid")
    sub = {"VLM sample (all)": np.ones(len(V), bool), "VLM sample human-labelled": (V.labeled_by == "human").values}
    for k, m in sub.items(): add("VLM zero-shot (Gemma-4-E2B)", V.good.values[m], V.p_yes.values[m], k, "threshold 0.5")
    tag = sys.argv[1] if len(sys.argv) > 1 else "pilot400"
    P = pd.read_csv(PILOT)[["uuid", "good"]]
    P = P[[len(glob.glob(f"{DATA}/emb_{tag}/{u}__*.npy")) > 0 for u in P.uuid]]
    Zd = np.stack([np.load(glob.glob(f"{DATA}/emb_{tag}/{u}__*.npy")[0]).astype(np.float32) for u in P.uuid])
    Zu = np.stack([np.load(glob.glob(f"{DATA}/emb_ucsd300/{u}__*.npy")[0]).astype(np.float32) for u in V.uuid])
    pr = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000)).fit(z(Zd), P.good)
    s = pr.predict_proba(z(Zu))[:, 1]
    for k, m in sub.items(): add("VLM embedding probe, trained on DROID", V.good.values[m], s[m], k)
res = pd.DataFrame(rows); res.to_csv(f"{RESULTS}/m3_transfer.csv", index=False)
pd.set_option("display.width", 250)
print(res[["method", "subset", "n", "bal_acc", "FAR", "AUC", "FAR@80%good"]].round(3).to_string(index=False))

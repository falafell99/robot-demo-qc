"""Milestones 2-3 on the 400-episode pilot: compare trivial, proprio, VLM zero-shot, VLM probe and fusion.
All learned models are evaluated out-of-fold (5 folds grouped by scene). Writes results/m3_main.csv."""
import os, sys, glob, json
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA, RESULTS, metrics, far_at_recall, PILOT, FEATS
from qc.proprio import GROUPS
from qc.cv import oof_scores, make_model
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

tag = sys.argv[1] if len(sys.argv) > 1 else "pilot400"
S = pd.read_csv(PILOT).drop(columns=["length"])
F = pd.read_csv(FEATS); F = F[[c for c in F.columns if not c.startswith("c_")]]
V = pd.read_csv(f"{RESULTS}/vlm_{tag}.csv")[["uuid", "p_yes", "model_sec", "total_sec"]]
df = S.merge(F, on="uuid").merge(V, on="uuid", how="left")
V8 = f"{RESULTS}/vlm_{tag}_grid8.csv"
if os.path.exists(V8):
    df = df.merge(pd.read_csv(V8)[["uuid", "p_yes", "total_sec"]].rename(columns={"p_yes": "p_yes8", "total_sec": "sec8"}), on="uuid", how="left")
df["has_video"] = df.p_yes.notna()
print("episodes", len(df), "with VLM score", int(df.has_video.sum()))
d = df[df.has_video].reset_index(drop=True)          # main comparison: episodes with video
y = d.good.values; g = d.scene_id.values
emb = np.stack([np.load(glob.glob(f"{DATA}/emb_{tag}/{u}__*.npy")[0]).astype(np.float32) for u in d.uuid])
fcols = [c for c in F.columns if c != "uuid"]

def probe_oof(Z, y, g, C=0.05):
    oof = np.zeros(len(y)); cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    for tr, te in cv.split(Z, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(Z[tr], y[tr]); oof[te] = m.predict_proba(Z[te])[:, 1]
    return oof

def stack_oof(blocks, y, g):
    """Fusion: inside each fold, fit the VLM-embedding probe on train only, then GBM on [proprio, torque, p_yes, probe]."""
    X_tab, Z, pz = blocks
    oof = np.zeros(len(y)); cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    for tr, te in cv.split(X_tab, y, g):
        # inner OOF probe score for training rows (avoid leaking train labels into the stacker)
        inner = np.zeros(len(tr)); icv = StratifiedGroupKFold(4, shuffle=True, random_state=1)
        for itr, ite in icv.split(Z[tr], y[tr], g[tr]):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000)).fit(Z[tr][itr], y[tr][itr])
            inner[ite] = m.predict_proba(Z[tr][ite])[:, 1]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000)).fit(Z[tr], y[tr])
        te_probe = m.predict_proba(Z[te])[:, 1]
        Xtr = np.column_stack([X_tab[tr], pz[tr], inner]); Xte = np.column_stack([X_tab[te], pz[te], te_probe])
        gb = make_model("gbm").fit(Xtr, y[tr]); oof[te] = gb.predict_proba(Xte)[:, 1]
    return oof

prop_cols = [c for c in fcols if not c.startswith("tau")]
scores = {
    "always accept": np.ones(len(y)),
    "episode length (logreg)": oof_scores(d[GROUPS["length"]].values, y, g, "logreg"),
    "motion stats (logreg)": oof_scores(d[GROUPS["motion"]].values, y, g, "logreg"),
    "proprio+gripper (GBM)": oof_scores(d[prop_cols].values, y, g, "gbm"),
    "proprio+gripper+torque (GBM)": oof_scores(d[fcols].values, y, g, "gbm"),
    "VLM zero-shot (Gemma-4-E2B, 4 frames)": d.p_yes.values,
    "VLM embedding probe (logreg)": probe_oof(emb, y, g),
    **({"VLM zero-shot (8 frames, failure-mode prompt)": d.p_yes8.values} if "p_yes8" in d else {}),
    "Fusion: proprio+torque+VLM (GBM stack)": stack_oof((d[fcols].values, emb, d.p_yes.values[:, None]), y, g),
}
# zero-shot VLM threshold: it is very 'No'-biased, so also report a threshold calibrated by CV (median of goods in train)
cost = {"always accept": 0, "episode length (logreg)": 0, "motion stats (logreg)": 0,
        "proprio+gripper (GBM)": 0, "proprio+gripper+torque (GBM)": 0}
vlm_sec = d.total_sec.mean()
rows = []
for name, s in scores.items():
    thr = 0.5
    if name.startswith("VLM zero-shot"):
        # threshold chosen out-of-fold: for each fold, the threshold maximising balanced accuracy on the other folds
        from sklearn.metrics import balanced_accuracy_score
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=0); acc = np.zeros(len(y))
        for tr, te in cv.split(s[:, None], y, g):
            cands = np.unique(s[tr]); best = max(cands, key=lambda t: balanced_accuracy_score(y[tr], s[tr] >= t))
            acc[te] = (s[te] >= best).astype(float)
        s_thr = np.where(acc > 0, 0.75, 0.25)  # binarised decisions; AUC still from raw s below
    for sub, mask in [("all", np.ones(len(y), bool)), ("contact-rich", d.contact_rich.values.astype(bool)), ("other", ~d.contact_rich.values.astype(bool))]:
        if name.startswith("VLM zero-shot"):
            m = metrics(y[mask], s_thr[mask]); m["AUC"] = metrics(y[mask], s[mask])["AUC"]
        else:
            m = metrics(y[mask], s[mask], thr)
        m["FAR@80%good"] = far_at_recall(y[mask], s[mask]) if name != "always accept" else 1.0
        uses_vlm = "VLM" in name or "Fusion" in name
        m["sec/episode (CPU)"] = (round(d.sec8.mean(), 1) if "8 frames" in name else round(vlm_sec, 1)) if uses_vlm else 0.01
        m["API $/episode"] = 0.0
        m.update(method=name, subset=sub); rows.append(m)
res = pd.DataFrame(rows)[["method", "subset", "n", "n_bad", "bal_acc", "FAR", "false_reject_rate", "AUC", "FAR@80%good", "sec/episode (CPU)", "API $/episode"]]
res.to_csv(f"{RESULTS}/m3_main_{tag}.csv", index=False)
pd.DataFrame({"uuid": d.uuid, "good": y, "contact_rich": d.contact_rich, "task": d.task, "lab": d.lab, **scores}).to_csv(f"{RESULTS}/m3_scores_{tag}.csv", index=False)
pd.set_option("display.width", 250); print(res.round(3).to_string(index=False))

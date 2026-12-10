"""Figures for the report (static PNG, matplotlib). Palette: fixed categorical order from the dataviz reference."""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA, RESULTS, SAMPLE, FEATS
from qc.cv import oof_scores
from qc.proprio import droid_features
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "legend.frameon": False})
OUT = f"{RESULTS}/figures"; os.makedirs(OUT, exist_ok=True)

# 1. ROC on the 390-episode pilot
s = pd.read_csv(f"{RESULTS}/m3_scores_pilotv2.csv")
methods = [("proprio+gripper+torque (GBM)", "Proprio+gripper+torque GBM"), ("Fusion: proprio+torque+VLM (GBM stack)", "Fusion (proprio+VLM)"),
           ("motion stats (logreg)", "Motion stats"), ("episode length (logreg)", "Episode length"),
           ("VLM zero-shot (Gemma-4-E2B, 4 frames)", "VLM zero-shot")]
g8 = f"{RESULTS}/vlm_pilotv2_grid8.csv"
if os.path.exists(g8):
    v8 = pd.read_csv(g8)[["uuid", "p_yes"]].rename(columns={"p_yes": "vlm8"}); s = s.merge(v8, on="uuid", how="left")
    methods.append(("vlm8", "VLM zero-shot, 8 frames + failure prompt"))
fig, ax = plt.subplots(figsize=(5.2, 4.4))
for i, (col, lab) in enumerate(methods):
    m = s[col].notna(); fpr, tpr, _ = roc_curve(s.good[m], s[col][m])
    from sklearn.metrics import roc_auc_score
    ax.plot(fpr, tpr, color=C[i], lw=2, label=f"{lab} (AUC {roc_auc_score(s.good[m], s[col][m]):.2f})")
ax.plot([0, 1], [0, 1], color=TXT2, lw=1, ls="--")
ax.set_xlabel("False-accept rate (bad demos passed)"); ax.set_ylabel("Good demos accepted")
ax.set_title(f"DROID pilot, n={len(s)} episodes", color=TXT, fontsize=10, loc="left")
ax.legend(fontsize=7.5, loc="lower right"); fig.tight_layout(); fig.savefig(f"{OUT}/fig1_roc_pilot.png", dpi=180); plt.close(fig)

# 2. How much of the episode does the proprio checker need? (3,000 episodes)
S = pd.read_csv(SAMPLE).drop(columns=["length"]); F = pd.read_csv(FEATS); F = F[[c for c in F.columns if not c.startswith("c_")]]
d = S.merge(F, on="uuid").reset_index(drop=True); fc = [c for c in F.columns if c != "uuid"]
from sklearn.metrics import roc_auc_score
fracs = [0.1, 0.25, 0.5, 0.75, 1.0]; aucs = []
for fr in fracs:
    X = d[fc].values if fr == 1.0 else pd.DataFrame([droid_features(f"{DATA}/droid_eps/{u}/trajectory.h5", fr) for u in d.uuid])[fc].values
    aucs.append(roc_auc_score(d.good, oof_scores(X, d.good.values, d.scene_id.values)))
pd.DataFrame({"fraction_observed": fracs, "AUC": aucs}).to_csv(f"{RESULTS}/m3_truncation_curve.csv", index=False)
fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.plot([f * 100 for f in fracs], aucs, color=C[0], lw=2, marker="o", ms=6)
for f, a in zip(fracs, aucs): ax.annotate(f"{a:.2f}", (f * 100, a), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=TXT)
ax.set_xlabel("% of episode observed (from the start)"); ax.set_ylabel("AUC (proprio GBM)"); ax.set_ylim(0.5, 0.92)
ax.set_title("Most failure signal is late in the episode", color=TXT, fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_truncation.png", dpi=180); plt.close(fig)

# 3. Operating curve: FAR vs share of good demos kept (proprio, 3,000 eps)
sc = pd.read_csv(f"{RESULTS}/scores_tabular_v2_3000.csv"); col = "proprio+gripper+torque (GBM)"
keep = np.linspace(0.3, 1.0, 50); far = []
for k in keep:
    thr = np.quantile(sc[col][sc.good == 1], 1 - k); far.append((sc[col][sc.good == 0] >= thr).mean())
fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.plot(keep * 100, np.array(far) * 100, color=C[0], lw=2)
for k in [0.5, 0.8, 0.95]:
    thr = np.quantile(sc[col][sc.good == 1], 1 - k); f = (sc[col][sc.good == 0] >= thr).mean() * 100
    ax.plot(k * 100, f, "o", color=C[0], ms=7, mec="white", mew=2); ax.annotate(f"{f:.0f}%", (k * 100, f), xytext=(-24, 6), textcoords="offset points", fontsize=8, color=TXT)
ax.set_xlabel("% of good demos kept"); ax.set_ylabel("% of bad demos passed (FAR)")
ax.set_title("Price of a low false-accept rate (n=2,998)", color=TXT, fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_operating_curve.png", dpi=180); plt.close(fig)

# 4. M4 off-instruction score distributions
p = f"{RESULTS}/m4_offinstr_scores.csv"
if os.path.exists(p):
    o = pd.read_csv(p); fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for i, (v, lab) in enumerate([("correct", "own instruction"), ("swap", "other episode's instruction"), ("flip", "minimally edited instruction")]):
        x = np.log10(o[o.variant == v].p_yes.clip(1e-6, 1))
        ax.hist(x, bins=30, histtype="step", lw=2, color=C[i], label=f"{lab} (n={len(x)})")
    ax.set_xlabel("log10 P(Yes) from VLM judge"); ax.set_ylabel("episodes")
    ax.set_title("VLM P(Yes) by instruction type", color=TXT, fontsize=10, loc="left"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_offinstr.png", dpi=180); plt.close(fig)
print("figures in", OUT)

"""M4: does the VLM judge notice when the instruction does not match the episode?
Positive class = instruction matches (correct). We report AUC correct-vs-wrong, the paired win rate
(P(correct) > P(wrong) on the same episode), and the false-accept rate of wrong instructions when the
threshold accepts 80% of correct pairings."""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA, RESULTS
S = pd.read_csv(f"{DATA}/offinstr_set.csv")
V = pd.read_csv(f"{RESULTS}/vlm_offinstr.csv")[["uuid", "instruction", "p_yes", "total_sec"]]
d = S.merge(V, on=["uuid", "instruction"])
print("scored pairings:", len(d), d.variant.value_counts().to_dict())
corr = d[d.variant == "correct"].set_index("uuid").p_yes
thr = np.quantile(corr.values, 0.2)
def kind(e):
    if not isinstance(e, str) or "->" not in e: return "other"
    a = e.split("->")[0]
    if a in ("left", "right", "up", "down", "forward", "backward", "front"): return "direction"
    if a in ("open", "close", "turn on", "turn off", "fold", "unfold", "pick up", "remove"): return "action verb"
    if a in ("red", "blue", "green", "yellow", "black", "white"): return "colour"
    return "spatial relation (in/on -> next to)"
d["edit_kind"] = np.where(d.variant == "flip", d.edit.map(kind), "")
rows = []
def add(name, wrong):
    w = wrong.set_index("uuid").p_yes; common = w.index.intersection(corr.index)
    y = np.r_[np.ones(len(common)), np.zeros(len(common))]; s = np.r_[corr[common].values, w[common].values]
    rows.append(dict(test=name, n_episodes=len(common), AUC=roc_auc_score(y, s),
                     paired_win_rate=float((corr[common].values > w[common].values).mean()),
                     FAR_wrong_at_80pct_correct_kept=float((w[common].values >= thr).mean())))
add("swap: instruction from another episode, same lab", d[d.variant == "swap"])
add("flip: minimal edit (all)", d[d.variant == "flip"])
for k in sorted(d.edit_kind.unique()):
    if k: add(f"flip: {k}", d[(d.variant == "flip") & (d.edit_kind == k)])
for cr in [True, False]:
    add(f"swap, {'contact-rich' if cr else 'other'} tasks", d[(d.variant == "swap") & (d.contact_rich == cr)])
res = pd.DataFrame(rows); res.to_csv(f"{RESULTS}/m4_offinstr.csv", index=False)
d.to_csv(f"{RESULTS}/m4_offinstr_scores.csv", index=False)
pd.set_option("display.width", 200); print(res.round(3).to_string(index=False))
print("median sec/pairing", d.total_sec.median())

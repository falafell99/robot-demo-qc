"""M5: where does the proprio checker miss bad demos? False-accept rate by task, lab and length (3,000 episodes),
plus the manual review counts (results/error_analysis/manual_review.csv)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import RESULTS, SAMPLE
col = "proprio+gripper+torque (GBM)"
s = pd.read_csv(f"{RESULTS}/scores_tabular_v2_3000.csv").merge(pd.read_csv(SAMPLE)[["uuid", "task", "lab", "length", "contact_rich"]], on="uuid")
thr = np.quantile(s[col][s.good == 1], 0.2)          # operating point: keep 80% of good demos
s["accepted"] = s[col] >= thr
bad = s[s.good == 0].copy()
bad["task_short"] = bad.task.str.replace(r"\s+", " ", regex=True).str.split("(").str[0].str.split(" Suggested").str[0].str.strip().str[:45]
out = {}
top = bad.task_short.value_counts(); top = top[top >= 25].index
out["by_task"] = bad[bad.task_short.isin(top)].groupby("task_short").accepted.agg(["size", "mean"]).rename(columns={"size": "n_bad", "mean": "FAR"}).sort_values("FAR", ascending=False)
out["by_lab"] = bad.groupby("lab").accepted.agg(["size", "mean"]).rename(columns={"size": "n_bad", "mean": "FAR"}).sort_values("FAR", ascending=False)
bad["length_quintile"] = pd.qcut(bad.length, 5, labels=["Q1 shortest", "Q2", "Q3", "Q4", "Q5 longest"])
out["by_length"] = bad.groupby("length_quintile", observed=True).accepted.agg(["size", "mean"]).rename(columns={"size": "n_bad", "mean": "FAR"})
out["by_contact"] = bad.groupby("contact_rich").accepted.agg(["size", "mean"]).rename(columns={"size": "n_bad", "mean": "FAR"})
md = "## Quantitative: false-accept rate of the proprio GBM at the 'keep 80% of good demos' threshold (3,000 episodes)\n\n"
for k, v in out.items():
    v.round(3).to_csv(f"{RESULTS}/error_analysis/far_{k}.csv"); md += f"### {k}\n\n" + v.round(3).to_markdown() + "\n\n"
# pilot: do VLM and proprio fail on the same bad demos?
p = pd.read_csv(f"{RESULTS}/m3_scores_pilotv2.csv"); pb = p[p.good == 0]
pt = np.quantile(p[col][p.good == 1], 0.2); vt = np.quantile(p["VLM zero-shot (Gemma-4-E2B, 4 frames)"][p.good == 1], 0.2)
pa = pb[col] >= pt; va = pb["VLM zero-shot (Gemma-4-E2B, 4 frames)"] >= vt
md += f"### Pilot overlap (190 bad demos)\n\nAccepted by proprio: {int(pa.sum())}; by VLM: {int(va.sum())}; by both: {int((pa & va).sum())}; by neither: {int((~pa & ~va).sum())}.\n\n"
m = pd.read_csv(f"{RESULTS}/error_analysis/manual_review.csv")
md += "## Manual review (frames viewed by the author, 4 ext-camera frames per episode)\n\n" + m.groupby(["set", "category"]).size().rename("n").to_frame().to_markdown() + "\n"
open(f"{RESULTS}/error_analysis/quantitative.md", "w").write(md); print(md)

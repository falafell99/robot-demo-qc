"""Find candidate REAL off-instruction episodes in DROID: the operator picked a task category before recording,
and crowd workers later described what the robot actually did. If the crowd description matches a different
category than the operator chose, the episode may not follow its stated task (or the category was mis-picked).
Keyword rules below are a heuristic; candidates are then checked by eye (results/error_analysis/real_offinstr_review.csv)."""
import os, sys, json, re
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA, RESULTS, PILOT
CATS = {  # operator dropdown category prefix -> crowd-text keywords that clearly indicate it
    "Open or close hinged": r"\b(open|close|shut)\b.*\b(door|microwave|oven|lid of the box|book|cabinet|dryer|toilet|box|laptop)\b",
    "Open or close slidable": r"\b(open|close|shut|push|pull)\b.*\b(drawer|sliding|toaster|dresser)\b",
    "Press button": r"\b(press|push|switch|turn on|turn off)\b.*\b(button|switch|light|lamp)\b",
    "Turn twistable": r"\b(turn|twist|rotate)\b.*\b(knob|faucet|tap|lamp|dial)\b",
    "Use cloth to clean": r"\b(wipe|clean|scrub)\b",
    "Fold, spread out, or clump": r"\b(fold|unfold|spread|crumple|clump)\b",
    "Hang or unhang": r"\b(hang|unhang|hook)\b",
    "Move lid on or off": r"\blid\b",
    "Use cup to pour": r"\bpour\b",
    "Use object to stir": r"\bstir\b",
}
ann = json.load(open(f"{DATA}/droid_meta/aggregated-annotations-030724.json"))
df = pd.read_csv(PILOT); df = df[df.uuid.isin(ann.keys())].copy()
df["crowd"] = df.uuid.map(lambda u: " | ".join(v for v in ann[u].values() if v))
def cats_of(text):
    t = text.lower(); return [c for c, rx in CATS.items() if re.search(rx, t)]
df["op_cat"] = df.task.map(lambda t: next((c for c in CATS if t.startswith(c)), None))
df["crowd_cats"] = df.crowd.map(cats_of)
# candidate: operator chose a specific (non-generic) category, crowd text matches other categories but never the operator's
cand = df[df.op_cat.notna() & df.apply(lambda r: len(r.crowd_cats) > 0 and r.op_cat not in r.crowd_cats, axis=1)]
print("pilot episodes with crowd text:", len(df), "| with a specific operator category:", int(df.op_cat.notna().sum()),
      "| mismatch candidates:", len(cand), cand.good.value_counts().to_dict())
cand[["uuid", "good", "lab", "op_cat", "crowd_cats", "crowd"]].to_csv(f"{RESULTS}/error_analysis/real_offinstr_candidates.csv", index=False)
for _, r in cand.iterrows(): print(r.good, r.op_cat, "|", r.crowd[:110])

# Same check on every success whose metadata we downloaded (no video needed): how often does the operator's
# category disagree with the crowd description?
import glob
rows = []
for p in glob.glob(f"{DATA}/droid_meta/succ_json_v2/*.json"):
    m = json.load(open(p))
    if m["uuid"] in ann:
        rows.append(dict(uuid=m["uuid"], lab=m["lab"], task=m["current_task"].strip(),
                         crowd=" | ".join(v for v in ann[m["uuid"]].values() if v)))
A = pd.DataFrame(rows)
A["op_cat"] = A.task.map(lambda t: next((c for c in CATS if t.startswith(c)), None))
A = A[A.op_cat.notna()].copy(); A["crowd_cats"] = A.crowd.map(cats_of)
A["has_crowd_cat"] = A.crowd_cats.map(len) > 0
A["agree"] = A.apply(lambda r: r.op_cat in r.crowd_cats, axis=1)
A["mismatch"] = A.has_crowd_cat & ~A.agree
summ = A.groupby("op_cat").agg(n=("uuid", "size"), crowd_matches_operator=("agree", "mean"),
                                crowd_matches_other_only=("mismatch", "mean")).round(3)
print("\nAll downloaded successes with a specific operator category and crowd text:", len(A))
print("crowd text matches the operator's category:", round(A.agree.mean(), 3),
      "| matches only a different category:", round(A.mismatch.mean(), 3))
print(summ.to_string())
summ.to_csv(f"{RESULTS}/error_analysis/operator_vs_crowd_category.csv")
A[A.mismatch].sample(min(15, int(A.mismatch.sum())), random_state=0)[["uuid", "op_cat", "crowd"]].to_csv(
    f"{RESULTS}/error_analysis/operator_vs_crowd_mismatch_examples.csv", index=False)

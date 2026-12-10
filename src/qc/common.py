"""Shared paths, task tagging and metrics."""
import os, re, json
import numpy as np
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("QC_DATA", os.path.join(ROOT, "data"))
RESULTS = os.path.join(ROOT, "results")
DROID_GCS = "gs://gresearch/robotics/droid_raw/1.0.1"

# A-priori definition of "contact-rich" (fixed before seeing any results).
# Tasks whose success depends on sustained or forceful contact / constrained motion.
CONTACT_KEYWORDS = [
    "clean", "wipe", "scrub", "hinged", "slidable", "open", "close", "drawer", "door",
    "twist", "turn", "knob", "faucet", "button", "press", "switch", "lid", "stir",
    "insert", "plug", "cable", "harness", "screw", "wrench", "nut", "peg", "pole",
    "channel", "zip", "unscrew",
]

def is_contact_rich(task: str) -> bool:
    t = task.lower()
    return any(re.search(r"\b" + k, t) for k in CONTACT_KEYWORDS)

def metrics(y_true, score, threshold=0.5):
    """y_true: 1 = GOOD (success) episode, 0 = BAD (failure).
    score: higher = more likely good. Accept if score >= threshold.
    False-accept rate (FAR) = share of BAD episodes that are accepted."""
    y = np.asarray(y_true).astype(int); s = np.asarray(score, float)
    acc = (s >= threshold).astype(int)
    out = {"n": int(len(y)), "n_bad": int((y == 0).sum()),
           "bal_acc": float(balanced_accuracy_score(y, acc)) if len(set(y)) > 1 else float("nan"),
           "FAR": float(acc[y == 0].mean()) if (y == 0).any() else float("nan"),
           "false_reject_rate": float(1 - acc[y == 1].mean()) if (y == 1).any() else float("nan")}
    try:
        out["AUC"] = float(roc_auc_score(y, s))
    except ValueError:
        out["AUC"] = float("nan")
    return out

def far_at_recall(y_true, score, keep_good=0.8):
    """FAR when the threshold is set so that `keep_good` of good episodes are accepted."""
    y = np.asarray(y_true).astype(int); s = np.asarray(score, float)
    thr = np.quantile(s[y == 1], 1 - keep_good)
    return float((s[y == 0] >= thr).mean())

# Canonical experiment files (v2 sampling: strict same-lab success/failure matching)
SAMPLE = os.path.join(DATA, "droidv2_sample_1500.csv")   # 3,000 episodes, proprio experiments
PILOT = os.path.join(DATA, "droidv2_pilot400.csv")       # first 400 of SAMPLE, with video (VLM experiments)
FEATS = os.path.join(DATA, "feat_v2_3000.csv")           # proprio + robot-agnostic features for SAMPLE

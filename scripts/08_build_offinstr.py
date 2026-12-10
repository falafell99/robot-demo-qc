"""M4: build a controlled 'doesn't follow instruction' set from DROID successes.
For each success episode with a crowd-written instruction we create:
  correct : the episode's own crowd instruction
  swap    : a crowd instruction from a different episode of the same lab (plausible, wrong)
  flip    : a minimal rule-based edit of the correct instruction (open<->close, in<->out, left<->right, ...)
"""
import os, sys, json, re, random
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA, PILOT
rng = random.Random(0)
ann = json.load(open(f"{DATA}/droid_meta/aggregated-annotations-030724.json"))
src = sys.argv[1] if len(sys.argv) > 1 else PILOT
df = pd.read_csv(src); s = df[(df.good == 1) & df.uuid.isin(ann.keys())].copy()
s["crowd"] = s.uuid.map(lambda u: ann[u]["language_instruction1"].strip())
FLIPS = [(r"\bopen\b", "close"), (r"\bclose\b", "open"), (r"\bturn on\b", "turn off"), (r"\bturn off\b", "turn on"),
         (r"\bleft\b", "right"), (r"\bright\b", "left"), (r"\bforward\b", "backward"), (r"\bbackward\b", "forward"),
         (r"\bfront\b", "back"), (r"\bpick up\b", "put down"), (r"\bup\b", "down"), (r"\bdown\b", "up"),
         (r"\bred\b", "blue"), (r"\bblue\b", "red"), (r"\bgreen\b", "yellow"), (r"\byellow\b", "green"),
         (r"\bblack\b", "white"), (r"\bwhite\b", "black"), (r"\binto\b", "next to"), (r"\bin\b", "next to"),
         (r"\binside\b", "next to"), (r"\bon top of\b", "next to"), (r"\bon\b", "next to"), (r"\bremove\b", "put back"),
         (r"\bfold\b", "unfold"), (r"\bunfold\b", "fold")]
def flip(t):
    for pat, rep in FLIPS:
        m = re.search(pat, t, flags=re.I)
        if m:
            out = t[:m.start()] + rep + t[m.end():]
            return out, f"{m.group(0).lower()}->{rep}"
    return None, None
rows = []
for _, r in s.iterrows():
    rows.append(dict(uuid=r.uuid, lab=r.lab, task_cat=r.task, contact_rich=r.contact_rich, variant="correct", instruction=r.crowd, matches=1, edit=""))
    pool = s[(s.lab == r.lab) & (s.uuid != r.uuid) & (s.scene_id != r.scene_id)]
    if len(pool) == 0: pool = s[s.uuid != r.uuid]
    other = pool.sample(1, random_state=rng.randrange(10**9)).iloc[0]
    rows.append(dict(uuid=r.uuid, lab=r.lab, task_cat=r.task, contact_rich=r.contact_rich, variant="swap", instruction=other.crowd, matches=0, edit=other.uuid))
    f, e = flip(r.crowd)
    if f: rows.append(dict(uuid=r.uuid, lab=r.lab, task_cat=r.task, contact_rich=r.contact_rich, variant="flip", instruction=f, matches=0, edit=e))
out = pd.DataFrame(rows); out.to_csv(f"{DATA}/offinstr_set.csv", index=False)
print(out.variant.value_counts().to_dict()); print(out[out.variant == "flip"].edit.value_counts().head(10).to_dict())
print(out[out.variant != "correct"].sample(6, random_state=1)[["variant", "instruction"]].to_string())

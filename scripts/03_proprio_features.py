import os, sys, argparse
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA
from qc.proprio import droid_features
ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("out"); a = ap.parse_args()
df = pd.read_csv(a.csv); rows = []
for _, r in df.iterrows():
    p = os.path.join(DATA, "droid_eps", r.uuid, "trajectory.h5")
    try: rows.append({"uuid": r.uuid, **droid_features(p)})
    except Exception as e: print("skip", r.uuid, e)
pd.DataFrame(rows).to_csv(a.out, index=False); print("wrote", a.out, len(rows))

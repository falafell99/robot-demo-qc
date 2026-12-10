"""Robot-agnostic features (for transfer) + full DROID features for a sample csv."""
import os, sys, argparse
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA
from qc.proprio import droid_common, droid_features
ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("out"); a = ap.parse_args()
rows = []
for u in pd.read_csv(a.csv).uuid:
    p = f"{DATA}/droid_eps/{u}/trajectory.h5"
    try: rows.append({"uuid": u, **droid_common(p), **droid_features(p)})
    except Exception as e: print("skip", u, repr(e)[:100])
pd.DataFrame(rows).to_csv(a.out, index=False); print("wrote", a.out, len(rows))

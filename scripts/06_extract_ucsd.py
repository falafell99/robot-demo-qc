"""Extract UCSD pick-and-place episodes: metadata, robot-agnostic proprio features, 4 frames each."""
import os, sys, glob, io
import numpy as np, pandas as pd, tensorflow as tf
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qc.common import DATA
from qc.proprio import common_features
rows = []; fdir = f"{DATA}/ucsd_frames"; os.makedirs(fdir, exist_ok=True)
for path in sorted(glob.glob(f"{DATA}/ucsd/*tfrecord*")):
    for raw in tf.data.TFRecordDataset(path):
        f = tf.train.Example.FromString(raw.numpy()).features.feature
        uid = f["episode_metadata/file_path"].bytes_list.value[0].decode().split("/")[-1] + f"_{len(rows)}"
        st = np.array(f["steps/observation/state"].float_list.value).reshape(-1, 7)
        finger = st[:, 6]; closed = np.clip((8.0 - finger) / 5.0, 0, 1)  # hypothesis: finger ~8 open, ~3 closed
        feats = common_features(st[:, :3], closed, 10.0)
        imgs = f["steps/observation/image"].bytes_list.value
        for k, i in enumerate(np.linspace(0, len(imgs) - 1, 4).astype(int)):
            Image.open(io.BytesIO(imgs[i])).convert("RGB").save(f"{fdir}/{uid}_{k}.png")
        rows.append(dict(uuid=uid, good=int(f["episode_metadata/success"].int64_list.value[0]),
                         task=f["steps/language_instruction"].bytes_list.value[0].decode(),
                         labeled_by=f["episode_metadata/success_labeled_by"].bytes_list.value[0].decode(),
                         disclaimer=f["episode_metadata/disclaimer"].bytes_list.value[0].decode(),
                         length=len(st), **feats))
df = pd.DataFrame(rows); df.to_csv(f"{DATA}/ucsd_episodes.csv", index=False)
print(len(df), df.good.value_counts().to_dict(), df.length.describe().to_dict())

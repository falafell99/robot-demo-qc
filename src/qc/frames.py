import cv2, numpy as np
from PIL import Image

def sample_frames(path, n=4, size=(320, 180), include_last=True):
    c = cv2.VideoCapture(path); N = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.linspace(0, N - 1, n).astype(int) if include_last else np.linspace(0, N - 1, n + 1)[:-1].astype(int)
    out = []
    for i in idx:
        c.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, fr = c.read()
        if not ok:  # some files report too many frames; step back
            c.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(i) - 5)); ok, fr = c.read()
        if ok: out.append(Image.fromarray(cv2.cvtColor(cv2.resize(fr, size), cv2.COLOR_BGR2RGB)))
    return out

def grid(images, cols=2):
    w, h = images[0].size; rows = (len(images) + cols - 1) // cols
    g = Image.new("RGB", (w * cols, h * rows))
    for k, im in enumerate(images): g.paste(im, ((k % cols) * w, (k // cols) * h))
    return g

import glob
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import glob
import os

scene = "datasets/pointodyssey/sample/r4_new_f"
t = 300
trail = 20
num_points = 300

anno = np.load(os.path.join(scene, "anno.npz"))
trajs = anno["trajs_2d"]
visibs = anno["visibs"]

frames = sorted(glob.glob(os.path.join(scene, "rgbs", "*.jpg")) + glob.glob(os.path.join(scene, "rgbs", "*.png")))
img = Image.open(frames[t])

ok = visibs[t - trail:t + 1].all(axis=0)
id_x = np.where(ok)[0]
rng = np.random.default_rng(0)
id_x = rng.choice(id_x, size=min(num_points, len(id_x)), replace=False)

plt.figure(figsize=(9.6, 5.4), dpi=150)
plt.imshow(img)
colors = plt.cm.autumn(np.linspace(0, 1, len(id_x)))
for c, p in zip(colors, id_x):
    path = trajs[t - trail:t + 1, p]
    plt.plot(path[:, 0], path[:, 1], color=c, linewidth=1, alpha=0.8)
    plt.scatter(path[-1, 0], path[-1, 1], color=c, s=6)
plt.axis("off")
plt.tight_layout(pad=0)
os.makedirs("results", exist_ok=True)
plt.savefig("results/dataset_figure.png", bbox_inches="tight", pad_inches=0)
print("saved results/dataset_figure.png")

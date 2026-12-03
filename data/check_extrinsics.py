import numpy as np
from PIL import Image

# checks which convention PointOdysseys extrinsics use thru projecting 3d pts into the image
# and compare via given 2d tracks

SCENE = "datasets/pointodyssey/sample/r4_new_f"
t = 0 #seeing which frame we shud test

d = np.load(f"{SCENE}/anno.npz")
X, uv = d["trajs_3d"][t], d["trajs_2d"][t]
K, E = d["intrinsics"][t], d["extrinsics"][t]
ok = d["visibs"][t] & d["valids"][t]

print("image size (W, H):", Image.open(f"{SCENE}/rgbs/rgb_00000.jpg").size)
print("K =\n", K)

Xh = np.concatenate([X, np.ones((len(X), 1))], axis = 1) #this allows pts to be 4d!

for name, M in [("world-to-camera", E), ("camera-to-world", np.linalg.inv(E))]:
    Xc = (M @ Xh.T).T[:, :3] #this moves pts into camera coordinates
    p = (K @ Xc.T).T #this projects with intrinsics
    p = p[:, :2] / p[:, 2:3] #this divides by depth to get pixels
    err = np.linalg.norm(p[ok] - uv[ok], axis = 1)
    print(f"if extrinsics = {name}: median pixel error = {np.median(err):.3f}, " f"in front of camera = {(Xc[ok,2] > 0).mean():.3f}")
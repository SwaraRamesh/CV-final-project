# ARROW shared interface (v1)

This is the contract between the data, model, eval and viz code. If you need to
change it, post in the group chat first and update this file in the same PR.

## 1. Batch format (what every loader yields)

Every loader (`data/dummy_loader.py`, `data/pointodyssey_loader.py`) returns a
dict. Shapes below are per batch. The DataLoader adds the leading `B`.

| key              | shape          | dtype   | meaning |
|------------------|----------------|---------|---------|
| `images`         | `[B,N,3,H,W]`  | float32 | ImageNet-normalized RGB (`(x/255 - mean)/std`) |
| `cam_poses`      | `[B,N,4,4]`    | float32 | **camera-to-world** (c2w) for each frame |
| `intrinsics`     | `[B,N,3,3]`    | float32 | pinhole K, in pixels of the resized image |
| `timestamps`     | `[B,N]`        | float32 | in `[0,1]` across the clip |
| `query_src_idx`  | `[B,Q]`        | int64   | frame the query pixel comes from |
| `query_uv`       | `[B,Q,2]`      | float32 | `(u,v) = (col,row)` in pixels of the resized image |
| `query_tgt_idx`  | `[B,Q]`        | int64   | frame whose time we want the 3D position at |
| `query_tgt_time` | `[B,Q]`        | float32 | `timestamps[query_tgt_idx]` |
| `query_ref_idx`  | `[B,Q]`        | int64   | camera whose coordinate frame the answer is in |
| `xyz_target`     | `[B,Q,3]`      | float32 | **GT**: point at target time, in reference-camera coords |
| `visibility`     | `[B,Q]`        | float32 | 1 = visible in target frame, 0 = occluded |

Extra GT keys from the real loader (**not model inputs**: baselines, eval and
viz only):

| key                | shape         | meaning |
|--------------------|---------------|---------|
| `xyz_source`       | `[B,Q,3]`     | point at the *source* time, reference-camera coords |
| `xyz_track`        | `[B,Q,N,3]`   | point at *every* frame time, reference-camera coords |
| `track_visibility` | `[B,Q,N]`     | visible flag at every frame |
| `track_valid`      | `[B,Q,N]`     | GT is reliable at every frame |

Identities you can assert in tests:
`xyz_track[b,q,query_tgt_idx[b,q]] == xyz_target[b,q]` and
`xyz_track[b,q,query_src_idx[b,q]] == xyz_source[b,q]`.

## 2. Conventions

- Camera axes are OpenCV: +x right, +y down, +z forward. Depth is +z.
- `cam_poses` are c2w. World-to-camera is `inv(cam_poses)`. (PointOdyssey stores
  w2c and the loader inverts it.)
- Pixel coordinates are continuous: pixel `(col i, row j)` covers `[i,i+1) x [j,j+1)`.
- Moving a point from reference camera `r` into camera `k`:
  `X_k = inv(cam_poses[k]) @ cam_poses[r] @ [X_r; 1]` (see `viz/common.py:ref_to_frame`).
- Units are scene units (meters for PointOdyssey). Use `rel_acc@T` to compare across scenes.
- Default sizes: `N=4` frames (ablations use 2/4/8), `H=W=224`, `Q=256` queries.

## 3. Model contract (Members 2 and 3)

```python
out = model(batch)               # batch = dict above, on the model's device
out["xyz"]   # [B,Q,3] predicted point, reference-camera coords   (required)
out["conf"]  # [B,Q]   confidence, higher = more sure                (optional)
out["vis"]   # [B,Q]   visibility logit                              (optional)
```

- The model may only read the **input keys**: `images, cam_poses, intrinsics,
  timestamps, query_*`. Never `xyz_*`, `visibility` or `track_*`.
- It must accept any `N` (2, 4 or 8) and any `Q` at test time. The viewer sends
  `Q = num_tracks * N` queries to draw full tracks.

For eval, `eval/evaluate.py:load_model_predict_fn(checkpoint)` loads the trained model
and returns `predict_fn(batch) -> xyz_pred [B,Q,3]` (torch or numpy). The
experiment runner, viewer and figure scripts all use that one function.

## 4. Baseline contract

Baselines use the same signature, `fn(batch) -> xyz_pred [B,Q,3]`, and are
registered in `baselines/__init__.py:BASELINES`. Oracle baselines are allowed
to read GT keys, and their name ends in `_oracle`.

## 5. Results format

`experiments/run_ablations.py` writes `results/ablations_<split>.json`: a list of
records

```json
{"experiment": "frames", "method": "triangulation", "num_frames": 4, "stride": 5,
 "query_type": "occluded", "num_queries": 1234, "mean_l2": 0.41, "rel_acc@0.1": 0.52, ...}
```

`viz/plots.py` turns that file into the report figures and tables.

# Experiments plan

Given an input of a source pixel, source frame, target time, and reference camera, our model should predict the 3D position
of the point at the target time, measured from the reference camera. It should perform better than the baseline methods, one of which is triangulation, and one of which is a constant depth. We will see how our model performs as we increase the number of frames (keeping the total time constant). We will see how it performs as we increase the distance and time between the frames. We will also see how it performs on visible points vs hidden points (at the target time), how it performs on points where the reference camera is the source camera vs when it is not, and how it performs when the target time is the source time vs when it is not.

## Methods in every table

Our model: `model`, takes images, cameras, frame times, and the query.

Triangulation: `triangulation`, images, cameras, query. It tracks the source pixel into every other frame with optical flow, then finds the point where the rays from each camera meet. If it can't track the point, or the rays don't meet cleanly, it falls back to the median training-set depth (the same guess as constant depth). It assumes nothing moves, so it gives the same answer for every target time.

Constant depth: `const_depth` puts the points at the median depth of our training set along the ray of the source pixel.

Static oracle: `static_oracle` uses the groundtruth location at our source time, assumes the point does not move through times. This is used to figure out how much of the error is based on motion.

Linear Oracle: `linear_oracle` uses the groundtruth location at the source frame and a neighboring frame, and assumes the point moves in a straight line at constant speed. Its error shows how much of the motion is not simple straight-line motion.

The two oracles read the groundtruth, so they are reference points, not competitors. To separate depth error from motion error for any method, we compare same-time queries (nothing has moved, so only depth can be wrong) with different-time queries (depth + motion).

## Tests

All run by `experiments/run_ablations.py`. Every method sees exactly the same queries.

| experiment | what changes | values | question |
|---|---|---|---|
| frames | number of input frames `N`, always over the same 21-frame stretch of video (stride 21 / 7 / 3) | 2, 4, 8 | do more views of the same moment help? |
| viewpoints | frame stride (N = 4) | 2, 5, 10 | wider camera baseline / longer time gaps: easier triangulation, harder motion |
| query types | sliced from the N=4, stride=5 run | same-time vs different-time; visible vs occluded at target; ref = source cam vs another cam | where does the model win or lose? |

For the frames test the total time stays fixed, so only the number of views changes (with a
fixed stride, more frames would also cover a longer stretch of video). The span is `FRAMES_SPAN`
in `run_ablations.py`: it must divide by N - 1 and fit inside the split.

"Number of viewpoints" in the original plan: in a monocular video every frame is a new camera,
so we vary the **stride** (spacing of the cameras) instead. If time allows, a true "viewpoints"
ablation is: same N, but drop the camera-pose input (zero the pose embedding) to see how much
the model relies on known cameras.

**Model requirement:** for the frames test the model must run with N = 2, 4, 8. Either train
with a random N per batch (Member 2, Day 6), or train 3 models and run the script 3 times with
`--experiments frames` and different `--checkpoint`s. A model that errors on some N is skipped
for that config, and the script keeps going.

## Metrics (eval/metrics.py)

- `mean_l2`, `median_l2`: 3D error in scene units (meters for PointOdyssey)
- `acc@T`: fraction with error < T (0.05 / 0.10 / 0.20)
- `rel_acc@T`: fraction with error < T × (distance of the GT point from the camera). This is
  scale-free, so it is the **headline metric** for comparing scenes and settings.

## Commands

```bash
# 1. tune on val, report on test
python -m experiments.run_ablations --root datasets/pointodyssey/sample --split val  --num_samples 50 --checkpoint ckpt.pt
python -m experiments.run_ablations --root datasets/pointodyssey/sample --split test --num_samples 100 --checkpoint ckpt.pt

# 2. figures + tables for the report
python -m viz.plots results/ablations_test.json --out results/figures
python -m viz.figures --root datasets/pointodyssey/sample --split test --checkpoint ckpt.pt --clips 0 1 2
python -m viz.viewer3d --root datasets/pointodyssey/sample --split test --checkpoint ckpt.pt   # interactive HTML
```

Outputs: `results/ablations_<split>.json` (records), `results/ablations_<split>.md` (tables),
`results/figures/*.png|svg|gif`, `results/viz/*.html`.


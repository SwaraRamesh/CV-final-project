# ARROW: feed-forward 3D reconstruction + tracking (CV final project, Group 16)

Given a query (source pixel, source frame, target time, reference camera), predict the point's
3D position at the target time in the reference camera's coordinates.

## Setup

```bash
# local (conda)
conda env create -f environment.yml && conda activate arrow
# or any venv / Colab
pip install -r requirements.txt
```

Data goes in `datasets/` (gitignored):
- PointOdyssey sample: `datasets/pointodyssey/sample/<scene>/{anno.npz, rgbs/}`

## Layout

| path | owner | what |
|---|---|---|
| `docs/INTERFACE.md` | all | **the shared contract**: batch keys, shapes, conventions, model output |
| `data/dummy_loader.py` | Elsa | random tensors in the agreed format |
| `data/pointodyssey_loader.py` | Elsa | real loader: frames, crops, queries, splits, GT tracks |
| `eval/metrics.py`, `eval/evaluate.py` | Elsa | metrics, eval script, and `load_model_predict_fn` (loads the trained model) |
| `model/` (to come) | Swara / Sreenija | encoder, multi-view transformer, query decoder, losses, training |
| `baselines/` | Noah | `const_depth`, `triangulation` (LK + DLT), `static_oracle`, `linear_oracle` |
| `experiments/run_ablations.py` | Noah + Elsa | frames / stride / query-type ablations -> `results/ablations_<split>.{json,md}` |
| `viz/viewer3d.py` | Noah | interactive Plotly viewer: point cloud, 3D tracks, GT vs prediction |
| `viz/figures.py` | Noah | report PNGs + rotating GIFs for the demo |
| `viz/plots.py` | Noah | ablation charts from the results JSON |
| `docs/EXPERIMENTS.md` | Noah | experiment plan, baseline descriptions, commands |

## Common commands (run from the repo root)

```bash
python -m data.pointodyssey_loader --root datasets/pointodyssey/sample   # loader sanity checks
python -m experiments.run_ablations --root datasets/pointodyssey/sample --split val --num_samples 50
python -m viz.plots results/ablations_val.json
python -m viz.viewer3d --root datasets/pointodyssey/sample --split val --method triangulation
python -m viz.figures  --root datasets/pointodyssey/sample --split test --method triangulation --clips 0
```

Add `--checkpoint path/to/model.pt` to any of the last four to include the trained model
(`eval/evaluate.py:load_model_predict_fn` needs the model code, `config.py` and `model/arrow.py`,
in the repo).

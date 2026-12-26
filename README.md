# GRIST

Code for *GRIST: Gated Residual-Informed Smoothing for Trajectory Prediction Under Observation Noise*.

GRIST tests how well a simple motion model fits observed histories and smooths them when the residual is large. GRIST-U is the urban system (nuScenes) and GRIST-H the highway system (NGSIM).

## Contents

| Path | Content |
|---|---|
| `grist/urban_backbone.py` | Residual test, heading-constrained smoother, urban forecaster, view averaging, noise and augmentation, loss |
| `grist/urban_denoiser.py`, `grist/urban_full.py` | Scene denoiser and adapters |
| `grist/highway.py`, `grist/highway_filter.py` | Highway forecaster, input construction, highway gate and smoother |
| `grist/theory.py` | Lower bound on gate opening, bound on misses, optimal ranking weights |
| `grist/stats.py` | Cluster intervals and sign-flip tests, with window or equal-cluster weights. Invalid input is rejected |
| `grist/settings.py` | Sizes, thresholds and parameter counts of the evaluated models, including both transfer directions |
| `results/` | Aggregate results and published reference values with their sources |
| `scripts/` | Scripts for the result figures, the two diagrams and all tables |
| `tests/` | Tests on synthetic scenes and consistency checks on the aggregates |

## Use

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t .
python scripts/plots.py out_main out_supp      # create both folders first
python scripts/diagrams.py out_main
python scripts/tables.py out_tables
```

The figure scripts need the regular Times New Roman TrueType font. They stop with an error if it is missing and never substitute another font.

```python
from grist import urban_backbone as ub, settings
model = ub.GatedBackbone(settings.URBAN_GATE_500, **settings.URBAN_BACKBONE).eval()
# batch: dict with the keys in ub.MK; see tests/synthetic.py for shapes
trajectories, log_weights, _ = ub.predict_multiview(model, batch, n_views=4)
```

## What each check covers

| Check | What it shows | What it does not show |
|---|---|---|
| Code tests (`tests/test_gate.py`, `tests/test_forward.py`, `tests/test_helpers.py`) | On synthetic scenes and with random weights, the gate, smoother, networks and helpers behave as the paper describes, and the networks have the recorded sizes | Accuracy of a trained model |
| Aggregate checks (`tests/test_results.py`) | The recorded means, paired differences and pooled errors in `results/aggregates.json` agree with one another | That the recorded evaluations can be repeated |
| Figures and tables (`scripts/`) | The numbers in the paper are drawn from `results/` | Any new measurement. Two figures show recorded trajectories and cannot be rebuilt here |
| Retraining and evaluation | Not included | The benchmark errors. They need nuScenes and NGSIM from their providers, the training procedure described in the paper, and new weights |

Passing all tests is therefore not a replication of the benchmark results.

`tests/test_helpers.py` and `tests/test_results.py` do not need PyTorch.

## Settings of the highway models

| Name in `grist/settings.py` | Trained on | Tested on | Dropout | Drop path | Absolute road position |
|---|---|---|---|---|---|
| `HIGHWAY_MIXED` | both | both | 0.07 | 0.14 | yes |
| `HIGHWAY_TRANSFER_I80_TO_US101` | I-80 | US-101 | 0.08 | 0.15 | no |
| `HIGHWAY_TRANSFER_US101_TO_I80` | US-101 | I-80 | 0.09 | 0.16 | no |

`HIGHWAY_TRANSFER` is the earlier name of the I-80 to US-101 setting and still works. Dropout and drop path act only during training, so the two transfer networks have the same size and the same forward pass in evaluation mode for equal weights. The checkpoints of both directions were selected on vehicles from the test highway.

## Helper functions

- `stats.paired_clusters` needs two finite vectors of equal length, one integer or string label per window, at least two clusters, and at least 100 draws of each kind. Anything else raises `ValueError` before a random draw. Fewer than six clusters give a warning, because the exact two-sided p-value cannot then fall below 0.0625.
- `theory.ranking_weights` handles one window at a time and needs a positive temperature. It rejects a matrix.
- `theory.opening_lower_bound` and `theory.miss_upper_bound` take one threshold, one whole number of degrees of freedom, and a scalar or vector of noise levels.

## Behavior to know about

- Setting every threshold of the urban gate to zero does not smooth every history. The clean mean `q0` is still subtracted, so with at least eight pooled degrees of freedom the variance estimate is `max(S - q0, 0)`.
- `n_views=1` and `n_views=2` are the same computation. Both average the scene and its mirror image.
- The ego state is taken from the input if the gate is closed for the whole batch and recomputed from positions otherwise. A closed-gate prediction can therefore depend on the other windows in its batch. The code is kept as evaluated; `tests/test_forward.py` shows the effect.
- The highway noise test perturbs vehicle histories only. The lane-speed grid and seam field come from recorded positions.
- `PUBLISHED_REFERENCE_RMSE` in `highway.py` holds published errors that scale the training loss.

## License

No license has been chosen yet. The repository contains no license grant.

# Provenance

## Modules

The files below were extracted automatically from the scripts that produced the reported results. Only the classes and functions needed for the forward passes, noise generation and losses were kept. Comments and docstrings were removed, and some class and function names were changed. Parameter names are unchanged. After reversing the renaming, the syntax tree of every extracted object equals that of the evaluated source.

| File | Objects | Syntax tree equal | SHA-256 of evaluated source |
|---|---|---|---|
| `grist/urban_backbone.py` | 43 | yes | `3d2fc05a137ac6630f2addcef64e6efb10a60af3ffdc28e3cc4c2ab8fb43b645` |
| `grist/urban_denoiser.py` | 3 | yes | `0fec5da6ec410846d7a1d1b394c3799a890f0026dda451ad6cdb35f617ace496` |
| `grist/urban_full.py` | 5 | yes | `3788aa87013129f723778f6d43e1cd61ae47ab3c61da40f425f0fff726149fda` |
| `grist/highway.py` | 41 | yes | `bd68e600c1612c6aa80597955cdb46ab3034ddf08a291ef3ad95cd676bf49c7a` |
| `grist/highway_filter.py` | 2 | yes | `aaff84e264684a347eda002ac57c5c5e7af63400cbcea77d11abefb80aa1e020` |

`grist/theory.py`, `grist/stats.py`, `grist/settings.py`, the tests and the scripts were written for this package. The input checks in `stats.py` and `theory.py` were added after the reported analyses. They reject invalid input and leave results for valid input unchanged.

`settings.py` gives the transfer settings of both directions as used in the highway evaluation. `HIGHWAY_TRANSFER` keeps its earlier meaning, I-80 to US-101.

## Results

`results/aggregates.json` was collected from the recorded evaluation outputs. It contains means, intervals, p-values, counts and timings. It contains no trajectories, scene or vehicle identifiers, file paths or weights. Three labels were corrected:

- The gated backbone was recorded under a name that suggested it had no filter. It contains the gate and the smoother.
- The two highway rows that disable a rollout as an anchor were swapped, because the evaluation indexed the gates in a different order from the model.
- "One view" on nuScenes always included the mirror image.

`scene_weighting` was recomputed from stored per-window errors, which are not included. Its window-weighted differences equal the recorded ones; the random draws, and so the last digits of its intervals and p-values, differ.

`results/published.json` lists published values. `P` marks values read in the cited paper, `Q` values quoted from the tables of a later paper.

## Omitted

Datasets, trained weights, training launch scripts, logs, and the inputs of the two figures that show recorded nuScenes trajectories.

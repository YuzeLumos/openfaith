# Paper-to-release map

| Paper component | Candidate implementation | Verification |
|---|---|---|
| Fixed issued decision and two matched T/C views | `canonical.py`, `features.py` | All released cached rows match frozen feature arithmetic |
| K2 directional GBDT risk and Platt calibration | `portable.py`, `models/submission_k2.json` | Compared with archived sklearn estimators |
| Additional strict source-panel audit | `models/strict_k2.json` | Separately labeled reference replay |
| Source-fold risk fitting | `training_math.py`, `fit.py` | Source separation tests and synthetic fit/export comparison |
| Tie-aware risk/coverage metrics | `metrics.py` | Frozen numerical bodies; sklearn tie checks |
| Detector output / channel registration / raw image views | Not included in this CPU response release | Needs original detector repository, image manifests, preprocessing and T/C registrations |
| Complete 1F and K=5 Full image benchmark | Not claimed by this candidate | Requires matching external assets and further packaging |

The public replay input is derived detector output only. It contains no
image bytes or author computer paths. The complete source imagery remains
governed by the original dataset acquisition process.

The original and additional strict protocols must remain distinguishable:
the latter uses an outer-registration panel consistently for each risk fold.
The submission restoration is provided to recover the submitted result,
not to relabel that result as the subsequent strict validation.

# OpenFaith

**Why Johnny Can't Trust the Detector: Closing the Loop in Open-World Image Forensics**

Ze Yu, Haiwei Wu, Xiong Li, and Jiantao Zhou

**Accepted at AAAI 2027** · Paper 12363

OpenFaith tests whether a frozen forensic detector's current claim remains
supported when observation conditions change.

## Current release

`v0.1.0-rc1` publishes the tested core code and companion model/state assets.
The locally executed checks and coverage limits are recorded in `VERIFY.json`
and below; complete raw-data-to-paper-table reproduction is not claimed.
Original source code is licensed under MIT; see `LICENSE` and `NOTICE` for scope.
`VERIFY.json` preserves the original October 2026 validation record;
the current publication and licensing metadata are in `PUBLICATION.json`.

This candidate contains the current directional risk features, five frozen
K2 risk heads and calibrators, strict-source-panel heads, a portable tree
reader, source-isolated risk-head fitting, and a real 3,080-record response
replay. It is a detector-response release, not a raw-image detector bundle.
Raw images and third-party detector weights are not shipped.

## Install and run

Use Python 3.10 or newer (tested with 3.12.14 and 3.13.5):

```bash
python -m venv .venv
# Activate .venv using your platform's normal activation command.
python -m pip install -r requirements-inference.lock.txt
python -m pip install .
openfaith --help
openfaith verify-assets --manifest ASSETS.json
openfaith replay --model models/submission_k2.json --input examples/coverage_k2_responses.npz --output-dir runs/submission
openfaith replay --model models/strict_k2.json --input examples/coverage_k2_responses.npz --expected-key expected_strict_k2 --output-dir runs/strict
```

Every output directory must be new. Re-running uses another directory;
frozen examples and model records are never deleted or overwritten.

## Predict on your own detector responses

```bash
openfaith predict --model models/submission_k2.json --input responses.npz --output-dir runs/new-input
```

`responses.npz` contains `root_score: [N]` (detector probability for class 1),
binary integer `root_decision: [N]`, and `target_response` / `control_response`
of shape `[N,2,65]`. Each view response is the rule-score margin followed by
the registered 8x8 spatial logits after the respective intervention. View
order is E0 then E1. The five features are raw confidence-risk logit and
current-decision margin/spatial-mean damage for each view. A ready-made
`[N,5]` `features` matrix is also accepted.

`predict` uses the same arithmetic mean of all five fold predictors for
every new example. `replay` instead uses the saved held-out `outer_fold`
for each internal record. These two modes answer different questions.
The `--threshold` policy retains risks at or below the selected probability;
it is not a distribution-free guarantee of the retained error rate.

## Model versions

* `models/submission_k2.json`: exported from the precise restoration of the
  submitted five-fold K2 predictor. It is labeled as a restoration, rather
  than an original untouched model archive.
* `models/strict_k2.json`: exported from the subsequent outer-source-panel
  audit. It is an explicitly different protocol, not a silent replacement
  for the submission model.
* `models/original/`: the two author-archived joblib files and compact
  environment/identity records. Normal inference uses JSON, with no pickle
  loading or sklearn requirement.

The exported GBDT/ExtraTrees arrays preserve float32 estimator input, tree
thresholds, accumulation and calibration. Conversion is compared against
the original estimators on all 3,080 released response records plus held-out
synthetic feature stress inputs; see `VERIFY.json` for numerical tolerance.
New HGB fits retain their float64 input and native tree shrinkage semantics.
Single-class labeled prediction batches still produce predictions and defined
calibration metrics; undefined AUROC/AP values are JSON `null`.

With the pinned training dependencies installed, the original author archives
can independently regenerate both JSON files without fitting:

```bash
python scripts/reexport_archived_models.py --output-dir runs/reexported
```

## Fit risk heads

```bash
python -m pip install -r requirements-training.lock.txt
openfaith fit-risk --input registered_panels.npz --output-dir runs/fitted
```

Required arrays are `features_by_fold: [5,N,F]`, `failure_target: [N]`,
`source_id: [N]`, and integer `outer_fold: [N]` spanning 0..4. Panel F must
have been constructed using only outer-training source registration for F,
for both training and test rows. The interface checks source-fold identity;
it cannot infer whether upstream feature production followed that rule.
Inner head selection remains conditional on that outer registration.
This trainer uses the unchanged six-candidate GBDT/HGB/ExtraTrees registry
and calibration math. Full image-to-response collection remains outside
this CPU response release. No fitting occurs during `predict`.

## Tests and scope

```bash
python -m pip install '.[test,train]'
python -m pytest -q
```

The real response replay validates risk features and serialized predictors.
It does not regenerate images, detector features or T/C registrations, and
it does not reproduce the complete 1F/K=5 Full tables. `docs/PAPER_MAP.md`
records this boundary and the missing external detector/data interfaces.
Original numerical bodies and model/source hashes are in `provenance/`.

## Citation

If you use OpenFaith in your research, please cite the accepted paper.
Machine-readable citation metadata are available in `CITATION.cff`.

```bibtex
@inproceedings{yu2027openfaith,
  author = {Yu, Ze and Wu, Haiwei and Li, Xiong and Zhou, Jiantao},
  title = {Why Johnny Can't Trust the Detector: Closing the Loop in Open-World Image Forensics},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027},
  note = {Accepted for publication}
}
```

## License

The original source code and accompanying documentation are available under
the MIT License. Model and response artifacts retain their existing licensing
status, as explained in `NOTICE`; third-party dependencies retain their own terms.

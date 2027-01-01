# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Exercise recognition and repetition segmentation from a single camera, on Fit3D. Read [docs/PLAN.md](docs/PLAN.md) (scope, evaluation rules, steps) and [docs/DATA.md](docs/DATA.md) (joint order, camera formula, traps) before writing data or model code.

The repo was repurposed in January 2027 from a yoga posture-quality scorer (GA-PQNet). That code is still here but is not part of the new project; see "Legacy" below. The Python package is still called `poseguard`.

## Commands

```bash
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

pytest tests/ -v                  # conftest.py puts src/ on sys.path, no install needed
pytest tests/test_biomechanics.py::TestAngleComputation::test_right_angle -v
```

## Rules for the new work

- **Split by person, never by frame or clip.** Choose settings on training subjects only. Full rules are in docs/PLAN.md; don't change them after seeing results without a decision-log entry.
- **Never report whole-clip counting accuracy.** 86% of clips have exactly 5 reps.
- **Baseline before model.** Don't add a learned model until the simple rules in docs/PLAN.md have been scored.
- **No form-quality claims.** No dataset here has correctness labels.
- **Fit3D joints are left-leg-first.** Don't use the `fit3d_ghum` or `h36m_17` maps on `joints3d_25`; both are wrong for it. Use the table in docs/DATA.md.
- **Datasets live in `data/`** (git-ignored). Never commit dataset files or frames.

## Shared code

```
Frame
  → models/detector.py        YOLO11-m → (x1,y1,x2,y2)
  → models/pose_estimator.py  RTMPose-m (SimCC) → keypoints (17, 3)
  → models/temporal_filter.py OneEuro smoother
  → biomechanics/*            angles, bones, symmetry, CoM → 57-dim feature
  → utils/visualization.py    overlay
```

- **One canonical skeleton.** Everything speaks COCO-17, defined in `data_conversion/skeleton_mapper.py`. Map other skeletons once, at load time.
- **RTMPose preprocessing must match MMPose.** 192 wide x 256 high, 1.25x padded box, aspect preserved, RGB; confidence is the raw SimCC peak, never a softmax.
- **Two pose backends.** `backend="onnx"` is the default and decodes SimCC in `_decode_simcc`; `backend="mmpose"` needs the optional extra.
- **Feature layout is fixed** in `biomechanics/feature_extractor.py` (57 dims, indices in the module docstring).
- **Config is dataclass + YAML.** `utils/config.py` holds the defaults and `configs/default.yaml` overrides them. No environment variables, no Hydra.
- **Metrics go in `evaluation/metrics.py`.**

## Legacy (GA-PQNet)

`models/gapqnet.py`, `models/pipeline.py`, `training/`, `feedback/`, `deployment/`, `datasets/`, `convert_mendeley.py`, `convert_fit3d.py` and both notebooks. Don't extend these. docs/PLAN.md says when each is dropped. Until then their tests must pass, so keep these in mind:

- `GAPQNet.fit_normalizer` must run before training, or the network stays at chance. `train_gapqnet` calls it.
- The quality score is P(correct), trained with BCE on `quality_logit`.
- Annotations carry `keypoint_scores`; COCO's third keypoint value is a 0/1/2 visibility flag, not a confidence.
- ONNX parity is ~1e-7. A larger gap means the exported graph is wrong; don't loosen the tolerance.

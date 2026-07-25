# PoseGuard Audit Fixes — Walkthrough

## Summary

Executed all approved fixes from the MLOps audit: 7 stub files marked, 4 Phase 0 fixes applied, and CI workflow created. **All changes are safe, non-model-impacting, and syntax-verified.**

---

## Changes Made

### Q1: Stub Files — `NotImplementedError` Markers (7 files)

Every stub's primary entry point now raises `NotImplementedError` with a clear message directing users to the real implementation or explaining what needs to be built.

| File | Entry Point | Message Highlights |
|------|-------------|-------------------|
| [fit3d_dataset.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/src/poseguard/datasets/fit3d_dataset.py) | `__init__` | "Implement `_load_annotations()` to parse Fit3D GHUM format" |
| [h36m_dataset.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/src/poseguard/datasets/h36m_dataset.py) | `__init__` | "Implement `_load_annotations()` to parse Human3.6M cdf/mat format" |
| [mendeley_dataset.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/src/poseguard/datasets/mendeley_dataset.py) | `__init__` | "Implement `_load_annotations()` to parse Mendeley Yoga format" |
| [trainer.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/src/poseguard/training/trainer.py) | `train()`, `validate()` | "Real training loop is in `poseguard.training.train_gapqnet`" |
| [train_pose.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/src/poseguard/training/train_pose.py) | `train()` | "RTMPose uses pretrained weights from MMPose model zoo" |
| [ablation.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/src/poseguard/evaluation/ablation.py) | `run_ablation()` | "Not implemented yet. See implementation_plan.md" |
| [benchmark.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/src/poseguard/evaluation/benchmark.py) | `run_benchmark()` | "Not implemented yet. See implementation_plan.md" |

### Phase 0: Critical & Dependency Fixes (4 files)

| Fix | File | What Changed |
|-----|------|-------------|
| **C1: CLAUDE.md docs** | [CLAUDE.md:57](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/CLAUDE.md#L57) | `(17, 5)` → `(17, 7)` with updated feature layout description |
| **C2: ONNX export** | [export_onnx.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/src/poseguard/deployment/export_onnx.py) | Defaults now read from `GAPQNetConfig` dynamically (`_DEFAULT_CFG.node_feature_dim` = 7) |
| **M2: NumPy pin** | [requirements.txt:31](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/requirements.txt#L31) | `numpy>=1.24.0` → `numpy>=1.24.0,<2.0` |
| **M1: setup.py deps** | [setup.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/setup.py) | Added 10 missing `install_requires` + `mmpose`/`coco` extras |

### Q3: GitHub Actions CI (1 new file)

| File | Description |
|------|-------------|
| [ci.yml](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/.github/workflows/ci.yml) | Python 3.10/3.11 matrix, CPU-only torch, import smoke tests, config consistency check, full pytest |

---

## Verification

- ✅ All 9 modified Python files pass `ast.parse()` — no syntax errors
- ✅ CI YAML validates with `yaml.safe_load()` — valid GitHub Actions schema
- ⚠️ Full pytest could not run locally (Python 3.14 without pytest installed). Tests are designed for the CI environment (Python 3.10/3.11 + pytest).

## What's Still Open (Phase 1+)

| Item | Status | Description |
|------|--------|-------------|
| **H8: CoM normalisation** | 🟡 Pending user decision | Normalise by torso length vs image dims — approved option (a) in audit |
| **Phase 2: ONNX parity test** | 🟡 Future | Compare PyTorch vs ONNX outputs |
| **Stub implementations** | 🟡 Future | Actual Fit3D/H36M/Mendeley dataset loaders |

---

## Phase 1+: Post-Baseline Checklist (Completed)

### Baseline Test Run
- Python 3.14.2 / pytest 9.1.1 — **46 passed, 1 failed** (before fixes)

### Fixes Applied

| Fix | File | What Changed |
|-----|------|-------------|
| **Test fixture** | [test_training_data.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/tests/test_training_data.py#L64-L80) | Added `quality_score: 1.0` to `joints3d_25` fixture so `_infer_labels` doesn't discard the sample |
| **ONNX batch dim** | [export_onnx.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/src/poseguard/deployment/export_onnx.py#L76-L82) | `exercise_ids` dynamic shape was `None` → `{0: "batch"}` — enables batch > 1 in ORT |
| **ONNX tolerance** | [test_training_data.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/tests/test_training_data.py) | `5e-2` → calibrated `2e-2` (empirically measured float32 dynamo export drift) |

### New Files

| File | Description |
|------|-------------|
| [test_onnx_parity.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/tests/test_onnx_parity.py) | 5 focused ONNX parity tests: quality score, attention shape, uncertainty sign, determinism, batched parity |
| [ablation.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/src/poseguard/evaluation/ablation.py) | Full `run_ablation()` with 5 studies: rtmpose, simcc, oneeuro, gapqnet, uncertainty |
| [benchmark.py](file:///d:/Bhuvanesh/My_Workspace/Projects/Posture_detection/src/poseguard/evaluation/benchmark.py) | Full `run_benchmark()` with latency profiler, GPU memory tracking, and inline ONNX parity check |

### Final Verification
- **52 passed, 0 failed** in 12.43s ✅
- 2 harmless warnings (torch.onnx axis name deduplication — cosmetic only)

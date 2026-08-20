# PoseGuard Audit Fix — Task Tracker

## Previously Completed

- [x] Q1: 7 stub files marked with `NotImplementedError`
- [x] C1: CLAUDE.md docs fixed `(17,5)` → `(17,7)`
- [x] C2: ONNX export dynamic defaults from `GAPQNetConfig`
- [x] M1: setup.py — added 10 missing deps + extras
- [x] M2: NumPy pinned `<2.0`
- [x] Q3: GitHub Actions CI workflow created

## Phase 1: Data Contract Fix

- [/] Set up venv and run baseline tests
- [ ] H8: CoM normalisation — switch to torso-length normalisation
  - [ ] Update `BiomechanicalFeatureExtractor.extract()` 
  - [ ] Update all callers (pipeline.py, train_gapqnet.py)
  - [ ] Update `test_training_data.py` scale stability test
  - [ ] Run tests to confirm

## Phase 2: ONNX Parity Test

- [ ] Create `tests/test_onnx_parity.py`
- [ ] Compare PyTorch vs ONNX outputs (≤1e-4 abs diff)

## Phase 3: Stub Dataset Implementations

- [ ] `Fit3DDataset` — parse Fit3D GHUM JSON
- [ ] `Human36MDataset` — parse H36M format
- [ ] `MendeleyYogaDataset` — parse Mendeley Yoga folder structure
- [ ] Tests for each loader

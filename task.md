- [x] Update configs/default.yaml (RTMPose-m, remove exercise_recognizer, remove freeze_backbone_epochs)
- [x] Update README.md (RTMPose-m, remove CTR-GCN)
- [x] Remove CTR-GCN and exercise_recognizer code files (models/exercise_recognizer.py, training/train_exercise.py)
- [x] Remove exercise_recognizer references from utils/config.py, models/pipeline.py, deployment/export_onnx.py, and tests
- [x] Update RTMPose-m references in models/pose_estimator.py
- [x] Implement COCO dataset loader for GA-PQNet
- [x] Update PoseGuard_Colab.ipynb to load the real dataset instead of dummy arrays

## Checklist (post-baseline verification)

- [x] Fix failing test: `test_generic_loader_converts_3d_frames_to_confident_2d_poses`
- [x] Tighten ONNX parity tolerance: calibrated to `2e-2` (float32 dynamo export drift)
- [x] Extract standalone `tests/test_onnx_parity.py` (5 focused tests)
- [x] Implement `ablation.py` `run_ablation()` (5 studies: rtmpose, simcc, oneeuro, gapqnet, uncertainty)
- [x] Implement `benchmark.py` `run_benchmark()` (latency profiler, ONNX parity check)
- [x] Fix ONNX export: `exercise_ids` dynamic batch dim was `None` → `{0: "batch"}`
- [x] Re-run full pytest — **52 passed, 0 failed** ✅
- [x] Update walkthrough.md


# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project: PoseGuard

Real-time posture monitoring and correction for yoga/fitness. YOLO11-m detection → RTMPose-m (SimCC) keypoints → 57-dim biomechanical features → custom GA-PQNet graph-attention network → explainable feedback. Targets 30+ FPS on a Tesla T4. Built around a COCO-17 canonical skeleton.

## Common Commands

```bash
# Activate environment
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install (editable; the package lives under src/)
pip install -r requirements.txt
pip install -e .

# Run all tests (tests inject ../src onto sys.path — no install needed)
pytest tests/ -v

# Run a single test file
pytest tests/test_biomechanics.py -v
pytest tests/test_gapqnet.py -v
pytest tests/test_pipeline.py -v

# Run a single test class or case
pytest tests/test_gapqnet.py::TestGAPQNetUncertainty -v
pytest tests/test_biomechanics.py::TestAngleComputation::test_right_angle -v

# Regenerate the Colab notebook's training cell from update_nb.py
python update_nb.py
```

The Colab entry point is `PoseGuard_Colab.ipynb`. Local training is driven by `src/poseguard/training/train_gapqnet.py` (`train_gapqnet`, `load_gapqnet_data_from_path`).

## Architecture (the big picture)

The package is `poseguard` under `src/`. The runtime path is a single sequential chain — every downstream module assumes the COCO-17 representation from upstream:

```
Frame
  → models/detector.py        YOLO11-m → (x1,y1,x2,y2)
  → models/pose_estimator.py  RTMPose-m (SimCC) → keypoints (17, 3)
  → models/temporal_filter.py OneEuro ND smoother (<0.1 ms, adaptive cutoff)
  → biomechanics/*            angles, bones, symmetry, CoM → 57-dim feature
  → models/gapqnet.py         GAT → quality_score, joint_attention, uncertainty
  → feedback/feedback_engine.py  data-driven NL correction (template bank)
  → utils/visualization.py    skeleton + heatmap + quality bar overlay
  → models/pipeline.py        PoseGuardPipeline orchestrates all of the above
```

### Key conventions

- **One canonical skeleton.** `data_conversion/skeleton_mapper.py` defines `COCO_KEYPOINT_NAMES` and `COCO_SKELETON_EDGES`. Every other module speaks COCO-17. Cross-dataset mapping (H36M, Fit3D, MPI) happens once at load time in `convert_*.py` — never at inference.
- **GNN adjacency is a global.** `get_adjacency_matrix()` from `skeleton_mapper.py` is loaded once in `PoseGuardPipeline.__init__` and passed into GA-PQNet every call.
- **Node features are hand-built.** `models/gapqnet.py::build_node_features` assembles `(17, 7)` = `[x, y, conf, angle_at_joint, bone_to_joint, special_angle_1, special_angle_2]`. The biomech-vector layout it indexes is fixed in `biomechanics/feature_extractor.py` (57 dims, indices documented in the module docstring).
- **GA-PQNet = GAT + exercise conditioning + multi-head.** All three submodules (`GraphAttentionLayer`, `MultiHeadGAT`, `ExerciseConditionedAttention`) live in `gapqnet.py`. `predict_with_uncertainty` switches to `train()` mode to enable MC-Dropout for epistemic variance, then back to `eval()` — do not call training loops after it without resetting.
- **Config is dataclass + YAML.** `utils/config.py` defines `PoseGuardConfig` (and ~10 sub-configs). `load_config("configs/default.yaml")` deep-merges YAML onto dataclass defaults. `save_config` round-trips for reproducibility. There are no environment variables, no Hydra, no argparse at the config layer.
- **Test imports.** Tests use `sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))` and import bare module names (`from biomechanics.angles import ...`). Don't refactor to `from poseguard.biomechanics...` inside tests without updating all three test files.
- **Dataset loaders are thin.** `datasets/coco_dataset.py` is currently a stub. The real loading path is `load_gapqnet_data_from_path` in `training/train_gapqnet.py`, which walks a directory for `.json` files and handles three formats (COCO, `joints3d_25`, generic `joints`).
- **No PyG dependency.** GA-PQNet is a from-scratch GAT (`requirements.txt` explicitly excludes `torch-geometric`). Don't add graph libraries without checking.
- **Two pose backends.** `models/pose_estimator.py` has `backend="mmpose"` (research) and `backend="onnx"` (deployment) — the ONNX path manually decodes SimCC in `_decode_simcc` (argmax over X/Y classification axes, geometric-mean confidence, rescale by `simcc_split_ratio`).

### Where to add what

| Adding... | Touch... |
|---|---|
| A new exercise class | `feedback/feedback_engine.py::CORRECTION_TEMPLATES` (joint × direction × severity) |
| A new dataset | `data_conversion/convert_<name>.py` + extend `load_gapqnet_data_from_path` format detection |
| A new metric | `evaluation/metrics.py` |
| A new model output | `models/gapqnet.py` (head + dict key) + `training/train_gapqnet.py::GAPQNetLoss` + tests |
| A new config knob | `utils/config.py` (dataclass) + `configs/default.yaml` (override) |
| A new export format | `deployment/` (mirrors `export_onnx.py` / `export_tensorrt.py` / `export_torchscript.py`) |

### Things that are intentionally absent

- No CTR-GCN or exercise classifier. The model is single-task (posture quality) — `task.md` shows these were removed.
- No `freeze_backbone_epochs` knob. Detector and pose estimator are frozen pretrained modules by design.
- No `requirements.txt` entry for `torch-geometric`/`torch-scatter`/`torch-sparse`. GAT is hand-rolled.

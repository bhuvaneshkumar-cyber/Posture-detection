"""
Patches PoseGuard_Colab.ipynb and PoseGuard_Colab_v2.ipynb.

1. Fixes the 'train-gapqnet' cell (Stage 1). The previous version:
     - only ever used the FIRST discovered json file (`joint_files[0]`)
       instead of the whole dataset, and
     - set `val_ann_path = train_ann_path`, i.e. validated on the exact
       same file used for training (zero held-out signal).
   It also used to prioritize raw Fit3D `joints3d_25` files, which -- now
   that convert_fit3d.py / train_gapqnet.py no longer fabricate a
   quality=1.0 label for unlabeled samples -- carry NO usable quality
   ground truth at all. Preferring them would make Stage 1 raise
   "No valid annotations found".
   The fix: prefer a merged Mendeley annotations file (real quality
   labels), load the WHOLE dataset once, then split train/val at the
   sample level via `split_train_val` so there's no leakage no matter how
   many files were combined.

2. Fixes the 'finetune-gapqnet' cell (Stage 2). The previous version
   resumed via train_gapqnet's `resume_from`, which calls
   `optimizer.load_state_dict(...)` -- that restores the Stage 1
   optimizer's param-group LR, silently overriding the reduced
   fine-tuning LR the cell sets (the "1/10th of Stage 1" calibration
   pass never actually ran at a reduced LR). The fix: load ONLY the
   Stage 1 weights with `model.load_state_dict` and let train_gapqnet
   build a fresh optimizer/scheduler at the new LR.

3. Fixes the 'export-onnx' cell. The previous version fed an
   "adjacency" key to `benchmark_onnx_model`, but the adjacency matrix
   is baked into the ONNX graph as a constant at export time -- it is
   NOT a model input, so onnxruntime raises "Invalid input name:
   adjacency" and the benchmark (and thus the whole cell) crashes. The
   fix: feed only node_features + exercise_ids.

The script is idempotent: re-running it on an already-patched notebook
only rewrites the same cell sources (it never duplicates the Stage 2
cells).
"""

import json

NOTEBOOK_PATHS = ["PoseGuard_Colab.ipynb", "PoseGuard_Colab_v2.ipynb"]

STAGE1_SOURCE = [
    "import os\n",
    "import numpy as np\n",
    "from poseguard.models.gapqnet import GAPQNet\n",
    "from poseguard.training.train_gapqnet import (\n",
    "    train_gapqnet, load_gapqnet_data_from_path, split_train_val,\n",
    ")\n",
    "from poseguard.data_conversion.skeleton_mapper import get_adjacency_matrix\n",
    "from poseguard.data_conversion.convert_mendeley import merge_quality_labels_into_coco\n",
    "\n",
    "adj = get_adjacency_matrix()\n",
    "\n",
    "# --- Step 1: Prefer Mendeley data with REAL quality ground truth ---\n",
    "# (Fit3D contributes pose data but has no posture-correctness labels --\n",
    "#  see convert_fit3d.py / train_gapqnet._infer_labels. It will be picked\n",
    "#  up and used automatically wherever a merged annotation file is not\n",
    "#  found, but samples with no quality label are skipped, not faked.)\n",
    "mendeley_dir = os.path.join(DATASET_ROOT, \"mendeley_converted\")  # adjust to your layout\n",
    "ann_path = os.path.join(mendeley_dir, \"annotations.json\")\n",
    "quality_path = os.path.join(mendeley_dir, \"quality_labels.json\")\n",
    "\n",
    "if os.path.exists(ann_path) and os.path.exists(quality_path):\n",
    "    data_path = merge_quality_labels_into_coco(mendeley_dir)\n",
    "    print(f\"✅ Using Mendeley data with real quality labels: {data_path}\")\n",
    "else:\n",
    "    data_path = DATASET_ROOT\n",
    "    print(\n",
    "        f\"⚠️ No converted Mendeley annotations found at {mendeley_dir}. \"\n",
    "        f\"Falling back to scanning all of {DATASET_ROOT}. Run \"\n",
    "        \"convert_mendeley_yoga() first to get real quality supervision -- \"\n",
    "        \"unlabeled samples (e.g. raw Fit3D) are skipped, not fabricated.\"\n",
    "    )\n",
    "\n",
    "# --- Step 2: Load the FULL dataset once, then split at the sample level ---\n",
    "# (previously: only the first discovered file was used for training, and\n",
    "#  val_ann_path was set equal to train_ann_path -- pure leakage)\n",
    "full_ds = load_gapqnet_data_from_path(data_path, adj)\n",
    "train_ds, val_ds = split_train_val(full_ds, val_fraction=0.15, seed=config.training.seed)\n",
    "print(f\"Dataset: {len(full_ds)} total -> {len(train_ds)} train / {len(val_ds)} val\")\n",
    "\n",
    "# --- Step 3: Build GA-PQNet from config ---\n",
    "model = GAPQNet(\n",
    "    num_keypoints=config.gapqnet.num_keypoints,\n",
    "    node_feature_dim=config.gapqnet.node_feature_dim,\n",
    "    hidden_dim=config.gapqnet.hidden_dim,\n",
    "    num_heads=config.gapqnet.num_heads,\n",
    "    num_gat_layers=config.gapqnet.num_gat_layers,\n",
    "    num_exercises=config.gapqnet.num_exercises,\n",
    "    exercise_embed_dim=config.gapqnet.exercise_embed_dim,\n",
    "    dropout=config.gapqnet.dropout,\n",
    "    mc_dropout_samples=config.gapqnet.mc_dropout_samples,\n",
    ")\n",
    "\n",
    "print(f\"GA-PQNet parameters: {sum(p.numel() for p in model.parameters()):,}\")\n",
    "\n",
    "# --- Step 4: Stage 1 -- base training ---\n",
    "stage1_output_dir = os.path.join(config.output_dir, config.experiment_name, \"stage1_base\")\n",
    "stage1_metrics = train_gapqnet(\n",
    "    model=model,\n",
    "    train_dataset=train_ds,\n",
    "    val_dataset=val_ds,\n",
    "    config=config.training,\n",
    "    gapqnet_config=config.gapqnet,\n",
    "    output_dir=stage1_output_dir,\n",
    ")\n",
    "print(\"\\n✅ Stage 1 (base training) complete!\")\n",
    "print(stage1_metrics)\n",
]

FINETUNE_SOURCE = [
    "import os\n",
    "import copy\n",
    "import torch\n",
    "from poseguard.training.train_gapqnet import train_gapqnet\n",
    "\n",
    "# --- Stage 2: fine-tune on Mendeley at a reduced LR ---\n",
    "# Stage 1 above already trains on Mendeley (the only source of real\n",
    "# posture-quality ground truth). We load ONLY the Stage 1 weights here:\n",
    "# train_gapqnet's `resume_from` would also restore the Stage 1 optimizer\n",
    "# and scheduler state -- including the cosine-annealed learning rate,\n",
    "# which silently overrides the reduced LR set below (optimizer\n",
    "# load_state_dict restores the param-group lr). Loading the weights\n",
    "# directly lets train_gapqnet build a fresh optimizer/scheduler at the\n",
    "# fine-tuning LR, so the 1/10th-LR calibration pass actually happens.\n",
    "finetune_config = copy.deepcopy(config.training)\n",
    "finetune_config.epochs = getattr(config.training, \"finetune_epochs\", 10)\n",
    "finetune_config.optimizer.lr = config.training.optimizer.lr * 0.1\n",
    "\n",
    "stage1_ckpt = os.path.join(stage1_output_dir, \"checkpoints\", \"best.pth\")\n",
    "assert os.path.exists(stage1_ckpt), (\n",
    "    f\"Stage 1 checkpoint not found at {stage1_ckpt} -- run the Stage 1 \"\n",
    "    \"training cell above first.\"\n",
    ")\n",
    "\n",
    "ckpt = torch.load(stage1_ckpt, map_location=\"cpu\", weights_only=False)\n",
    "model.load_state_dict(ckpt[\"model_state_dict\"])\n",
    "del ckpt\n",
    "print(f\"\\n✅ Loaded Stage 1 weights from {stage1_ckpt} \"\n",
    "      f\"(fine-tuning LR = {finetune_config.optimizer.lr:.2e})\")\n",
    "\n",
    "finetune_output_dir = os.path.join(config.output_dir, config.experiment_name, \"stage2_finetune\")\n",
    "finetune_metrics = train_gapqnet(\n",
    "    model=model,\n",
    "    train_dataset=train_ds,\n",
    "    val_dataset=val_ds,\n",
    "    config=finetune_config,\n",
    "    gapqnet_config=config.gapqnet,\n",
    "    output_dir=finetune_output_dir,\n",
    ")\n",
    "print(\"\\n✅ Stage 2 (Mendeley fine-tune) complete!\")\n",
    "print(finetune_metrics)\n",
]

EXPORT_SOURCE = [
    "import os\n",
    "from poseguard.deployment.export_onnx import export_gapqnet_onnx, benchmark_onnx_model\n",
    "\n",
    "onnx_dir = os.path.join(config.output_dir, config.experiment_name, \"onnx\")\n",
    "os.makedirs(onnx_dir, exist_ok=True)\n",
    "onnx_path = os.path.join(onnx_dir, \"gapqnet.onnx\")\n",
    "\n",
    "export_gapqnet_onnx(\n",
    "    model,\n",
    "    onnx_path,\n",
    "    num_keypoints=config.gapqnet.num_keypoints,\n",
    "    node_feature_dim=config.gapqnet.node_feature_dim,\n",
    "    opset_version=config.deployment.opset_version,\n",
    ")\n",
    "\n",
    "# Benchmark using real data\n",
    "# The adjacency matrix is baked into the ONNX graph as a constant at\n",
    "# export time, so it is NOT a model input -- only node_features and\n",
    "# exercise_ids are dynamic inputs (see tests/test_onnx_parity.py).\n",
    "# Feeding 'adjacency' here would make onnxruntime raise\n",
    "# \"Invalid input name\".\n",
    "sample = val_ds[0]\n",
    "benchmark_inputs = {\n",
    "    \"node_features\": sample[\"node_features\"].unsqueeze(0).numpy(),\n",
    "    \"exercise_ids\": sample[\"exercise_id\"].unsqueeze(0).numpy(),\n",
    "}\n",
    "\n",
    "bench = benchmark_onnx_model(onnx_path, benchmark_inputs)\n",
    "print(f\"\\n⚡ ONNX inference: {bench['mean_ms']:.2f} ms → {bench['fps']:.0f} FPS\")\n",
]

FINETUNE_HEADER_SOURCE = [
    "## 4b. Fine-tune on Mendeley\n",
    "Load the Stage 1 checkpoint weights and continue training at a reduced "
    "learning rate (1/10th of Stage 1) for a short calibration pass. "
    "Weights are loaded directly (not via `resume_from`) so the new LR "
    "actually takes effect -- `resume_from` would restore the Stage 1 "
    "optimizer's learning rate.\n",
]


def patch_notebook(nb_path: str) -> None:
    """Apply STAGE1/FINETUNE/EXPORT fixes to one notebook, idempotently."""
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    has_finetune = any(
        cell.get("metadata", {}).get("id") == "finetune-gapqnet"
        for cell in nb["cells"]
    )

    new_cells = []
    for cell in nb["cells"]:
        cell_id = cell.get("metadata", {}).get("id", "")
        if cell.get("cell_type") == "code" and cell_id == "train-gapqnet":
            cell["source"] = STAGE1_SOURCE
            new_cells.append(cell)
            if not has_finetune:
                # First-time patch: insert the Stage 2 header + code cells
                # right after Stage 1.
                new_cells.append({
                    "cell_type": "markdown",
                    "metadata": {"id": "finetune-header"},
                    "source": FINETUNE_HEADER_SOURCE,
                })
                new_cells.append({
                    "cell_type": "code",
                    "metadata": {"id": "finetune-gapqnet"},
                    "execution_count": None,
                    "outputs": [],
                    "source": FINETUNE_SOURCE,
                })
        elif cell.get("cell_type") == "code" and cell_id == "finetune-gapqnet":
            cell["source"] = FINETUNE_SOURCE
            new_cells.append(cell)
        elif cell.get("cell_type") == "code" and cell_id == "export-onnx":
            cell["source"] = EXPORT_SOURCE
            new_cells.append(cell)
        else:
            new_cells.append(cell)

    nb["cells"] = new_cells

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)


if __name__ == "__main__":
    for path in NOTEBOOK_PATHS:
        patch_notebook(path)
        print(f"Patched {path}")

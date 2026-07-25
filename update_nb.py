"""
Patches PoseGuard_Colab.ipynb:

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

2. Adds a new 'finetune-gapqnet' cell (Stage 2) that actually invokes the
   previously-disconnected Mendeley fine-tuning stage: it resumes from the
   Stage 1 checkpoint and continues training at a reduced learning rate,
   using train_gapqnet's existing (but previously unused) `resume_from`
   mechanism.
"""

import json

with open('PoseGuard_Colab.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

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
    "from poseguard.training.train_gapqnet import train_gapqnet\n",
    "\n",
    "# --- Stage 2: fine-tune on Mendeley at a reduced LR ---\n",
    "# This is the connection point for what used to be a disconnected stage:\n",
    "# Stage 1 above already trains on Mendeley (the only source of real\n",
    "# posture-quality ground truth), and this stage resumes from that\n",
    "# checkpoint via train_gapqnet's existing `resume_from` argument to run a\n",
    "# short low-LR calibration pass rather than never running at all.\n",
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
    "finetune_output_dir = os.path.join(config.output_dir, config.experiment_name, \"stage2_finetune\")\n",
    "finetune_metrics = train_gapqnet(\n",
    "    model=model,\n",
    "    train_dataset=train_ds,\n",
    "    val_dataset=val_ds,\n",
    "    config=finetune_config,\n",
    "    gapqnet_config=config.gapqnet,\n",
    "    output_dir=finetune_output_dir,\n",
    "    resume_from=stage1_ckpt,\n",
    ")\n",
    "print(\"\\n✅ Stage 2 (Mendeley fine-tune) complete!\")\n",
    "print(finetune_metrics)\n",
]

FINETUNE_HEADER_SOURCE = [
    "## 4b. Fine-tune on Mendeley\n",
    "Resume from the Stage 1 checkpoint and continue training at a reduced "
    "learning rate. This is the fine-tuning stage that was previously "
    "defined in `train_gapqnet`'s `resume_from` argument but never "
    "actually invoked anywhere.\n",
]

new_cells = []
for cell in nb["cells"]:
    cell_id = cell.get("metadata", {}).get("id", "")
    if cell.get("cell_type") == "code" and cell_id == "train-gapqnet":
        cell["source"] = STAGE1_SOURCE
        new_cells.append(cell)
        # Insert the Stage 2 header + code cells right after Stage 1.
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
    else:
        new_cells.append(cell)

nb["cells"] = new_cells

with open('PoseGuard_Colab.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

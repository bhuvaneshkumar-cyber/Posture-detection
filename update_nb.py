import json

with open('PoseGuard_Colab.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code' and 'id' in cell.get('metadata', {}):
        if cell['metadata']['id'] == 'train-gapqnet':
            new_source = [
                "import os\n",
                "import numpy as np\n",
                "from poseguard.models.gapqnet import GAPQNet\n",
                "from poseguard.training.train_gapqnet import train_gapqnet, load_gapqnet_data_from_path\n",
                "from poseguard.data_conversion.skeleton_mapper import get_adjacency_matrix\n",
                "\n",
                "adj = get_adjacency_matrix()\n",
                "\n",
                "# --- Step 1: Set Data Source (Directly from Drive) ---\n",
                "data_source_path = \"/content/drive/MyDrive/Posture_Datasets\"\n",
                "\n",
                "# --- Step 2: Path Discovery ---\n",
                "print(f\"\\n🔍 Scanning {data_source_path} for valid joint annotations (this may take a moment)...\")\n",
                "found_json_files = []\n",
                "for root, dirs, files in os.walk(data_source_path):\n",
                "    for f in files:\n",
                "        if f.endswith('.json'):\n",
                "            found_json_files.append(os.path.join(root, f))\n",
                "\n",
                "# Heuristic: Prioritize files in 'joints3d_25' folders as per previous context\n",
                "joint_files = [f for f in found_json_files if 'joints3d_25' in f]\n",
                "\n",
                "if joint_files:\n",
                "    train_ann_path = joint_files[0]\n",
                "    print(f\"✅ Selecting joint data: {train_ann_path}\")\n",
                "elif found_json_files:\n",
                "    train_ann_path = found_json_files[0]\n",
                "    print(f\"⚠️ No 'joints3d_25' folder found. Falling back to: {train_ann_path}\")\n",
                "else:\n",
                "    raise FileNotFoundError(f\"Could not locate any JSON files inside {data_source_path}\")\n",
                "\n",
                "val_ann_path = train_ann_path\n",
                "\n",
                "# --- Step 3: Load Data and Train ---\n",
                "print(f\"Loading dataset...\")\n",
                "train_ds = load_gapqnet_data_from_path(train_ann_path, adj)\n",
                "val_ds = load_gapqnet_data_from_path(val_ann_path, adj)\n",
                "\n",
                "# Build GA-PQNet from config\n",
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
                "# Train\n",
                "output_dir = os.path.join(config.output_dir, config.experiment_name)\n",
                "metrics = train_gapqnet(\n",
                "    model=model,\n",
                "    train_dataset=train_ds,\n",
                "    val_dataset=val_ds,\n",
                "    config=config.training,\n",
                "    gapqnet_config=config.gapqnet,\n",
                "    output_dir=output_dir,\n",
                ")\n",
                "print(\"\\n✅ Training complete!\")\n",
                "print(metrics)\n"
            ]
            cell['source'] = new_source

with open('PoseGuard_Colab.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

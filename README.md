# PoseGuard

**Real-Time Posture Monitoring and Correction for Yoga and Other Fitness Activities**

PoseGuard is a comprehensive, real-time AI system for human pose estimation, biomechanical analysis, and explainable posture correction. It targets 30+ FPS on a Tesla T4 GPU (not yet benchmarked end to end).

## Key Features

1. **Robust Pose Pipeline**: YOLO11-m for human detection coupled with RTMPose-m (SimCC decoding) for sub-pixel precision keypoint estimation.
2. **Biomechanical Engine**: Computes 57-dimensional features including joint angles, bone lengths, limb symmetry, alignment, and center of mass using anthropometric standards (de Leva, 1996).
3. **GA-PQNet (Primary Novelty)**: A Graph-Attention Posture Quality Network that predicts a continuous quality score, provides per-joint attention weights for explainability, and estimates predictive uncertainty (Aleatoric + Epistemic).
4. **ONNX Deployment**: GA-PQNet exports to ONNX with a dynamic batch size.
5. **Explainable Feedback**: A data-driven feedback engine that translates GA-PQNet attention and biomechanical deviations into natural language corrections.

## 📂 Repository Structure

```
PoseGuard/
├── configs/                  # YAML configuration files
├── data/                     # Dataset storage (Fit3D, Mendeley, etc.)
├── src/                      # Source code
│   ├── biomechanics/         # Angles, bones, CoM, symmetry, features
│   ├── data_conversion/      # Scripts to convert COCO, Fit3D, Mendeley
│   ├── deployment/           # ONNX export
│   ├── evaluation/           # mAP, PCK, Classification metrics
│   ├── feedback/             # Natural language feedback engine
│   ├── models/               # YOLO, RTMPose, GA-PQNet
│   ├── training/             # PyTorch training loops
│   └── utils/                # Config, logging, checkpointing, viz
├── tests/                    # Unit tests
├── requirements.txt          # Python dependencies
└── setup.py                  # Package installation
```

## Quick Start (Google Colab)

The easiest way to run PoseGuard is via Google Colab, taking advantage of the free T4 GPU.

1. Upload the project to Google Drive.
2. Open the provided `PoseGuard_Colab_v2.ipynb` notebook (the maintained one — it includes the Mendeley image→keypoints conversion step; `PoseGuard_Colab.ipynb` is an older, simpler variant).
3. Run the cells to install dependencies, download datasets, and start training.

## Local Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/PoseGuard.git
cd PoseGuard

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

## Model Architecture

### 1. Pose Estimation (RTMPose)
We use RTMPose-m for its excellent balance of speed and accuracy, easily sustaining 30+ FPS on a T4. The SimCC decoding treats coordinate prediction as a classification task, eliminating the need for expensive heatmap deconvolution.

### 2. Posture Quality (GA-PQNet)
- **Input**: 17-node graph with 7 features per joint (position, confidence, joint angle, bone length, neck and spine inclination), standardised per joint.
- **Layers**: Multi-head Graph Attention Networks (GAT).
- **Conditioning**: Exercise-specific gating mechanism.
- **Output**: Probability that the pose is correct (0-1), joint attention map, uncertainty.

## Datasets

PoseGuard supports multiple datasets out-of-the-box:
- **COCO-17**: For pre-training and basic pose estimation.
- **Mendeley Yoga**: 11k images of correct/incorrect yoga poses.
- **Fit3D (GHUM)**: 3D biomechanical datasets (pending access).

Use the scripts in `src/data_conversion/` to prepare these datasets.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

# Plan

## Goal

From one ordinary camera:

1. **Recognise** which of Fit3D's 37 exercises is being done.
2. **Segment** the video into reps, which also gives the count and the tempo.

The question to answer: **how well do both hold up on a person and a camera angle the system has never seen?**

## Not in scope

- **Judging good or bad form.** Fit3D and MPI-INF-3DHP have no correctness labels, and Fit3D's only trainer is in the withheld test split. Labelled data such as Fitness-AQA would be needed.
- Yoga quality scoring, which is a separate project.
- Several people in one frame, and mobile deployment.

## Evaluation rules

Fixed before any results exist. If one has to change, add the reason to the decision log.

**Splits**
- Leave one subject out: train on 7 people, test on the 8th, for all 8. Never split by frame or clip.
- For the unseen-camera test, the held-out camera is also excluded from training. The test person is still unseen.
- Choose every setting (angle, threshold, window length) using training subjects only.
- Report all 8 subject scores as well as the mean. With 8 people, one can move the average a lot.

**Rep segmentation**
- Main metric: boundary F1. A predicted boundary is a hit if it is within 25% of that clip's median rep length from a true one, matched one to one. Also report it at 10%.
- Counting: mean absolute error on random crops, never on whole clips, because 86% of clips have exactly 5 reps.
- Predictions outside the labelled range are false positives, because standing still is not a rep.

**Recognition**
- Main metric: macro F1 over 37 classes. Also report top-1 accuracy (chance is 2.7%) and the most confused pairs.

**Simple rules to beat**
- Counting: crop length divided by the median rep length of the training subjects.
- Segmentation: evenly spaced boundaries at that same rep length.

If a method can't beat these, it hasn't learned anything useful.

## Steps

### Step 1: rep baseline, no neural network — next

Uses 3D joints and camera files only, no video.

1. Load Fit3D with the joint order and camera formula in [DATA.md](DATA.md). Remove the wrong `fit3d_ghum` map and `convert_fit3d.py`.
2. Compute joint angles twice: in 3D, and in 2D after projecting into each of the 4 cameras.
3. For each exercise, use the training subjects to pick the angle and peak settings that best find the boundaries. This assumes the exercise is already known.
4. Score on the held-out subject against the simple rules above.

**Done when** there is a table of boundary F1 and crop count error for 3D angles, 2D angles per camera and the simple rules, per subject. The gap between 3D and 2D shows what a single camera costs.

**Then decide:** if 2D peaks are already close to 3D, skip a learned segmentation model. If not, the failing exercises show what one has to fix.

### Step 2: exercise recognition

Train a small temporal model on windows of 2D joint angles. Start with an MLP on window statistics and move to a 1D CNN only if it does better. Run both the unseen-person and unseen-camera tests.

**Done when** both tests have macro F1 per subject, and step 1 has been rerun using the predicted exercise instead of the true one.

### Step 3: real video

Replace projected joints with RTMPose output on the actual videos, and rerun steps 1 and 2 unchanged.

**Done when** the drop from projected to estimated joints is measured, and the full pipeline runs on a video file with its speed recorded.

### Step 4 (optional): camera-independent angles

Train a small 2D → 3D model on Fit3D, test its joint-angle error on MPI-INF-3DHP, and check whether it improves the unseen-camera results. Do this only if steps 1–3 show that camera angle is the main problem.

## Code: keep or drop

| Code | Decision |
|---|---|
| `models/pose_estimator.py`, `detector.py`, `temporal_filter.py` | Keep |
| `biomechanics/`, `evaluation/`, `utils/` | Keep |
| `data_conversion/skeleton_mapper.py` | Keep, fix the Fit3D map in step 1 |
| `data_conversion/convert_fit3d.py`, `datasets/` | Drop in step 1 |
| `models/gapqnet.py`, `training/`, `feedback/`, `deployment/`, `convert_mendeley.py`, both notebooks | Unused here. Decide after step 1 |
| `models/pipeline.py` | Rework in step 3; it is built around GA-PQNet |

## Decision log

| Date | Decision | Reason |
|---|---|---|
| 2027-01-01 | Repurpose the repo for recognition and rep segmentation | The Fit3D labels support it; they don't support form scoring |
| 2027-01-01 | Baseline before any model | In synthetic tests a plain MLP matched GA-PQNet at a fraction of the training time |
| 2027-01-02 | Don't report whole-clip counting accuracy | Always answering "5" scores 86% |
| 2027-01-02 | Ignore lens distortion | It changed projection error by 0.2 px at most |

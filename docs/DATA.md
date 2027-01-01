# Data

Facts marked **checked** were confirmed against the real files on 1–2 January 2027. Anything else is marked as unconfirmed.

## Fit3D (main dataset)

### Files

The data is in Google Drive under `Posture_Datasets/FIT3D_Dataset/train/`. Copy it to `data/fit3d/train/` with the same layout:

```
data/fit3d/train/<subject>/
    rep_ann.json                               needed for step 1
    joints3d_25/<exercise>.json                needed for step 1
    camera_parameters/<camera>/<exercise>.json needed for step 1
    videos/<camera>/<exercise>.mp4             needed from step 3
    smplx/, gpp/                               not used
```

- **Subjects:** s03, s04, s05, s07, s08, s09, s10, s11. The official test split has 3 more people, but its labels are withheld.
- **Cameras:** 50591643, 58860488, 60457274, 65906101 (checked for s03).
- **Video:** 900 × 900 at 50 fps (checked for s03 squat).

### Rep labels (checked, all 8 subjects)

`rep_ann.json` maps each exercise name to a list of frame numbers, for example `"squat": [405, 528, 663, 807, 952, 1090]`.

- Each number is a **boundary between reps**, so N numbers mean N − 1 reps. In s03's squat the knee is straight (157–178°) at every boundary and bends to 64–78° between them.
- All subjects have the same 37 exercises: 296 clips and 1,526 reps.
- A rep lasts 33 to 937 frames, with a median of 134 (0.7 s, 18.7 s and 2.7 s).
- Frames before the first boundary and after the last one are not labelled as reps.

> **Trap: the rep count is almost constant.** 256 of 296 clips (86%) have exactly 5 reps, 34 have 6 and 6 have 7. Always answering "5" scores 86%, so whole-clip counting accuracy means nothing. [PLAN.md](PLAN.md#evaluation-rules) says what to measure instead.

### Joints (checked on s03 squat)

`joints3d_25` has shape `(frames, 25, 3)`, in metres, with z pointing up. Index order:

| Index | Joint | COCO-17 index |
|---|---|---|
| 0 | pelvis | – |
| 1, 2, 3 | **left** hip, knee, ankle | 11, 13, 15 |
| 4, 5, 6 | **right** hip, knee, ankle | 12, 14, 16 |
| 7, 8 | spine, neck | – |
| 9, 10 | head, top of head | 9 → 0 (nose, approximate) |
| 11, 12, 13 | left shoulder, elbow, wrist | 5, 7, 9 |
| 14, 15, 16 | right shoulder, elbow, wrist | 6, 8, 10 |
| 17, 18 / 19, 20 | left / right foot points | – |
| 21, 22 / 23, 24 | left / right hand points | – |

There are no eyes or ears, so COCO joints 1–4 have no source.

> **Trap: both candidate maps in `skeleton_mapper.py` are wrong for this data.** Mean distance to RTMPose's 12 body joints, over 12 frames in each of two camera views:
>
> | Map | Error |
> |---|---|
> | Table above | 7.5–8.6 px |
> | `h36m_17` (legs swapped left/right) | about 36 px |
> | `fit3d_ghum` (wrong joints entirely) | about 165 px |
>
> `convert_fit3d.py` uses `fit3d_ghum`, and it also drops the depth value instead of projecting through the camera. Do not use it.

### Projecting into a camera (checked on s03 squat)

With `R` and `T` from `extrinsics`, and `f` and `c` from `intrinsics_wo_distortion`:

```python
cam = (joints - T) @ R.T                       # note: subtract T first
pixels = cam[..., :2] / cam[..., 2:] * f + c
```

- Adding lens distortion changed the error by 0.2 px at most, so it can be left out.
- Video and joints line up from frame 0. The checked videos have 1,401 frames against 1,397 joint frames, so ignore the extra frames at the end.

## MPI-INF-3DHP (optional step 4 only)

- 8 people doing 8 activities, filmed by 14 cameras, with 2D and 3D joint positions. It has no rep or form labels, and its activities differ from Fit3D's exercises.
- In Drive: `MPI_Dataset_Raw`, `mpi_converted/mpi_coco_format.json` and `mpi_inf_3dhp_test_set`.
- **Not checked:** the joint order, and the `mpi_3dhp` map in `skeleton_mapper.py`. Given the Fit3D result, verify it against video before use.

## Licences

Not confirmed for either dataset. Read both sets of terms before publishing results, releasing model weights or sharing any frames. Never commit dataset files.

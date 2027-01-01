# PoseGuard: exercise recognition and rep segmentation

Given a video from one ordinary camera, work out **which exercise** a person is doing and **where each repetition starts and ends**. Trained and tested on [Fit3D](https://fit3d.imar.ro/fit3d).

**Status (January 2027):** planning is done and step 1 (the baseline) is next. There are no results yet.

This repo used to be a yoga posture-quality scorer built around a graph network, GA-PQNet. That project was discontinued. Its pose, smoothing and joint-angle code is reused here. The rest stays only until the baseline results are in.

## Documentation

| File | Contents |
|---|---|
| [docs/PLAN.md](docs/PLAN.md) | Goal, evaluation rules, steps, and what gets kept or dropped |
| [docs/DATA.md](docs/DATA.md) | Dataset layout, joint order, camera formula, rep labels, known traps |
| [CLAUDE.md](CLAUDE.md) | Code conventions |

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest tests/ -v
```

Datasets go in `data/`, which git ignores. [docs/DATA.md](docs/DATA.md) lists the files you need; step 1 doesn't need the videos.

## Pipeline

```
video → person box → RTMPose-m (17 joints) → smoothing → joint angles ─┬→ exercise name
                                                                       └→ rep boundaries
```

Everything up to the joint angles exists. The two outputs on the right are what this project adds.

## What it does not do

It does not judge whether form is good or bad. Neither dataset has labels for that; see [docs/PLAN.md](docs/PLAN.md#not-in-scope).

"""
poseguard.utils.visualization
=============================
OpenCV-based rendering of poses, biomechanical overlays, and feedback.

Rendering is designed for real-time display (30+ FPS) with minimal
allocation overhead.  All colours use BGR ordering for OpenCV.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ── Colour Palette (BGR) ────────────────────────────────────────────

COLORS = {
    "skeleton": (0, 255, 128),       # Green
    "keypoint": (0, 200, 255),       # Amber
    "keypoint_low_conf": (0, 0, 200),  # Red — low confidence
    "bbox": (255, 200, 0),           # Cyan-ish
    "angle_good": (0, 200, 0),       # Green
    "angle_warn": (0, 180, 255),     # Orange
    "angle_bad": (0, 0, 255),        # Red
    "text_bg": (40, 40, 40),         # Dark grey
    "quality_good": (0, 200, 0),
    "quality_mid": (0, 180, 255),
    "quality_bad": (0, 0, 255),
    "feedback_bg": (30, 30, 30),
}

# COCO-17 skeleton connectivity
COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),         # Head
    (5, 6),                                    # Shoulders
    (5, 7), (7, 9),                            # Left arm
    (6, 8), (8, 10),                           # Right arm
    (5, 11), (6, 12),                          # Torso
    (11, 12),                                  # Hips
    (11, 13), (13, 15),                        # Left leg
    (12, 14), (14, 16),                        # Right leg
]

# Per-limb colours for visual clarity
LIMB_COLORS_BGR = [
    (255, 100, 100),  # 0-1  nose-leye
    (100, 100, 255),  # 0-2  nose-reye
    (255, 100, 100),  # 1-3  leye-lear
    (100, 100, 255),  # 2-4  reye-rear
    (200, 200, 0),    # 5-6  shoulders
    (255, 150, 50),   # 5-7  lshoulder-lelbow
    (255, 150, 50),   # 7-9  lelbow-lwrist
    (50, 150, 255),   # 6-8  rshoulder-relbow
    (50, 150, 255),   # 8-10 relbow-rwrist
    (255, 200, 100),  # 5-11 lshoulder-lhip
    (100, 200, 255),  # 6-12 rshoulder-rhip
    (200, 200, 0),    # 11-12 hips
    (255, 200, 100),  # 11-13 lhip-lknee
    (255, 200, 100),  # 13-15 lknee-lankle
    (100, 200, 255),  # 12-14 rhip-rknee
    (100, 200, 255),  # 14-16 rknee-rankle
]


def draw_skeleton(
    img: np.ndarray,
    keypoints: np.ndarray,
    conf_threshold: float = 0.3,
    line_thickness: int = 2,
    point_radius: int = 4,
) -> np.ndarray:
    """
    Draw the COCO-17 skeleton on an image.

    Parameters
    ----------
    img : np.ndarray
        BGR image (H, W, 3).
    keypoints : np.ndarray
        Shape (17, 3) — [x, y, confidence] per keypoint.
    conf_threshold : float
        Minimum confidence to draw a keypoint / limb.
    line_thickness : int
        Skeleton line thickness in pixels.
    point_radius : int
        Keypoint circle radius in pixels.

    Returns
    -------
    np.ndarray
        Annotated image (same array, modified in-place).
    """
    canvas = img.copy()
    kps = keypoints  # (17, 3)

    # Draw limbs
    for idx, (i, j) in enumerate(COCO_SKELETON):
        if kps[i, 2] >= conf_threshold and kps[j, 2] >= conf_threshold:
            pt1 = (int(kps[i, 0]), int(kps[i, 1]))
            pt2 = (int(kps[j, 0]), int(kps[j, 1]))
            color = LIMB_COLORS_BGR[idx] if idx < len(LIMB_COLORS_BGR) else COLORS["skeleton"]
            cv2.line(canvas, pt1, pt2, color, line_thickness, cv2.LINE_AA)

    # Draw keypoints
    for i in range(kps.shape[0]):
        if kps[i, 2] >= conf_threshold:
            pt = (int(kps[i, 0]), int(kps[i, 1]))
            color = COLORS["keypoint"] if kps[i, 2] >= 0.5 else COLORS["keypoint_low_conf"]
            cv2.circle(canvas, pt, point_radius, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, point_radius, (255, 255, 255), 1, cv2.LINE_AA)

    return canvas


def draw_bbox(
    img: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str = "",
    confidence: float = 1.0,
    color: Tuple[int, int, int] = COLORS["bbox"],
    thickness: int = 2,
) -> np.ndarray:
    """Draw a bounding box with an optional label."""
    canvas = img.copy()
    x1, y1, x2, y2 = bbox
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

    if label:
        text = f"{label} {confidence:.2f}" if confidence < 1.0 else label
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            canvas, text, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )

    return canvas


def draw_angle(
    img: np.ndarray,
    vertex: Tuple[int, int],
    angle_deg: float,
    target_deg: float,
    tolerance: float = 15.0,
    radius: int = 30,
) -> np.ndarray:
    """
    Draw an angle arc at a joint vertex, colour-coded by deviation.

    Parameters
    ----------
    vertex : (x, y)
        Position of the joint where the angle is measured.
    angle_deg : float
        Current angle in degrees.
    target_deg : float
        Target (reference) angle in degrees.
    tolerance : float
        Maximum acceptable deviation before marking as bad.
    """
    canvas = img.copy()
    deviation = abs(angle_deg - target_deg)

    if deviation <= tolerance * 0.5:
        color = COLORS["angle_good"]
    elif deviation <= tolerance:
        color = COLORS["angle_warn"]
    else:
        color = COLORS["angle_bad"]

    # Draw arc indicator
    cv2.ellipse(
        canvas, vertex, (radius, radius),
        0, -angle_deg / 2, angle_deg / 2,
        color, 2, cv2.LINE_AA,
    )

    # Draw angle text
    text = f"{angle_deg:.0f}°"
    offset = (vertex[0] + radius + 5, vertex[1] - 5)
    cv2.putText(canvas, text, offset, cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

    return canvas


def draw_quality_bar(
    img: np.ndarray,
    quality_score: float,
    position: Tuple[int, int] = (20, 30),
    bar_width: int = 200,
    bar_height: int = 20,
) -> np.ndarray:
    """
    Draw a horizontal quality bar (0 = bad, 1 = perfect).

    The bar is colour-graded from red → orange → green.
    """
    canvas = img.copy()
    x, y = position

    # Background
    cv2.rectangle(canvas, (x, y), (x + bar_width, y + bar_height), COLORS["text_bg"], -1)

    # Filled portion
    fill_w = int(bar_width * quality_score)
    if quality_score >= 0.75:
        fill_color = COLORS["quality_good"]
    elif quality_score >= 0.5:
        fill_color = COLORS["quality_mid"]
    else:
        fill_color = COLORS["quality_bad"]

    cv2.rectangle(canvas, (x, y), (x + fill_w, y + bar_height), fill_color, -1)

    # Border
    cv2.rectangle(canvas, (x, y), (x + bar_width, y + bar_height), (200, 200, 200), 1)

    # Label
    label = f"Quality: {quality_score:.0%}"
    cv2.putText(
        canvas, label, (x + bar_width + 10, y + bar_height - 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
    )

    return canvas


def draw_feedback_panel(
    img: np.ndarray,
    feedback_items: List[Dict],
    panel_width: int = 350,
    alpha: float = 0.7,
) -> np.ndarray:
    """
    Draw a semi-transparent feedback panel on the right side of the image.

    Parameters
    ----------
    feedback_items : list of dict
        Each dict has keys: 'joint', 'severity', 'correction'.
    panel_width : int
        Width of the feedback panel in pixels.
    alpha : float
        Panel transparency (0 = fully transparent, 1 = fully opaque).
    """
    canvas = img.copy()
    h, w = canvas.shape[:2]

    # Create semi-transparent panel
    overlay = canvas.copy()
    panel_x = w - panel_width - 10
    panel_y = 10
    panel_h = min(40 + len(feedback_items) * 55, h - 20)

    cv2.rectangle(overlay, (panel_x, panel_y), (w - 10, panel_y + panel_h), COLORS["feedback_bg"], -1)
    cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)

    # Title
    cv2.putText(
        canvas, "Corrections", (panel_x + 10, panel_y + 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
    )

    # Feedback items
    y_offset = panel_y + 50
    for item in feedback_items:
        severity = item.get("severity", 0.5)
        if severity >= 0.7:
            dot_color = COLORS["angle_bad"]
        elif severity >= 0.4:
            dot_color = COLORS["angle_warn"]
        else:
            dot_color = COLORS["angle_good"]

        # Severity dot
        cv2.circle(canvas, (panel_x + 15, y_offset), 5, dot_color, -1)

        # Joint name
        joint_text = item.get("joint", "unknown")
        cv2.putText(
            canvas, joint_text, (panel_x + 28, y_offset + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA,
        )

        # Correction text (wrapped)
        correction = item.get("correction", "")
        if len(correction) > 40:
            correction = correction[:37] + "..."
        cv2.putText(
            canvas, correction, (panel_x + 15, y_offset + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1, cv2.LINE_AA,
        )

        y_offset += 55

    return canvas


def draw_attention_heatmap(
    img: np.ndarray,
    keypoints: np.ndarray,
    attention_weights: np.ndarray,
    radius: int = 25,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Overlay attention-weight heatmap on joints for explainability.

    Joints with higher attention weights (more responsible for quality
    degradation) are shown with larger, redder circles.

    Parameters
    ----------
    attention_weights : np.ndarray
        Shape (17,) — normalised attention per keypoint from GA-PQNet.
    """
    canvas = img.copy()
    overlay = canvas.copy()

    # Normalise attention to [0, 1]
    if attention_weights.max() > 0:
        attn_norm = attention_weights / attention_weights.max()
    else:
        attn_norm = attention_weights

    for i in range(keypoints.shape[0]):
        if keypoints[i, 2] < 0.3:
            continue

        w = float(attn_norm[i])
        pt = (int(keypoints[i, 0]), int(keypoints[i, 1]))
        r = int(radius * (0.3 + 0.7 * w))  # Scale radius by attention

        # Colour: green (low attention) → red (high attention)
        green = int(255 * (1 - w))
        red = int(255 * w)
        color = (0, green, red)

        cv2.circle(overlay, pt, r, color, -1, cv2.LINE_AA)

    cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)
    return canvas

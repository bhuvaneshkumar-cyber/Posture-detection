"""
poseguard.feedback.feedback_engine
==================================
Explainable corrective feedback engine.

Design Philosophy
-----------------
This engine is DATA-DRIVEN, not rule-based.  It uses:
  1. GA-PQNet attention weights → identify responsible joints.
  2. Reference pose deviation → compute correction direction.
  3. Biomechanical feature deltas → compute correction magnitude.

The engine generates structured feedback that explains:
  - WHY posture is incorrect (quality score + contributing factors).
  - WHAT joints are responsible (attention-weighted ranking).
  - HOW to correct them (directional guidance + magnitude).

Template Bank
-------------
Instead of hardcoding per-exercise rules, we use a template bank
indexed by (joint, deviation_direction, severity).  This is
extensible to new exercises without code changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..biomechanics.angles import compute_all_joint_angles, ANGLE_NAMES
from ..data_conversion.skeleton_mapper import COCO_KEYPOINT_NAMES


# ── Correction Template Bank ───────────────────────────────────────

@dataclass
class CorrectionTemplate:
    """Template for generating natural-language correction."""
    joint: str
    direction: str        # 'extend', 'flex', 'abduct', 'adduct', 'rotate_in', 'rotate_out'
    severity: str         # 'mild', 'moderate', 'severe'
    template: str         # Format string with {angle_delta} placeholder


# Joint-specific correction templates
CORRECTION_TEMPLATES: Dict[str, Dict[str, List[CorrectionTemplate]]] = {
    "left_elbow": {
        "extend": [
            CorrectionTemplate("left elbow", "extend", "mild",
                              "Slightly straighten your left arm by about {angle_delta:.0f}°"),
            CorrectionTemplate("left elbow", "extend", "moderate",
                              "Extend your left elbow more — about {angle_delta:.0f}° needed"),
            CorrectionTemplate("left elbow", "extend", "severe",
                              "Your left arm needs significant straightening ({angle_delta:.0f}°)"),
        ],
        "flex": [
            CorrectionTemplate("left elbow", "flex", "mild",
                              "Bend your left elbow slightly, about {angle_delta:.0f}° more"),
            CorrectionTemplate("left elbow", "flex", "moderate",
                              "Increase left elbow bend by approximately {angle_delta:.0f}°"),
            CorrectionTemplate("left elbow", "flex", "severe",
                              "Your left arm needs much more bend ({angle_delta:.0f}°)"),
        ],
    },
    "right_elbow": {
        "extend": [
            CorrectionTemplate("right elbow", "extend", "mild",
                              "Slightly straighten your right arm ({angle_delta:.0f}°)"),
            CorrectionTemplate("right elbow", "extend", "moderate",
                              "Extend your right elbow more — about {angle_delta:.0f}°"),
            CorrectionTemplate("right elbow", "extend", "severe",
                              "Your right arm needs significant straightening ({angle_delta:.0f}°)"),
        ],
        "flex": [
            CorrectionTemplate("right elbow", "flex", "mild",
                              "Bend your right elbow slightly ({angle_delta:.0f}°)"),
            CorrectionTemplate("right elbow", "flex", "moderate",
                              "Increase right elbow bend by ~{angle_delta:.0f}°"),
            CorrectionTemplate("right elbow", "flex", "severe",
                              "Your right arm needs much more bend ({angle_delta:.0f}°)"),
        ],
    },
    "left_shoulder": {
        "extend": [
            CorrectionTemplate("left shoulder", "extend", "mild",
                              "Raise your left arm slightly ({angle_delta:.0f}°)"),
            CorrectionTemplate("left shoulder", "extend", "moderate",
                              "Open your left shoulder more — about {angle_delta:.0f}°"),
            CorrectionTemplate("left shoulder", "extend", "severe",
                              "Significantly raise/open your left shoulder ({angle_delta:.0f}°)"),
        ],
        "flex": [
            CorrectionTemplate("left shoulder", "flex", "mild",
                              "Lower your left arm slightly ({angle_delta:.0f}°)"),
            CorrectionTemplate("left shoulder", "flex", "moderate",
                              "Bring your left arm closer to your body ({angle_delta:.0f}°)"),
            CorrectionTemplate("left shoulder", "flex", "severe",
                              "Your left arm is too high — lower it by {angle_delta:.0f}°"),
        ],
    },
    "right_shoulder": {
        "extend": [
            CorrectionTemplate("right shoulder", "extend", "mild",
                              "Raise your right arm slightly ({angle_delta:.0f}°)"),
            CorrectionTemplate("right shoulder", "extend", "moderate",
                              "Open your right shoulder more — about {angle_delta:.0f}°"),
            CorrectionTemplate("right shoulder", "extend", "severe",
                              "Significantly raise/open your right shoulder ({angle_delta:.0f}°)"),
        ],
        "flex": [
            CorrectionTemplate("right shoulder", "flex", "mild",
                              "Lower your right arm slightly ({angle_delta:.0f}°)"),
            CorrectionTemplate("right shoulder", "flex", "moderate",
                              "Bring your right arm closer to body ({angle_delta:.0f}°)"),
            CorrectionTemplate("right shoulder", "flex", "severe",
                              "Your right arm is too high — lower it by {angle_delta:.0f}°"),
        ],
    },
    "left_hip": {
        "extend": [
            CorrectionTemplate("left hip", "extend", "mild",
                              "Open your left hip angle slightly ({angle_delta:.0f}°)"),
            CorrectionTemplate("left hip", "extend", "moderate",
                              "Extend your left hip — stand/lean more upright ({angle_delta:.0f}°)"),
            CorrectionTemplate("left hip", "extend", "severe",
                              "Your left hip needs significant extension ({angle_delta:.0f}°)"),
        ],
        "flex": [
            CorrectionTemplate("left hip", "flex", "mild",
                              "Bend at your left hip slightly more ({angle_delta:.0f}°)"),
            CorrectionTemplate("left hip", "flex", "moderate",
                              "Increase your left hip flexion by ~{angle_delta:.0f}°"),
            CorrectionTemplate("left hip", "flex", "severe",
                              "You need a much deeper left hip bend ({angle_delta:.0f}°)"),
        ],
    },
    "right_hip": {
        "extend": [
            CorrectionTemplate("right hip", "extend", "mild",
                              "Open your right hip slightly ({angle_delta:.0f}°)"),
            CorrectionTemplate("right hip", "extend", "moderate",
                              "Extend your right hip more ({angle_delta:.0f}°)"),
            CorrectionTemplate("right hip", "extend", "severe",
                              "Your right hip needs significant extension ({angle_delta:.0f}°)"),
        ],
        "flex": [
            CorrectionTemplate("right hip", "flex", "mild",
                              "Bend at your right hip slightly ({angle_delta:.0f}°)"),
            CorrectionTemplate("right hip", "flex", "moderate",
                              "Increase right hip flexion ({angle_delta:.0f}°)"),
            CorrectionTemplate("right hip", "flex", "severe",
                              "You need a deeper right hip bend ({angle_delta:.0f}°)"),
        ],
    },
    "left_knee": {
        "extend": [
            CorrectionTemplate("left knee", "extend", "mild",
                              "Straighten your left knee slightly ({angle_delta:.0f}°)"),
            CorrectionTemplate("left knee", "extend", "moderate",
                              "Extend your left leg more — about {angle_delta:.0f}°"),
            CorrectionTemplate("left knee", "extend", "severe",
                              "Your left knee is too bent — straighten by {angle_delta:.0f}°"),
        ],
        "flex": [
            CorrectionTemplate("left knee", "flex", "mild",
                              "Bend your left knee slightly ({angle_delta:.0f}°)"),
            CorrectionTemplate("left knee", "flex", "moderate",
                              "Increase left knee bend by ~{angle_delta:.0f}°"),
            CorrectionTemplate("left knee", "flex", "severe",
                              "You need a much deeper left knee bend ({angle_delta:.0f}°)"),
        ],
    },
    "right_knee": {
        "extend": [
            CorrectionTemplate("right knee", "extend", "mild",
                              "Straighten your right knee slightly ({angle_delta:.0f}°)"),
            CorrectionTemplate("right knee", "extend", "moderate",
                              "Extend your right leg more ({angle_delta:.0f}°)"),
            CorrectionTemplate("right knee", "extend", "severe",
                              "Your right knee is too bent — straighten by {angle_delta:.0f}°"),
        ],
        "flex": [
            CorrectionTemplate("right knee", "flex", "mild",
                              "Bend your right knee slightly ({angle_delta:.0f}°)"),
            CorrectionTemplate("right knee", "flex", "moderate",
                              "Increase right knee bend ({angle_delta:.0f}°)"),
            CorrectionTemplate("right knee", "flex", "severe",
                              "You need a deeper right knee bend ({angle_delta:.0f}°)"),
        ],
    },
}

# Alignment-specific templates
ALIGNMENT_TEMPLATES = {
    "hip": {
        "positive": "Your hips are tilted — lower your right hip by {delta:.0f}°",
        "negative": "Your hips are tilted — lower your left hip by {delta:.0f}°",
    },
    "shoulder": {
        "positive": "Your shoulders are uneven — lower your right shoulder by {delta:.0f}°",
        "negative": "Your shoulders are uneven — lower your left shoulder by {delta:.0f}°",
    },
    "spine": {
        "forward": "You're leaning forward — straighten your spine by {delta:.0f}°",
        "backward": "You're leaning backward — bring your torso forward by {delta:.0f}°",
    },
}


@dataclass
class FeedbackItem:
    """A single feedback correction."""
    joint: str
    severity: float          # 0–1 from attention weight
    current_angle: float     # Current angle in degrees
    target_angle: float      # Reference angle in degrees
    angle_delta: float       # Correction needed
    direction: str           # 'extend', 'flex', etc.
    correction: str          # Natural language instruction
    keypoint_index: int      # COCO-17 index of the responsible joint


@dataclass
class PostureFeedback:
    """Complete feedback for a single frame."""
    quality_score: float
    confidence: float          # 1 − uncertainty
    exercise_name: str
    issues: List[FeedbackItem] = field(default_factory=list)
    alignment_issues: List[str] = field(default_factory=list)
    overall_summary: str = ""


class FeedbackEngine:
    """
    Explainable posture feedback generator.

    Uses GA-PQNet attention weights and biomechanical features
    to produce structured, actionable corrections.

    Parameters
    ----------
    severity_threshold : float
        Minimum attention weight × angle deviation to report.
    max_issues : int
        Maximum number of correction items to report per frame.
    alignment_tolerance : float
        Maximum acceptable hip/shoulder tilt in degrees.
    """

    def __init__(
        self,
        severity_threshold: float = 0.1,
        max_issues: int = 3,
        alignment_tolerance: float = 8.0,
    ) -> None:
        self.severity_threshold = severity_threshold
        self.max_issues = max_issues
        self.alignment_tolerance = alignment_tolerance

        # Map angle names to keypoint vertex indices
        self._angle_to_vertex: Dict[str, int] = {
            "left_elbow": 7,
            "right_elbow": 8,
            "left_shoulder": 5,
            "right_shoulder": 6,
            "left_hip": 11,
            "right_hip": 12,
            "left_knee": 13,
            "right_knee": 14,
        }

    def generate_feedback(
        self,
        current_keypoints: np.ndarray,
        reference_keypoints: np.ndarray,
        attention_weights: np.ndarray,
        quality_score: float,
        uncertainty: float,
        exercise_name: str = "unknown",
    ) -> PostureFeedback:
        """
        Generate explainable posture feedback.

        Parameters
        ----------
        current_keypoints : np.ndarray (17, 3)
        reference_keypoints : np.ndarray (17, 3)
            Expert/template keypoints for the current exercise.
        attention_weights : np.ndarray (17,)
            From GA-PQNet — per-joint importance.
        quality_score : float
            Overall quality ∈ [0, 1].
        uncertainty : float
            Prediction uncertainty.
        exercise_name : str
            Name of the current exercise.

        Returns
        -------
        PostureFeedback
        """
        feedback = PostureFeedback(
            quality_score=quality_score,
            confidence=max(0.0, 1.0 - uncertainty),
            exercise_name=exercise_name,
        )

        # Skip feedback if quality is excellent
        if quality_score >= 0.9:
            feedback.overall_summary = "Excellent form! Keep it up."
            return feedback

        # Compute angle deviations
        current_angles = compute_all_joint_angles(current_keypoints)
        reference_angles = compute_all_joint_angles(reference_keypoints)

        issues: List[FeedbackItem] = []

        for angle_name in ANGLE_NAMES[:8]:  # Skip special angles
            curr = current_angles.get(angle_name, float("nan"))
            ref = reference_angles.get(angle_name, float("nan"))

            if np.isnan(curr) or np.isnan(ref):
                continue

            delta = ref - curr  # Positive = need to extend
            abs_delta = abs(delta)

            if abs_delta < 5.0:  # Below threshold of significance
                continue

            # Get attention weight for the vertex joint
            vertex_idx = self._angle_to_vertex.get(angle_name, -1)
            if vertex_idx < 0:
                continue
            attn = float(attention_weights[vertex_idx])

            # Compute severity = attention × normalised deviation
            severity = attn * min(abs_delta / 45.0, 1.0)

            if severity < self.severity_threshold:
                continue

            # Determine direction
            direction = "extend" if delta > 0 else "flex"

            # Get correction template
            correction_text = self._get_correction_text(
                angle_name, direction, abs_delta
            )

            issues.append(FeedbackItem(
                joint=angle_name.replace("_", " "),
                severity=severity,
                current_angle=curr,
                target_angle=ref,
                angle_delta=abs_delta,
                direction=direction,
                correction=correction_text,
                keypoint_index=vertex_idx,
            ))

        # Sort by severity (most important first)
        issues.sort(key=lambda x: x.severity, reverse=True)
        feedback.issues = issues[:self.max_issues]

        # Check alignment
        feedback.alignment_issues = self._check_alignment(current_keypoints)

        # Generate summary
        feedback.overall_summary = self._generate_summary(feedback)

        return feedback

    def _get_correction_text(
        self,
        angle_name: str,
        direction: str,
        abs_delta: float,
    ) -> str:
        """Look up the appropriate correction template."""
        templates = CORRECTION_TEMPLATES.get(angle_name, {}).get(direction, [])

        if not templates:
            return f"Adjust your {angle_name.replace('_', ' ')} by {abs_delta:.0f}°"

        # Select severity-appropriate template
        if abs_delta < 15:
            severity = "mild"
        elif abs_delta < 30:
            severity = "moderate"
        else:
            severity = "severe"

        for t in templates:
            if t.severity == severity:
                return t.template.format(angle_delta=abs_delta)

        # Fallback to first template
        return templates[0].template.format(angle_delta=abs_delta)

    def _check_alignment(self, keypoints: np.ndarray) -> List[str]:
        """Check hip and shoulder alignment."""
        from ..biomechanics.symmetry import (
            compute_hip_alignment,
            compute_shoulder_alignment,
        )
        from ..biomechanics.angles import _compute_spinal_inclination

        issues: List[str] = []

        hip_align = compute_hip_alignment(keypoints)
        if not np.isnan(hip_align) and abs(hip_align) > self.alignment_tolerance:
            direction = "positive" if hip_align > 0 else "negative"
            template = ALIGNMENT_TEMPLATES["hip"][direction]
            issues.append(template.format(delta=abs(hip_align)))

        shoulder_align = compute_shoulder_alignment(keypoints)
        if not np.isnan(shoulder_align) and abs(shoulder_align) > self.alignment_tolerance:
            direction = "positive" if shoulder_align > 0 else "negative"
            template = ALIGNMENT_TEMPLATES["shoulder"][direction]
            issues.append(template.format(delta=abs(shoulder_align)))

        return issues

    def _generate_summary(self, feedback: PostureFeedback) -> str:
        """Generate an overall feedback summary."""
        q = feedback.quality_score
        n_issues = len(feedback.issues)

        if q >= 0.85:
            prefix = "Good form overall."
        elif q >= 0.65:
            prefix = "Decent form, but some corrections needed."
        elif q >= 0.45:
            prefix = "Several posture issues detected."
        else:
            prefix = "Significant form corrections needed."

        if n_issues == 0 and not feedback.alignment_issues:
            return prefix

        top_joint = feedback.issues[0].joint if feedback.issues else ""
        suffix = f" Focus on your {top_joint}." if top_joint else ""

        return prefix + suffix

"""
poseguard.models.gapqnet
========================
GA-PQNet: Graph-Attention Posture Quality Network.

PRIMARY NOVEL CONTRIBUTION
--------------------------
GA-PQNet operates on the skeleton graph to produce:
  1. A continuous posture quality score q ∈ [0, 1].
  2. Per-joint attention weights α ∈ ℝ^17 for explainability.
  3. Uncertainty estimate combining aleatoric + epistemic variance.

Architecture
------------
  Skeleton Graph (17 nodes, biomech-enriched features)
    → GAT Layer 1 (4-head, 128 dim)
    → GAT Layer 2 (4-head, 128 dim)
    → Exercise-Conditioned Attention
    → Attention-weighted readout: quality + per-joint attention

Design Philosophy
-----------------
Why a GNN instead of an MLP?
  - A skeleton IS a graph.  Ignoring topology discards structural
    inductive bias (which joints are connected).
  - GAT's attention mechanism directly provides per-joint importance
    (explainability for free).
  - Exercise conditioning allows the network to learn which joints
    matter for each exercise type.

Why uncertainty estimation?
  - Aleatoric: ambiguity in the label, p(1 − p) of the predicted score.
  - Epistemic: captures model uncertainty (MC Dropout).
  - Critical for safety: uncertain predictions trigger fallback
    to manual review rather than false confidence.

References
----------
- Veličković et al., "Graph Attention Networks," ICLR 2018.
- Kendall & Gal, "What Uncertainties Do We Need?," NeurIPS 2017.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GraphAttentionLayer(nn.Module):
    """
    Single-head Graph Attention layer (Veličković et al., ICLR 2018).

    Computes attention-weighted message passing:
        h'_i = σ( Σ_j α_ij W h_j )

    where α_ij = softmax_j( LeakyReLU( a^T [Wh_i || Wh_j] ) )

    Parameters
    ----------
    in_features : int
        Input feature dimension per node.
    out_features : int
        Output feature dimension per node.
    dropout : float
        Dropout rate on attention coefficients.
    alpha : float
        LeakyReLU negative slope.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dropout: float = 0.2,
        alpha: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Linear(2 * out_features, 1, bias=False)

        self.leaky_relu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a.weight)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Node features, shape (B, N, F_in).
        adj : torch.Tensor
            Adjacency matrix, shape (N, N) or (B, N, N).

        Returns
        -------
        h : torch.Tensor
            Updated features, shape (B, N, F_out).
        attention : torch.Tensor
            Attention coefficients, shape (B, N, N).
        """
        B, N, _ = x.shape

        # Linear transformation
        Wh = self.W(x)  # (B, N, F_out)

        # a^T [Wh_i || Wh_j] splits into a_i^T Wh_i + a_j^T Wh_j, which avoids
        # materialising every (i, j) feature pair.
        a_i, a_j = self.a.weight.chunk(2, dim=1)  # (1, F_out) each
        e = Wh @ a_i.T + (Wh @ a_j.T).transpose(1, 2)  # (B, N, N)
        e = self.leaky_relu(e)

        # Mask non-adjacent pairs with large negative value
        if adj.dim() == 2:
            adj = adj.unsqueeze(0)  # (1, N, N)
        mask = (adj == 0)
        e = e.masked_fill(mask, float("-inf"))

        # Softmax over neighbours
        attention = F.softmax(e, dim=-1)  # (B, N, N)
        attention = torch.nan_to_num(attention, nan=0.0)  # Handle all-masked rows
        attention = self.dropout(attention)

        # Aggregate
        h = torch.bmm(attention, Wh)  # (B, N, F_out)

        return h, attention


class MultiHeadGAT(nn.Module):
    """
    Multi-head Graph Attention layer.

    Concatenates (or averages) outputs from multiple attention heads.

    Parameters
    in_features : int
        Input dimension.
    out_features : int
        Output dimension per head.
    num_heads : int
        Number of attention heads.
    dropout : float
        Attention dropout.
    concat : bool
        If True, concatenate heads (output = num_heads * out_features).
        If False, average heads (output = out_features).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 4,
        dropout: float = 0.2,
        concat: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.concat = concat

        self.heads = nn.ModuleList([
            GraphAttentionLayer(in_features, out_features, dropout)
            for _ in range(num_heads)
        ])

        self.norm = nn.LayerNorm(
            out_features * num_heads if concat else out_features
        )

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        h : (B, N, F_out * num_heads) if concat, else (B, N, F_out)
        attention : (B, num_heads, N, N) — per-head attention.
        """
        head_outputs = []
        head_attentions = []

        for head in self.heads:
            h, attn = head(x, adj)
            head_outputs.append(h)
            head_attentions.append(attn)

        if self.concat:
            h = torch.cat(head_outputs, dim=-1)  # (B, N, F_out * H)
        else:
            h = torch.stack(head_outputs, dim=0).mean(dim=0)  # (B, N, F_out)

        h = self.norm(h)
        h = F.elu(h)

        attention = torch.stack(head_attentions, dim=1)  # (B, H, N, N)

        return h, attention


class ExerciseConditionedAttention(nn.Module):
    """
    Exercise-conditioned attention gate.

    Learns which joints are important for each exercise type.
    The exercise embedding modulates per-joint features via a
    gating mechanism:

        gate_j = σ( W_gate @ [h_j || e_exercise] )
        h'_j   = gate_j * h_j

    This is the key to exercise-specific explainability.
    """

    def __init__(
        self,
        node_dim: int,
        exercise_embed_dim: int,
        num_exercises: int,
        num_keypoints: int = 17,
    ) -> None:
        super().__init__()
        self.exercise_embedding = nn.Embedding(num_exercises, exercise_embed_dim)
        self.gate = nn.Sequential(
            nn.Linear(node_dim + exercise_embed_dim, node_dim),
            nn.Sigmoid(),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        exercise_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        node_features : (B, N, D)
        exercise_ids : (B,) — integer exercise class IDs.

        Returns
        -------
        gated_features : (B, N, D)
        gate_values : (B, N) — interpretable gate per joint.
        """
        B, N, D = node_features.shape

        # Get exercise embedding and expand to all joints
        ex_embed = self.exercise_embedding(exercise_ids)  # (B, E)
        ex_embed = ex_embed.unsqueeze(1).expand(-1, N, -1)  # (B, N, E)

        # Compute gate
        combined = torch.cat([node_features, ex_embed], dim=-1)  # (B, N, D+E)
        gate_values = self.gate(combined)  # (B, N, D)

        # Apply gate
        gated = node_features * gate_values  # (B, N, D)

        # Per-joint gate importance (mean across feature dim)
        gate_importance = gate_values.mean(dim=-1)  # (B, N)

        return gated, gate_importance


class GAPQNet(nn.Module):
    """
    Graph-Attention Posture Quality Network.

    The primary novel contribution of PoseGuard.

    Parameters
    ----------
    num_keypoints : int
        Number of skeleton keypoints (17 for COCO).
    node_feature_dim : int
        Input feature dimension per node.
    hidden_dim : int
        Hidden dimension in GAT layers.
    num_heads : int
        Number of attention heads per GAT layer.
    num_gat_layers : int
        Number of stacked GAT layers.
    num_exercises : int
        Number of exercise classes.
    exercise_embed_dim : int
        Exercise embedding dimension.
    dropout : float
        Dropout rate.
    mc_dropout_samples : int
        Number of MC Dropout forward passes for epistemic uncertainty.
    """

    def __init__(
        self,
        num_keypoints: int = 17,
        node_feature_dim: int = 7,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_gat_layers: int = 2,
        num_exercises: int = 10,
        exercise_embed_dim: int = 32,
        dropout: float = 0.2,
        mc_dropout_samples: int = 10,
    ) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints
        self.mc_dropout_samples = mc_dropout_samples

        # Per-joint, per-feature input statistics (see fit_normalizer). Buffers,
        # so they travel with checkpoints and the ONNX export.
        self.register_buffer("feature_mean", torch.zeros(num_keypoints, node_feature_dim))
        self.register_buffer("feature_std", torch.ones(num_keypoints, node_feature_dim))

        # Node feature projection
        self.input_proj = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
        )

        # Stacked GAT layers
        self.gat_layers = nn.ModuleList()
        for i in range(num_gat_layers):
            in_dim = hidden_dim if i == 0 else hidden_dim * num_heads
            self.gat_layers.append(
                MultiHeadGAT(
                    in_features=in_dim,
                    out_features=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    concat=True,
                )
            )

        # Exercise-conditioned attention
        gat_out_dim = hidden_dim * num_heads
        self.exercise_attention = ExerciseConditionedAttention(
            node_dim=gat_out_dim,
            exercise_embed_dim=exercise_embed_dim,
            num_exercises=num_exercises,
            num_keypoints=num_keypoints,
        )

        # Graph-level readout
        self.readout = nn.Sequential(
            nn.Linear(gat_out_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
        )

        # ── Multi-Task Heads ────────────────────────────────────
        # Quality score head
        self.quality_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Per-joint attention head (for explainability)
        self.joint_attention_head = nn.Sequential(
            nn.Linear(gat_out_dim, 1),
        )

    @torch.no_grad()
    def fit_normalizer(self, node_features: torch.Tensor) -> None:
        """
        Set the input statistics from training data, shape (N, 17, F).

        Not optional in practice: a fault moves a joint by a few percent of
        the body box, which is invisible next to the between-joint offsets.
        Without this the network does not get past chance.
        """
        self.feature_mean.copy_(node_features.mean(dim=0))
        # Floor keeps near-constant features from amplifying noise.
        self.feature_std.copy_(node_features.std(dim=0, unbiased=False).clamp(min=0.02))

    def forward(
        self,
        node_features: torch.Tensor,
        adj: torch.Tensor,
        exercise_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Parameters
        ----------
        node_features : (B, 17, F)
            Per-node features (coordinates + biomechanical).
        adj : (17, 17) or (B, 17, 17)
            Skeleton adjacency matrix.
        exercise_ids : (B,)
            Exercise class IDs.

        Returns
        -------
        dict with keys:
            'quality_score' : (B, 1) — posture quality ∈ [0, 1]
            'quality_logit' : (B, 1) — the same before the sigmoid
            'joint_attention' : (B, 17) — per-joint importance
            'aleatoric_uncertainty' : (B, 1) — data uncertainty
            'gat_attention' : (B, H, N, N) — raw GAT attention
            'exercise_gate' : (B, 17) — exercise-conditioned gate
        """
        B = node_features.shape[0]

        # Standardise; the clamp bounds poses unlike anything in training.
        x = ((node_features - self.feature_mean) / self.feature_std).clamp(-5.0, 5.0)

        # Project input features
        x = self.input_proj(x)  # (B, 17, hidden_dim)

        # GAT layers
        gat_attention = None
        for gat_layer in self.gat_layers:
            x, gat_attention = gat_layer(x, adj)

        # Exercise-conditioned attention
        x, exercise_gate = self.exercise_attention(x, exercise_ids)

        # Per-joint attention (explainability)
        joint_attn_logits = self.joint_attention_head(x).squeeze(-1)  # (B, 17)
        joint_attention = F.softmax(joint_attn_logits, dim=-1)

        # Graph-level readout (attention-weighted mean pooling)
        # Weight nodes by their attention
        x_weighted = x * joint_attention.unsqueeze(-1)  # (B, 17, D)
        graph_repr = x_weighted.sum(dim=1)  # (B, D)

        # Readout MLP
        graph_repr = self.readout(graph_repr)  # (B, hidden_dim)

        # Multi-task heads
        quality_logit = self.quality_head(graph_repr)  # (B, 1)
        quality_score = torch.sigmoid(quality_logit)
        # Labels are correct/incorrect, so the score is P(correct) and its
        # data uncertainty is the Bernoulli variance; no extra head needed.
        aleatoric_unc = quality_score * (1.0 - quality_score)

        return {
            "quality_score": quality_score,
            "quality_logit": quality_logit,
            "joint_attention": joint_attention,
            "joint_attention_logits": joint_attn_logits,
            "aleatoric_uncertainty": aleatoric_unc,
            "gat_attention": gat_attention,
            "exercise_gate": exercise_gate,
        }

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        node_features: torch.Tensor,
        adj: torch.Tensor,
        exercise_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Inference with epistemic uncertainty via MC Dropout.

        Runs T stochastic forward passes with dropout enabled,
        then computes mean prediction and variance.

        Returns
        -------
        dict with keys:
            'quality_score' : (B, 1) — mean quality
            'quality_std' : (B, 1) — epistemic standard deviation
            'total_uncertainty' : (B, 1) — aleatoric + epistemic
            'joint_attention' : (B, 17) — mean per-joint attention
            'exercise_gate' : (B, 17) — mean exercise gate
        """
        was_training = self.training
        self.train()  # Enable dropout

        # One batch of T copies instead of T calls: dropout masks are drawn per
        # element, so the samples are just as independent.
        T, B = self.mc_dropout_samples, node_features.shape[0]
        if adj.dim() == 3:
            adj = adj.repeat(T, 1, 1)
        try:
            out = self.forward(
                node_features.repeat(T, 1, 1), adj, exercise_ids.repeat(T)
            )
        finally:
            self.train(was_training)  # Restore the caller's mode

        quality_stack = out["quality_score"].view(T, B, 1)
        attention_logit_stack = out["joint_attention_logits"].view(T, B, -1)
        gate_stack = out["exercise_gate"].view(T, B, -1)
        aleatoric_stack = out["aleatoric_uncertainty"].view(T, B, 1)

        mean_quality = quality_stack.mean(dim=0)
        epistemic_var = quality_stack.var(dim=0, unbiased=False)
        mean_aleatoric = aleatoric_stack.mean(dim=0)
        mean_attention_logits = attention_logit_stack.mean(dim=0)

        # Total uncertainty = sqrt(aleatoric + epistemic)
        total_uncertainty = torch.sqrt(mean_aleatoric + epistemic_var)

        return {
            "quality_score": mean_quality,
            "quality_std": torch.sqrt(epistemic_var),
            "total_uncertainty": total_uncertainty,
            "joint_attention": F.softmax(mean_attention_logits, dim=-1),
            "exercise_gate": gate_stack.mean(dim=0),
        }


class GAPQNetLoss(nn.Module):
    """
    Multi-task loss for GA-PQNet.

    L = λ_quality * BCE(q, q*) + λ_entropy * (H(attention) − H_target)²

    BCE rather than a Gaussian likelihood with learned variance: the labels
    are 0/1, and on those the Gaussian loss is unbounded below (σ² → 0) and
    overflows in fp16. BCE also accepts soft labels in between.
    """

    def __init__(
        self,
        lambda_quality: float = 1.0,
        lambda_attention_entropy: float = 0.1,
    ) -> None:
        super().__init__()
        self.lambda_quality = lambda_quality
        self.lambda_attention_entropy = lambda_attention_entropy

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute multi-task loss.

        Parameters
        ----------
        predictions : dict from GAPQNet.forward()
        targets : dict with keys:
            'quality_score' : (B, 1) — ground-truth quality ∈ [0, 1]

        Returns
        -------
        dict with keys:
            'total_loss', 'quality_loss', 'entropy_loss'
        """
        quality_loss = F.binary_cross_entropy_with_logits(
            predictions["quality_logit"], targets["quality_score"]
        )

        # Attention entropy regularisation
        # Encourages the model to focus on a few joints (sparse attention)
        # rather than distributing attention uniformly.
        joint_attn = predictions["joint_attention"]  # (B, 17)
        entropy = -(joint_attn * torch.log(joint_attn + 1e-8)).sum(dim=-1).mean()
        # We want low entropy (focused attention), so this is a penalty
        # But not too low — some diversity is good. Target: moderate entropy.
        max_entropy = math.log(17)  # Uniform distribution entropy
        target_entropy = max_entropy * 0.5  # Aim for 50% of max
        entropy_loss = (entropy - target_entropy) ** 2

        total_loss = (
            self.lambda_quality * quality_loss
            + self.lambda_attention_entropy * entropy_loss
        )

        return {
            "total_loss": total_loss,
            "quality_loss": quality_loss,
            "entropy_loss": entropy_loss,
        }


# Indices into the 57-dim biomech vector for the two sentinel angles
# (see biomechanics.feature_extractor docstring). These are not associated
# with a single vertex joint, so we route them to a representative joint.
NECK_BIOMECH_IDX = 33
SPINE_BIOMECH_IDX = 34

# Bone lengths arrive in torso lengths; cap them for foreshortened torsos.
MAX_BONE_LENGTH = 3.0

# Names of the two "special" angle definitions whose joint_b is a sentinel
# (see biomechanics.angles.ANGLE_DEFINITIONS). They are not assigned to a
# single vertex joint.
SPECIAL_ANGLE_NAMES = frozenset({"neck_inclination", "spinal_inclination"})


def build_node_features(
    keypoints: np.ndarray,
    biomech_features: np.ndarray,
    num_keypoints: int = 17,
    conf_threshold: float = 0.3,
) -> np.ndarray:
    """
    Build per-node feature matrix for GA-PQNet.

    Each node (keypoint) gets a 7-dim feature vector:
      - [0:2]  x, y relative to the pose's own bounding box, so the score does
               not depend on where the person stands or how large they appear
      - [2]    confidence
      - [3]    angle at the vertex joint / 180 (0 if missing or no angle)
      - [4]    length of the bone ending at this joint, in torso lengths
      - [5]    neck_inclination / 180 (assigned to the nose, idx 0)
      - [6]    spinal_inclination / 180 (assigned to the left shoulder, idx 5)

    Parameters
    ----------
    keypoints : np.ndarray
        Shape (17, 3) — [x, y, conf].
    biomech_features : np.ndarray
        Shape (57,) — full biomechanical feature vector.
    num_keypoints : int
        Number of skeleton nodes.
    conf_threshold : float
        Joints below this confidence get zero coordinates.

    Returns
    -------
    np.ndarray
        Shape (num_keypoints, 7) — per-node features.
    """
    node_feats = np.zeros((num_keypoints, 3), dtype=np.float32)
    node_feats[:, 2] = keypoints[:, 2]
    visible = keypoints[:, 2] >= conf_threshold
    if visible.any():
        points = keypoints[visible, :2]
        low, high = points.min(axis=0), points.max(axis=0)
        # Box extent rather than torso length: a torso seen end-on shrinks to
        # nothing and would blow the coordinates up.
        extent = max(float((high - low).max()), 1e-6)
        node_feats[visible, :2] = (points - (low + high) / 2) / extent

    # ── Standard 3-point angles (8 of 10) ───────────────────────────
    # Assigned to the vertex joint (joint_b) of each definition.
    from ..biomechanics.angles import ANGLE_DEFINITIONS

    angle_features = np.zeros((num_keypoints, 1), dtype=np.float32)
    standard_idx = 0
    for ad in ANGLE_DEFINITIONS:
        if ad.name in SPECIAL_ANGLE_NAMES:
            continue
        if 0 <= ad.joint_b < num_keypoints:
            angle_features[ad.joint_b, 0] = biomech_features[standard_idx] / 180.0
        standard_idx += 1

    # ── Bone lengths (16) ────────────────────────────────────────────
    from ..biomechanics.bones import BONE_DEFINITIONS

    bone_features = np.zeros((num_keypoints, 1), dtype=np.float32)
    for idx, bd in enumerate(BONE_DEFINITIONS):
        if 0 <= bd.distal < num_keypoints:
            bone_features[bd.distal, 0] = min(biomech_features[10 + idx], MAX_BONE_LENGTH)

    # ── Special angles (neck, spine) ────────────────────────────────
    # These have sentinel joint indices in ANGLE_DEFINITIONS, so we route
    # them to a representative row. Nose carries neck_inclination; the
    # left shoulder (idx 5) carries spinal_inclination as a proxy for the
    # mid-shoulder/mid-hip trunk angle.
    special_features = np.zeros((num_keypoints, 2), dtype=np.float32)
    if num_keypoints > 0:
        special_features[0, 0] = biomech_features[NECK_BIOMECH_IDX] / 180.0
    if num_keypoints > 5:
        special_features[5, 1] = biomech_features[SPINE_BIOMECH_IDX] / 180.0

    # Concatenate: (17, 3+1+1+2) = (17, 7)
    node_feats = np.concatenate(
        [node_feats, angle_features, bone_features, special_features], axis=-1
    )

    return node_feats.astype(np.float32)

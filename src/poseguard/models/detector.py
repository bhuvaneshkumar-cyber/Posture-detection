"""
poseguard.models.detector
=========================
YOLO11-m person detector wrapper.

Design Philosophy
-----------------
We use YOLO11-m (not -n or -l) for the optimal speed/accuracy tradeoff.
For single-person yoga scenarios, we take the highest-confidence person
detection and pass its bounding box to the top-down pose estimator.

The detector is treated as a frozen, pre-trained module — we do NOT
fine-tune it, as COCO-trained person detection generalises well.

References
----------
- Ultralytics YOLO11: https://docs.ultralytics.com/models/yolo11/
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    from ultralytics import YOLO

    _HAS_ULTRALYTICS = True
except ImportError:
    _HAS_ULTRALYTICS = False
    logger.warning("ultralytics not installed — detector will not work.")


class PersonDetector:
    """
    YOLO11-m person detector.

    Extracts the single highest-confidence person bounding box per frame.
    For multi-person, returns all detections sorted by confidence.

    Parameters
    ----------
    model_name : str
        YOLO model identifier (e.g. ``'yolo11m.pt'``).
    conf_threshold : float
        Minimum detection confidence.
    iou_threshold : float
        NMS IoU threshold.
    device : str
        Inference device (``'cuda:0'`` or ``'cpu'``).
    half : bool
        Use FP16 inference (recommended on GPU).
    """

    PERSON_CLASS_ID = 0  # COCO class 0 = person

    def __init__(
        self,
        model_name: str = "yolo11m.pt",
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "cuda:0",
        half: bool = True,
    ) -> None:
        if not _HAS_ULTRALYTICS:
            raise ImportError(
                "ultralytics is required for PersonDetector. "
                "Install with: pip install ultralytics"
            )

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.half = half

        logger.info("Loading YOLO detector: %s on %s (FP16=%s)", model_name, device, half)
        self.model = YOLO(model_name)
        self.model.to(device)

    def detect(
        self,
        frame: np.ndarray,
        max_persons: int = 1,
    ) -> List[dict]:
        """
        Detect persons in a single frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR image (H, W, 3).
        max_persons : int
            Maximum number of persons to return.

        Returns
        -------
        list of dict
            Each dict contains:
              - 'bbox': (x1, y1, x2, y2) in pixel coords
              - 'confidence': float
              - 'area': float (bbox area)
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=[self.PERSON_CLASS_ID],
            verbose=False,
            half=self.half and "cuda" in self.device,
        )

        detections: List[dict] = []

        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes
                for i in range(len(boxes)):
                    xyxy = boxes.xyxy[i].cpu().numpy().astype(int)
                    conf = float(boxes.conf[i].cpu().numpy())
                    x1, y1, x2, y2 = xyxy
                    area = (x2 - x1) * (y2 - y1)
                    detections.append({
                        "bbox": (int(x1), int(y1), int(x2), int(y2)),
                        "confidence": conf,
                        "area": float(area),
                    })

        # Sort by confidence descending, return top-k
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections[:max_persons]

    def detect_single(
        self,
        frame: np.ndarray,
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Detect the single most-confident person.

        Returns
        -------
        (x1, y1, x2, y2) or None
            Bounding box of the highest-confidence person, or None
            if no person is detected.
        """
        dets = self.detect(frame, max_persons=1)
        if dets:
            return dets[0]["bbox"]
        return None

    def warmup(self, img_size: int = 640) -> None:
        """Run a dummy inference to warm up the model (JIT compilation)."""
        dummy = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        self.detect(dummy, max_persons=1)
        logger.info("Detector warmup complete.")

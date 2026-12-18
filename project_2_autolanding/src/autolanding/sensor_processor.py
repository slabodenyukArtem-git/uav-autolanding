"""Sensor processor for camera and LiDAR data fusion."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Dict
import numpy as np


@dataclass
class CameraData:
    """Data from the drone's camera."""
    image: np.ndarray  # H x W x 3
    timestamp: float
    detected_markers: List[Dict] = field(default_factory=list)
    # Each marker: {"id": int, "center_x": float, "center_y": float, "confidence": float}


@dataclass
class LidarData:
    """Data from the drone's LiDAR sensor."""
    distance: float  # meters to nearest object below
    point_cloud: np.ndarray  # Nx3 array of points
    timestamp: float
    confidence: float = 1.0


@dataclass
class SensorFusionResult:
    """Fused result from camera and LiDAR sensors."""
    estimated_position: np.ndarray  # [x, y, z] in meters relative to platform
    confidence: float  # 0.0 to 1.0
    timestamp: float
    camera_confidence: float = 0.0
    lidar_confidence: float = 0.0
    fusion_method: str = "kalman_weighted"


class SensorProcessor:
    """
    Fuses camera and LiDAR data for precise landing.

    Simulates AprilTag-like marker detection from camera
    and LiDAR distance measurements for platform-relative positioning.
    """

    def __init__(
        self,
        camera_weight: float = 0.6,
        lidar_weight: float = 0.4,
        marker_detection_threshold: float = 0.5,
    ) -> None:
        self.camera_weight = camera_weight
        self.lidar_weight = lidar_weight
        self.marker_detection_threshold = marker_detection_threshold
        self._history: List[SensorFusionResult] = []

    def fuse_sensors(
        self,
        camera_data: Optional[CameraData],
        lidar_data: Optional[LidarData],
        platform_position: np.ndarray = None,
    ) -> SensorFusionResult:
        """
        Fuse camera and LiDAR data to estimate position relative to platform.

        Args:
            camera_data: Camera data with detected markers
            lidar_data: LiDAR distance measurements
            platform_position: Known platform position [x, y, z]

        Returns:
            SensorFusionResult with estimated position and confidence
        """
        camera_conf = 0.0
        lidar_conf = 0.0
        estimated_position = np.array([0.0, 0.0, 0.0])

        if camera_data is not None:
            camera_conf = self._process_camera(camera_data)

        if lidar_data is not None:
            lidar_conf = lidar_data.confidence

        # Weighted fusion
        total_weight = self.camera_weight + self.lidar_weight
        if total_weight == 0:
            total_weight = 1.0

        confidence = (
            camera_conf * self.camera_weight / total_weight
            + lidar_conf * self.lidar_weight / total_weight
        )
        confidence = min(1.0, max(0.0, confidence))

        # Generate estimated position based on available sensors
        if camera_data is not None and camera_data.detected_markers:
            marker = camera_data.detected_markers[0]
            # Convert pixel coordinates to relative position
            img_h, img_w = camera_data.image.shape[:2]
            estimated_position[0] = (marker["center_x"] - img_w / 2) / img_w * 10  # ±5m
            estimated_position[1] = (marker["center_y"] - img_h / 2) / img_h * 10
            estimated_position[2] = -lidar_data.distance if lidar_data is not None else -5.0
        elif lidar_data is not None:
            estimated_position[2] = -lidar_data.distance

        result = SensorFusionResult(
            estimated_position=estimated_position,
            confidence=round(confidence, 4),
            timestamp=lidar_data.timestamp if lidar_data else (camera_data.timestamp if camera_data else 0),
            camera_confidence=round(camera_conf, 4),
            lidar_confidence=round(lidar_conf, 4),
        )

        self._history.append(result)
        # Keep last 100 results
        if len(self._history) > 100:
            self._history = self._history[-100:]

        return result

    def _process_camera(self, camera_data: CameraData) -> float:
        """Process camera data and detect landing markers."""
        if not camera_data.detected_markers:
            # Simulate marker detection
            num_markers = random.randint(0, 3)
            if num_markers > 0:
                camera_data.detected_markers = [
                    {
                        "id": i,
                        "center_x": random.uniform(50, 174),
                        "center_y": random.uniform(50, 174),
                        "confidence": random.uniform(0.6, 0.99),
                    }
                    for i in range(num_markers)
                ]

        # Filter by threshold
        valid_markers = [
            m for m in camera_data.detected_markers
            if m["confidence"] >= self.marker_detection_threshold
        ]

        if valid_markers:
            # Average confidence of valid markers
            return sum(m["confidence"] for m in valid_markers) / len(valid_markers)
        return 0.0

    def get_fusion_history(self) -> List[SensorFusionResult]:
        """Return the history of sensor fusion results."""
        return list(self._history)

    def get_average_confidence(self, last_n: int = 10) -> float:
        """Get average confidence from the last N fusion results."""
        if not self._history:
            return 0.0
        recent = self._history[-last_n:]
        return sum(r.confidence for r in recent) / len(recent)

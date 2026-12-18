"""Tests for SensorProcessor."""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from autolanding.sensor_processor import (
    SensorProcessor,
    CameraData,
    LidarData,
)


class TestSensorProcessor:
    def test_fuse_both_sensors(self):
        processor = SensorProcessor()
        camera = CameraData(
            image=np.zeros((224, 224, 3), dtype=np.uint8),
            timestamp=0.0,
            detected_markers=[{
                "id": 1,
                "center_x": 112,
                "center_y": 112,
                "confidence": 0.8,
            }],
        )
        lidar = LidarData(
            distance=5.0,
            point_cloud=np.random.randn(50, 3),
            timestamp=0.0,
            confidence=0.9,
        )
        result = processor.fuse_sensors(camera, lidar)
        assert result.confidence > 0
        assert result.camera_confidence > 0
        assert result.lidar_confidence > 0

    def test_fuse_only_camera(self):
        processor = SensorProcessor()
        camera = CameraData(
            image=np.zeros((224, 224, 3), dtype=np.uint8),
            timestamp=0.0,
            detected_markers=[{
                "id": 1,
                "center_x": 100,
                "center_y": 100,
                "confidence": 0.7,
            }],
        )
        result = processor.fuse_sensors(camera, None)
        assert result.confidence > 0

    def test_fuse_only_lidar(self):
        processor = SensorProcessor()
        lidar = LidarData(
            distance=3.0,
            point_cloud=np.random.randn(50, 3),
            timestamp=0.0,
            confidence=0.95,
        )
        result = processor.fuse_sensors(None, lidar)
        assert result.confidence > 0

    def test_fuse_no_sensors(self):
        processor = SensorProcessor()
        result = processor.fuse_sensors(None, None)
        assert result.confidence == 0.0

    def test_fusion_history(self):
        processor = SensorProcessor()
        camera = CameraData(
            image=np.zeros((224, 224, 3), dtype=np.uint8),
            timestamp=0.0,
            detected_markers=[],
        )
        lidar = LidarData(
            distance=5.0,
            point_cloud=np.random.randn(50, 3),
            timestamp=0.0,
            confidence=0.9,
        )
        processor.fuse_sensors(camera, lidar)
        processor.fuse_sensors(camera, lidar)
        assert len(processor.get_fusion_history()) == 2

    def test_average_confidence(self):
        processor = SensorProcessor()
        camera = CameraData(
            image=np.zeros((224, 224, 3), dtype=np.uint8),
            timestamp=0.0,
            detected_markers=[],
        )
        lidar = LidarData(
            distance=5.0,
            point_cloud=np.random.randn(50, 3),
            timestamp=0.0,
            confidence=0.9,
        )
        processor.fuse_sensors(camera, lidar)
        avg = processor.get_average_confidence()
        assert 0 < avg <= 1.0

    def test_marker_detection_threshold(self):
        processor = SensorProcessor(marker_detection_threshold=0.9)
        camera = CameraData(
            image=np.zeros((224, 224, 3), dtype=np.uint8),
            timestamp=0.0,
            detected_markers=[{
                "id": 1,
                "center_x": 100,
                "center_y": 100,
                "confidence": 0.5,  # Below threshold
            }],
        )
        result = processor.fuse_sensors(camera, None)
        # Should have low confidence since marker is below threshold
        assert result.confidence < 0.5

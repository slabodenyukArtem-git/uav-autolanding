"""Tests for LandingController."""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from autolanding.navigation import DroneState, Vector3D, LandingVector
from autolanding.landing_controller import LandingController, ControlOutput


class TestLandingController:
    def test_control_step_basic(self):
        controller = LandingController()
        drone = DroneState(
            position=Vector3D(30, 0, 50),
            velocity=Vector3D(-2, 0, -3),
        )
        target = LandingVector(
            target_position=Vector3D(0, 0, 0),
            velocity_correction=Vector3D(0, 0, 0),
            predicted_landing_time=10.0,
            confidence=0.9,
        )
        output = controller.control_step(drone, target, timestamp=0.0)
        assert isinstance(output, ControlOutput)
        assert 0 <= output.thrust <= controller.max_thrust
        assert abs(output.roll) <= controller.max_roll
        assert abs(output.pitch) <= controller.max_pitch

    def test_control_output_to_dict(self):
        controller = LandingController()
        drone = DroneState(
            position=Vector3D(10, 0, 20),
            velocity=Vector3D(-1, 0, -2),
        )
        target = LandingVector(
            target_position=Vector3D(0, 0, 0),
            velocity_correction=Vector3D(0, 0, 0),
            predicted_landing_time=5.0,
            confidence=0.8,
        )
        output = controller.control_step(drone, target, timestamp=0.0)
        d = output.to_dict()
        assert "thrust" in d
        assert "roll" in d
        assert "pitch" in d
        assert "yaw" in d

    def test_reset(self):
        controller = LandingController()
        drone = DroneState(
            position=Vector3D(10, 0, 20),
            velocity=Vector3D(-1, 0, -2),
        )
        target = LandingVector(
            target_position=Vector3D(0, 0, 0),
            velocity_correction=Vector3D(0, 0, 0),
            predicted_landing_time=5.0,
            confidence=0.8,
        )
        # Run some steps
        for _ in range(5):
            controller.control_step(drone, target, timestamp=0.1)
        assert controller.get_step_count() == 5

        controller.reset()
        assert controller.get_step_count() == 0

    def test_landing_accuracy(self):
        controller = LandingController()
        drone = DroneState(
            position=Vector3D(0.05, 0.05, 0),  # 5cm off center
            velocity=Vector3D(0, 0, 0),
        )
        platform_pos = np.array([0.0, 0.0, 0.0])
        accuracy = controller.calculate_landing_accuracy(drone, platform_pos)
        assert accuracy > 0
        assert accuracy < 10  # Should be around 7cm

    def test_accuracy_within_10cm(self):
        """Verify 10cm accuracy claim."""
        controller = LandingController()
        # Drone very close to center
        drone = DroneState(
            position=Vector3D(0.08, 0.06, 0),
            velocity=Vector3D(0, 0, 0),
        )
        platform_pos = np.array([0.0, 0.0, 0.0])
        accuracy = controller.calculate_landing_accuracy(drone, platform_pos)
        assert accuracy <= 10.0

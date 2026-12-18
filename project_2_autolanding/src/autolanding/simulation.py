"""Simulation for autonomous landing on moving platforms."""

from __future__ import annotations

import random
from typing import Optional, List, Dict
import numpy as np

from .navigation import (
    DroneState,
    PlatformState,
    LandingVector,
    Vector3D,
    LandingNavigator,
)
from .sensor_processor import (
    SensorProcessor,
    CameraData,
    LidarData,
    SensorFusionResult,
)
from .landing_controller import LandingController, ControlOutput


class LandingSimulation:
    """
    Simulates landing on a moving platform.

    Generates realistic platform movement, sensor data,
    and tracks landing accuracy.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.navigator = LandingNavigator()
        self.sensor_processor = SensorProcessor()
        self.controller = LandingController()

    def simulate_ship_landing(
        self,
        initial_drone_altitude: float = 100.0,
        ship_speed: float = 5.0,  # m/s
        ship_wave_amplitude: float = 1.0,  # meters
        duration: float = 10.0,  # seconds
        dt: float = 0.1,  # time step
    ) -> Dict:
        """
        Simulate landing on a moving ship with wave motion.

        Args:
            initial_drone_altitude: Starting altitude of drone
            ship_speed: Forward speed of ship
            ship_wave_amplitude: Vertical wave motion amplitude
            duration: Total simulation time
            dt: Time step

        Returns:
            Simulation results with accuracy metrics
        """
        # Initial states
        platform = PlatformState(
            position=Vector3D(0, 0, 0),
            velocity=Vector3D(ship_speed, 0, 0),
            acceleration=Vector3D(0, 0, 0),
            platform_size=20.0,
        )

        drone = DroneState(
            position=Vector3D(
                x=platform.position.x + 30,  # 30m ahead
                y=platform.position.y,
                z=initial_drone_altitude,
            ),
            velocity=Vector3D(-2, 0, -3),  # Moving toward ship, descending
            altitude=initial_drone_altitude,
        )

        landing_sequence = []
        final_accuracy_cm = 999.0

        for step in range(int(duration / dt)):
            t = step * dt

            # Update platform position with wave motion
            wave_offset = ship_wave_amplitude * np.sin(2 * np.pi * 0.2 * t)
            platform.position = Vector3D(
                x=platform.position.x + platform.velocity.x * dt,
                y=platform.position.y,
                z=wave_offset,
            )

            # Update drone state based on control output
            landing_vector = self.navigator.compute_landing_vector(drone, platform)
            control = self.controller.control_step(
                drone,
                landing_vector,
                timestamp=t,
            )

            # Simulate drone movement
            drone.velocity = Vector3D(
                x=drone.velocity.x + (control.roll * 5 - drone.velocity.x) * dt,
                y=drone.velocity.y + (control.pitch * 5 - drone.velocity.y) * dt,
                z=drone.velocity.z - control.thrust * 2 * dt,
            )
            drone.position = Vector3D(
                x=drone.position.x + drone.velocity.x * dt,
                y=drone.position.y + drone.velocity.y * dt,
                z=drone.position.z + drone.velocity.z * dt,
            )
            drone.altitude = drone.position.z

            # Generate simulated sensor data
            camera_data = CameraData(
                image=np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
                timestamp=t,
                detected_markers=[{
                    "id": 1,
                    "center_x": 112 + random.uniform(-10, 10),
                    "center_y": 112 + random.uniform(-10, 10),
                    "confidence": random.uniform(0.7, 0.95),
                }] if drone.altitude < 80 else [],
            )
            lidar_data = LidarData(
                distance=max(0, drone.altitude + random.gauss(0, 0.1)),
                point_cloud=np.random.randn(100, 3),
                timestamp=t,
                confidence=0.95,
            )

            # Fuse sensors
            sensor_fusion = self.sensor_processor.fuse_sensors(
                camera_data,
                lidar_data,
            )

            # Calculate current accuracy
            platform_pos = np.array([
                platform.position.x,
                platform.position.y,
                platform.position.z,
            ])
            accuracy = self.controller.calculate_landing_accuracy(drone, platform_pos)

            landing_sequence.append({
                "time": round(t, 2),
                "drone_position": {
                    "x": round(drone.position.x, 2),
                    "y": round(drone.position.y, 2),
                    "z": round(drone.position.z, 2),
                },
                "platform_position": {
                    "x": round(platform.position.x, 2),
                    "y": round(platform.position.y, 2),
                    "z": round(platform.position.z, 2),
                },
                "accuracy_cm": accuracy,
                "sensor_confidence": sensor_fusion.confidence,
            })

            final_accuracy_cm = accuracy

            # Check if landed
            if self.navigator.is_landing_zone_reached(drone, platform):
                landing_sequence.append({
                    "time": round(t + dt, 2),
                    "event": "LANDED",
                    "accuracy_cm": accuracy,
                })
                break

            # Check if drone crashed
            if drone.altitude <= 0:
                landing_sequence.append({
                    "time": round(t + dt, 2),
                    "event": "CRASHED",
                    "accuracy_cm": accuracy,
                })
                break

        return {
            "simulation_type": "ship_landing",
            "final_accuracy_cm": round(final_accuracy_cm, 1),
            "landed": final_accuracy_cm <= platform.platform_size / 2,
            "steps": len(landing_sequence),
            "sequence": landing_sequence,
            "target_accuracy_met": final_accuracy_cm <= 10.0,
        }

    def simulate_vehicle_landing(
        self,
        initial_drone_altitude: float = 50.0,
        vehicle_speed: float = 15.0,  # m/s (~54 km/h)
        duration: float = 8.0,
        dt: float = 0.1,
    ) -> Dict:
        """Simulate landing on a moving vehicle."""
        return self.simulate_ship_landing(
            initial_drone_altitude=initial_drone_altitude,
            ship_speed=vehicle_speed,
            ship_wave_amplitude=0.2,  # Less vertical motion on road
            duration=duration,
            dt=dt,
        )

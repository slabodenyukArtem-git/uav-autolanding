"""Navigation algorithm for landing on moving platforms."""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Optional
import math


@dataclass
class Vector3D:
    """3D vector for position, velocity, or control commands."""
    x: float
    y: float
    z: float

    def magnitude(self) -> float:
        return (self.x ** 2 + self.y ** 2 + self.z ** 2) ** 0.5

    def normalized(self) -> "Vector3D":
        mag = self.magnitude()
        if mag < 1e-10:
            return Vector3D(0, 0, 0)
        return Vector3D(self.x / mag, self.y / mag, self.z / mag)

    def __add__(self, other: "Vector3D") -> "Vector3D":
        return Vector3D(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Vector3D") -> "Vector3D":
        return Vector3D(self.x - other.x, self.y - other.y, self.z - other.z)

    def scale(self, s: float) -> "Vector3D":
        return Vector3D(self.x * s, self.y * s, self.z * s)


@dataclass
class DroneState:
    """Current state of the drone."""
    position: Vector3D
    velocity: Vector3D
    attitude: Vector3D = dc_field(default_factory=lambda: Vector3D(0, 0, 0))  # roll, pitch, yaw in radians
    altitude: float = 0.0
    battery_percent: float = 100.0


@dataclass
class PlatformState:
    """State of the landing platform (ship, vehicle, etc.)."""
    position: Vector3D
    velocity: Vector3D
    acceleration: Vector3D = dc_field(default_factory=lambda: Vector3D(0, 0, 0))
    heading: float = 0.0  # degrees
    platform_size: float = 10.0  # diameter of landing pad


@dataclass
class LandingVector:
    """Computed landing vector for the drone."""
    target_position: Vector3D
    velocity_correction: Vector3D
    predicted_landing_time: float
    confidence: float  # 0.0 to 1.0


class LandingNavigator:
    """
    Navigation algorithm for landing on a moving platform.

    Uses predictive tracking to extrapolate platform velocity
    and compute the optimal landing approach vector.
    """

    def __init__(
        self,
        prediction_horizon: float = 2.0,  # seconds to predict ahead
        max_velocity_correction: float = 10.0,  # m/s
        approach_altitude: float = 50.0,  # meters
        landing_altitude: float = 0.0,
    ) -> None:
        self.prediction_horizon = prediction_horizon
        self.max_velocity_correction = max_velocity_correction
        self.approach_altitude = approach_altitude
        self.landing_altitude = landing_altitude

    def compute_landing_vector(
        self,
        drone_state: DroneState,
        platform_state: PlatformState,
    ) -> LandingVector:
        """
        Compute the landing vector based on current drone and platform states.

        Uses predictive tracking: extrapolates platform position forward
        by the prediction horizon to find where the platform will be
        when the drone arrives.
        """
        # Predict platform position at landing time
        predicted_position = Vector3D(
            x=platform_state.position.x + platform_state.velocity.x * self.prediction_horizon
            + 0.5 * platform_state.acceleration.x * self.prediction_horizon ** 2,
            y=platform_state.position.y + platform_state.velocity.y * self.prediction_horizon
            + 0.5 * platform_state.acceleration.y * self.prediction_horizon ** 2,
            z=platform_state.position.z + platform_state.velocity.z * self.prediction_horizon
            + 0.5 * platform_state.acceleration.z * self.prediction_horizon ** 2,
        )

        # Set predicted position to platform altitude for landing
        predicted_position.z = platform_state.position.z

        # Calculate distance to predicted landing position
        dx = predicted_position.x - drone_state.position.x
        dy = predicted_position.y - drone_state.position.y
        dz = predicted_position.z - drone_state.position.z
        distance = math.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

        # Estimate time to landing
        vertical_speed = abs(drone_state.velocity.z) if drone_state.velocity.z != 0 else 1.0
        predicted_landing_time = abs(drone_state.altitude - self.landing_altitude) / vertical_speed

        # Recalculate prediction with updated time
        predicted_position = Vector3D(
            x=platform_state.position.x + platform_state.velocity.x * predicted_landing_time,
            y=platform_state.position.y + platform_state.velocity.y * predicted_landing_time,
            z=platform_state.position.z,
        )

        # Compute velocity correction needed
        correction_x = (predicted_position.x - drone_state.position.x) / max(predicted_landing_time, 0.1)
        correction_y = (predicted_position.y - drone_state.position.y) / max(predicted_landing_time, 0.1)

        # Clamp correction
        correction_x = max(-self.max_velocity_correction, min(self.max_velocity_correction, correction_x))
        correction_y = max(-self.max_velocity_correction, min(self.max_velocity_correction, correction_y))

        # Calculate confidence based on platform stability
        platform_accel_mag = platform_state.acceleration.magnitude()
        platform_vel_mag = platform_state.velocity.magnitude()

        # Higher acceleration and velocity reduce confidence
        confidence = max(0.0, min(1.0, 1.0 - platform_accel_mag * 0.05 - platform_vel_mag * 0.02))

        return LandingVector(
            target_position=predicted_position,
            velocity_correction=Vector3D(correction_x, correction_y, 0),
            predicted_landing_time=round(predicted_landing_time, 2),
            confidence=round(confidence, 4),
        )

    def compute_approach_angle(
        self,
        drone_state: DroneState,
        landing_vector: LandingVector,
    ) -> Vector3D:
        """Compute the approach angle (roll, pitch) for the drone."""
        dx = landing_vector.target_position.x - drone_state.position.x
        dy = landing_vector.target_position.y - drone_state.position.y
        dz = landing_vector.target_position.z - drone_state.position.z

        # Compute pitch (forward/back tilt)
        horizontal_dist = math.sqrt(dx ** 2 + dy ** 2)
        pitch = math.atan2(dz, horizontal_dist) if horizontal_dist > 0.1 else 0

        # Compute roll (lateral tilt)
        roll = math.atan2(dy, dx) if horizontal_dist > 0.1 else 0

        return Vector3D(
            x=round(roll, 4),
            y=round(pitch, 4),
            z=0,
        )

    def is_landing_zone_reached(
        self,
        drone_state: DroneState,
        platform_state: PlatformState,
        threshold: float = 1.0,
    ) -> bool:
        """Check if drone is within the landing zone of the platform."""
        dx = drone_state.position.x - platform_state.position.x
        dy = drone_state.position.y - platform_state.position.y
        horizontal_distance = math.sqrt(dx ** 2 + dy ** 2)

        vertical_distance = abs(drone_state.position.z - platform_state.position.z)

        return (
            horizontal_distance <= platform_state.platform_size / 2 + threshold
            and vertical_distance <= threshold
        )

    def calculate_landing_accuracy(
        self,
        drone_state: DroneState,
        platform_state: PlatformState,
    ) -> float:
        """
        Calculate landing accuracy in centimeters.

        Returns the horizontal distance from the center of the landing pad.
        """
        dx = drone_state.position.x - platform_state.position.x
        dy = drone_state.position.y - platform_state.position.y
        distance_m = math.sqrt(dx ** 2 + dy ** 2)
        return round(distance_m * 100, 1)  # Convert to cm

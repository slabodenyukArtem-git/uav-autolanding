"""Landing controller using PID control for precise descent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import math
import numpy as np

from .navigation import DroneState, PlatformState, LandingVector, Vector3D
from .sensor_processor import SensorProcessor, SensorFusionResult


@dataclass
class ControlOutput:
    """Control commands for the drone."""
    thrust: float  # 0.0 to 1.0
    roll: float  # radians
    pitch: float  # radians
    yaw: float  # radians
    target_position: np.ndarray = None

    def to_dict(self) -> dict:
        return {
            "thrust": round(self.thrust, 4),
            "roll": round(self.roll, 4),
            "pitch": round(self.pitch, 4),
            "yaw": round(self.yaw, 4),
        }


class PIDController:
    """Simple PID controller for a single axis."""

    def __init__(
        self,
        kp: float = 1.0,
        ki: float = 0.1,
        kd: float = 0.05,
        output_min: float = -1.0,
        output_max: float = 1.0,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_min = output_min
        self.output_max = output_max
        self._integral = 0.0
        self._last_error = 0.0
        self._last_time = 0.0

    def reset(self) -> None:
        self._integral = 0.0
        self._last_error = 0.0
        self._last_time = 0.0

    def compute(self, error: float, timestamp: float = 0.0) -> float:
        """Compute PID output for a given error."""
        dt = timestamp - self._last_time
        if dt < 0:
            dt = 0.01

        # Proportional
        p = self.kp * error

        # Integral
        self._integral += error * dt
        i = self.ki * self._integral

        # Derivative
        if dt > 0:
            d = self.kd * (error - self._last_error) / dt
        else:
            d = 0.0

        self._last_error = error
        self._last_time = timestamp

        output = p + i + d
        return max(self.output_min, min(self.output_max, output))


class LandingController:
    """
    PID-based landing controller for UAV.

    Controls thrust, roll, pitch, and yaw to achieve
    precise landing on a moving platform.
    """

    def __init__(
        self,
        max_thrust: float = 2.0,
        max_roll: float = 0.3,  # ~17 degrees
        max_pitch: float = 0.3,
        max_yaw_rate: float = 0.5,
        vertical_pid: Optional[PIDController] = None,
        horizontal_pid: Optional[PIDController] = None,
    ) -> None:
        self.max_thrust = max_thrust
        self.max_roll = max_roll
        self.max_pitch = max_pitch
        self.max_yaw_rate = max_yaw_rate
        self.vertical_pid = vertical_pid or PIDController(kp=2.0, ki=0.2, kd=0.1)
        self.horizontal_pid = horizontal_pid or PIDController(kp=1.5, ki=0.15, kd=0.05)
        self._step_count = 0

    def control_step(
        self,
        drone_state: DroneState,
        target_state: LandingVector,
        sensor_fusion: Optional[SensorFusionResult] = None,
        timestamp: float = 0.0,
    ) -> ControlOutput:
        """
        Compute control output for one step of the landing process.

        Args:
            drone_state: Current state of the drone
            target_state: Target landing vector from navigator
            sensor_fusion: Latest sensor fusion result
            timestamp: Current time step

        Returns:
            ControlOutput with thrust, roll, pitch, yaw
        """
        self._step_count += 1

        # Calculate position errors
        pos_error_x = target_state.target_position.x - drone_state.position.x
        pos_error_y = target_state.target_position.y - drone_state.position.y
        pos_error_z = target_state.target_position.z - drone_state.position.z

        # Calculate velocity errors
        vel_error_x = target_state.velocity_correction.x - drone_state.velocity.x
        vel_error_y = target_state.velocity_correction.y - drone_state.velocity.y

        # PID control for horizontal position
        roll_command = self.horizontal_pid.compute(pos_error_x, timestamp)
        pitch_command = self.horizontal_pid.compute(pos_error_y, timestamp)

        # PID control for vertical position
        thrust_command = self.vertical_pid.compute(-pos_error_z, timestamp)

        # Apply velocity correction
        thrust_command += self.horizontal_pid.compute(vel_error_x * 0.5, timestamp) * 0.3

        # Clamp outputs
        roll_command = max(-self.max_roll, min(self.max_roll, roll_command))
        pitch_command = max(-self.max_pitch, min(self.max_pitch, pitch_command))
        thrust_command = max(0.0, min(self.max_thrust, thrust_command))

        # Yaw: align with platform heading
        yaw_command = 0.0  # Simplified: no yaw correction needed

        # Add sensor fusion adjustment if available
        if sensor_fusion is not None and sensor_fusion.confidence > 0.5:
            # Fine-tune based on sensor fusion
            sensor_adjustment = sensor_fusion.confidence * 0.1
            roll_command += sensor_fusion.estimated_position[0] * sensor_adjustment
            pitch_command += sensor_fusion.estimated_position[1] * sensor_adjustment

        return ControlOutput(
            thrust=round(thrust_command, 4),
            roll=round(roll_command, 4),
            pitch=round(pitch_command, 4),
            yaw=round(yaw_command, 4),
            target_position=target_state.target_position,
        )

    def reset(self) -> None:
        """Reset PID controllers."""
        self.vertical_pid.reset()
        self.horizontal_pid.reset()
        self._step_count = 0

    def get_step_count(self) -> int:
        return self._step_count

    def calculate_landing_accuracy(
        self,
        drone_state: DroneState,
        platform_position: np.ndarray,
    ) -> float:
        """Calculate landing accuracy in centimeters from platform center."""
        dx = drone_state.position.x - platform_position[0]
        dy = drone_state.position.y - platform_position[1]
        distance_m = math.sqrt(dx ** 2 + dy ** 2)
        return round(distance_m * 100, 1)  # cm

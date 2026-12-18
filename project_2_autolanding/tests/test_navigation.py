"""Tests for Vector3D."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from autolanding.navigation import Vector3D


class TestVector3D:
    def test_magnitude(self):
        v = Vector3D(3, 4, 0)
        assert v.magnitude() == 5.0

    def test_normalized(self):
        v = Vector3D(3, 4, 0)
        n = v.normalized()
        assert abs(n.magnitude() - 1.0) < 1e-9

    def test_addition(self):
        a = Vector3D(1, 2, 3)
        b = Vector3D(4, 5, 6)
        result = a + b
        assert result.x == 5 and result.y == 7 and result.z == 9

    def test_subtraction(self):
        a = Vector3D(4, 5, 6)
        b = Vector3D(1, 2, 3)
        result = a - b
        assert result.x == 3 and result.y == 3 and result.z == 3

    def test_scale(self):
        v = Vector3D(1, 2, 3)
        result = v.scale(2)
        assert result.x == 2 and result.y == 4 and result.z == 6

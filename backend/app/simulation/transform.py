"""Engine-neutral rotation and pose helpers.

The damped least-squares controller and the alternative physics backend both need
quaternion algebra, so it lives here in NumPy instead of behind one engine's C helpers.
The formulas follow MuJoCo's `mju_mat2Quat`, `mju_mulQuat`, `mju_negQuat` and
`mju_quat2Vel`, which the original MuJoCo-only controller used, and `tests/test_transform.py`
pins this implementation against those functions.
"""

from __future__ import annotations

import math

import numpy as np


def quat_to_mat(quat: np.ndarray) -> np.ndarray:
    """Rotation matrix of a (w, x, y, z) quaternion."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0.0:
        return np.eye(3)
    inv = 1.0 / norm
    w, x, y, z = w * inv, x * inv, y * inv, z * inv
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _mat_to_quat_tuple(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """(w, x, y, z) unit quaternion tuple of a 3x3 rotation matrix, in MuJoCo's convention."""
    m = np.asarray(matrix, dtype=float)
    if m.shape != (3, 3):
        m = m.reshape(3, 3)
    m00, m01, m02 = float(m[0, 0]), float(m[0, 1]), float(m[0, 2])
    m10, m11, m12 = float(m[1, 0]), float(m[1, 1]), float(m[1, 2])
    m20, m21, m22 = float(m[2, 0]), float(m[2, 1]), float(m[2, 2])
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w, x, y, z = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w, x, y, z = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w, x, y, z = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
    inv = 1.0 / math.sqrt(w * w + x * x + y * y + z * z)
    return w * inv, x * inv, y * inv, z * inv


def mat_to_quat(matrix: np.ndarray) -> np.ndarray:
    """(w, x, y, z) quaternion of a rotation matrix, in MuJoCo's convention."""
    return np.array(_mat_to_quat_tuple(matrix), dtype=float)


def quat_conjugate(quat: np.ndarray) -> np.ndarray:
    """Inverse rotation of a unit quaternion."""
    return np.array((float(quat[0]), -float(quat[1]), -float(quat[2]), -float(quat[3])), dtype=float)


def quat_mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Hamilton product, matching MuJoCo's `mju_mulQuat(res, left, right)`."""
    lw, lx, ly, lz = float(left[0]), float(left[1]), float(left[2]), float(left[3])
    rw, rx, ry, rz = float(right[0]), float(right[1]), float(right[2]), float(right[3])
    return np.array(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dtype=float,
    )


def quat_to_rotvec(quat: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Rotation vector of a quaternion, matching MuJoCo's `mju_quat2Vel`.

    MuJoCo returns the rotation vector of the quaternion's *canonical* representative: with a
    negative scalar part it reports the negated quaternion's vector, i.e. the shorter rotation
    in the opposite direction. `tests/test_transform.py` pins that behaviour against MuJoCo.
    """
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    norm = math.sqrt(x * x + y * y + z * z)
    if norm > 0.0:
        scale = (2.0 * math.atan2(norm, w)) / (norm * dt)
        return np.array((x * scale, y * scale, z * scale), dtype=float)
    return np.zeros(3, dtype=float)


def orientation_error_from_quat(
    current: np.ndarray, desired_quat: tuple[float, float, float, float] | np.ndarray
) -> np.ndarray:
    """Rotation vector taking `current` rotation matrix to precomputed `desired_quat`."""
    cw, cx, cy, cz = _mat_to_quat_tuple(current)
    dw, dx, dy, dz = float(desired_quat[0]), float(desired_quat[1]), float(desired_quat[2]), float(desired_quat[3])
    # desired_quat * conj(current_quat)
    w = dw * cw + dx * cx + dy * cy + dz * cz
    x = -dw * cx + dx * cw - dy * cz + dz * cy
    y = -dw * cy + dx * cz + dy * cw - dz * cx
    z = -dw * cz - dx * cy + dy * cx + dz * cw
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    norm = math.sqrt(x * x + y * y + z * z)
    if norm > 0.0:
        scale = (2.0 * math.atan2(norm, w)) / norm
        return np.array((x * scale, y * scale, z * scale), dtype=float)
    return np.zeros(3, dtype=float)


def orientation_error(current: np.ndarray, desired: np.ndarray) -> np.ndarray:
    """Rotation vector taking `current` to `desired`, both rotation matrices."""
    return orientation_error_from_quat(current, _mat_to_quat_tuple(desired))


def compose_pose(
    frame_position: np.ndarray, frame_rotation: np.ndarray, local_position: np.ndarray, local_quat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a child frame given in a parent frame, returning world position and rotation."""
    rotation = np.asarray(frame_rotation, dtype=float).reshape(3, 3)
    position = np.asarray(frame_position, dtype=float)
    offset = rotation @ np.asarray(local_position, dtype=float)
    child_rotation = rotation @ quat_to_mat(np.asarray(local_quat, dtype=float))
    return position + offset, child_rotation

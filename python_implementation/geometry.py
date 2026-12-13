"""SO(3) / pose helpers shared by the filters, the smoother and the metrics.

Quaternions are (w, x, y, z), Hamilton convention. Rotation matrices map body -> world.
"""
import numpy as np

I3 = np.eye(3)


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def so3_exp(phi):
    a = np.linalg.norm(phi)
    if a < 1e-10:
        return I3 + skew(phi)
    k = skew(phi / a)
    return I3 + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


def so3_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    a = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-7:
        return 0.5 * w
    if np.pi - a < 1e-5:  # near pi: recover the axis from the symmetric part
        B = 0.5 * (R + I3)
        axis = np.sqrt(np.clip(np.diag(B), 0, None))
        i = int(np.argmax(axis))
        axis[i] = np.sqrt(B[i, i])
        for j in range(3):
            if j != i:
                axis[j] = B[i, j] / axis[i]
        axis /= np.linalg.norm(axis)
        return a * axis * np.sign(axis @ w if np.linalg.norm(w) > 0 else 1.0)
    return a / (2 * np.sin(a)) * w


def jr(phi):
    """Right Jacobian of SO(3)."""
    a = np.linalg.norm(phi)
    K = skew(phi)
    if a < 1e-6:
        return I3 - 0.5 * K
    return I3 - (1 - np.cos(a)) / a ** 2 * K + (a - np.sin(a)) / a ** 3 * (K @ K)


def jr_inv(phi):
    """Inverse right Jacobian of SO(3)."""
    a = np.linalg.norm(phi)
    K = skew(phi)
    if a < 1e-6:
        return I3 + 0.5 * K
    return I3 + 0.5 * K + (1 / a ** 2 - (1 + np.cos(a)) / (2 * a * np.sin(a))) * (K @ K)


def qrot(q):
    """Unit quaternion (w, x, y, z) -> rotation matrix."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rpy_to_R(rpy):
    """ZYX Euler (roll, pitch, yaw) -> rotation matrix."""
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def to_T(p, q):
    """Position + quaternion (w, x, y, z) -> 4x4 pose."""
    T = np.eye(4)
    T[:3, :3] = qrot(q)
    T[:3, 3] = p
    return T

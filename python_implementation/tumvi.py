"""TUM-VI (EuRoC export) loader + fisheye stereo rectification + SGBM depth.

TUM-VI has no depth sensor, so the RGB-D inputs the ICP visual odometry expects are
synthesised from the stereo fisheye pair: rectify to pinhole, SGBM disparity,
depth = f * B / d (metres, float32, invalid = NaN).
"""
import os
import re
import numpy as np
import cv2


def _parse_matrix_block(text, key):
    """Parse a kalibr-style 4x4 matrix list under `key:`."""
    m = re.search(key + r":\s*\n((?:\s*-\s*\[.*\]\s*\n){4})", text)
    if not m:
        return None
    rows = re.findall(r"\[(.*?)\]", m.group(1))
    return np.array([[float(v) for v in r.split(",")] for r in rows])


def _parse_list(text, key):
    m = re.search(key + r":\s*\[(.*?)\]", text, flags=re.S)
    return np.array([float(v) for v in m.group(1).split(",")])


def load_camchain(path):
    text = open(path).read()
    # split into cam0 / cam1 sections
    parts = re.split(r"^cam1:", text, flags=re.M)
    c0, c1 = parts[0], parts[1]
    cams = []
    for c in (c0, c1):
        intr = _parse_list(c, "intrinsics")
        dist = _parse_list(c, "distortion_coeffs")
        model = re.search(r"distortion_model:\s*(\w+)", c).group(1)
        T_cam_imu = _parse_matrix_block(c, "T_cam_imu")
        cams.append(dict(K=np.array([[intr[0], 0, intr[2]], [0, intr[1], intr[3]], [0, 0, 1.0]]),
                         D=dist, model=model, T_cam_imu=T_cam_imu))
    T_c1_c0 = _parse_matrix_block(c1, "T_cn_cnm1")
    res = re.search(r"resolution:\s*\[(.*?)\]", c0).group(1)
    w, h = [int(v) for v in res.split(",")]
    return cams, T_c1_c0, (w, h)


def read_csv(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            rows.append(line.strip().split(","))
    return rows


class TumVI:
    def __init__(self, root):
        self.root = root
        mav = os.path.join(root, "mav0")
        self.cam0 = [(int(r[0]), os.path.join(mav, "cam0", "data", r[1].strip())) for r in read_csv(os.path.join(mav, "cam0", "data.csv"))]
        self.cam1 = {int(r[0]): os.path.join(mav, "cam1", "data", r[1].strip()) for r in read_csv(os.path.join(mav, "cam1", "data.csv"))}
        imu = np.array([[float(v) for v in r] for r in read_csv(os.path.join(mav, "imu0", "data.csv"))])
        self.imu_t = imu[:, 0] * 1e-9
        self.gyro = imu[:, 1:4]
        self.accel = imu[:, 4:7]
        gt = np.array([[float(v) for v in r[:8]] for r in read_csv(os.path.join(mav, "mocap0", "data.csv"))])
        self.gt_t = gt[:, 0] * 1e-9
        self.gt_p = gt[:, 1:4]
        self.gt_q = gt[:, 4:8]  # w x y z
        calib = None
        for cand in ("dso/camchain.yaml", "camchain.yaml"):
            p = os.path.join(root, cand)
            if os.path.exists(p):
                calib = p
                break
        if calib is None:
            raise FileNotFoundError("camchain.yaml not found under " + root)
        self.cams, self.T_c1_c0, self.size = load_camchain(calib)
        self._setup_rectification()

    def _setup_rectification(self):
        c0, c1 = self.cams
        R = np.ascontiguousarray(self.T_c1_c0[:3, :3], dtype=np.float64)
        T = np.ascontiguousarray(self.T_c1_c0[:3, 3].reshape(3, 1), dtype=np.float64)
        size = self.size
        D0 = np.ascontiguousarray(c0["D"].reshape(4, 1), dtype=np.float64)
        D1 = np.ascontiguousarray(c1["D"].reshape(4, 1), dtype=np.float64)
        c0["D"], c1["D"] = D0, D1
        R1, R2, P1, P2, Q = cv2.fisheye.stereoRectify(
            c0["K"], D0, c1["K"], D1, size, R, T,
            flags=cv2.CALIB_ZERO_DISPARITY, newImageSize=size, balance=0.0, fov_scale=1.0)
        # balance=0 gives a ~60 px focal (huge FOV, poor depth resolution); use a fixed
        # pinhole of f=160 px centred in the 512x512 image (~116 deg FOV) instead.
        f_new = 160.0
        B = float(np.linalg.norm(T))
        P1 = np.array([[f_new, 0, size[0] / 2, 0], [0, f_new, size[1] / 2, 0], [0, 0, 1, 0]], np.float64)
        P2 = P1.copy()
        P2[0, 3] = -f_new * B
        self.R1 = R1
        self.P1 = P1
        self.K_rect = P1[:3, :3].copy()
        self.baseline = -P2[0, 3] / P2[0, 0]
        self.map0 = cv2.fisheye.initUndistortRectifyMap(c0["K"], c0["D"], R1, P1, size, cv2.CV_16SC2)
        self.map1 = cv2.fisheye.initUndistortRectifyMap(c1["K"], c1["D"], R2, P2, size, cv2.CV_16SC2)
        self.sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=64, blockSize=5,
                                          P1=8 * 5 * 5, P2=32 * 5 * 5, disp12MaxDiff=1,
                                          uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                                          mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        # T_imu_rect: pose of the rectified left camera in the IMU (body/ego) frame
        T_cam0_imu = c0["T_cam_imu"]
        T_rect_cam0 = np.eye(4)
        T_rect_cam0[:3, :3] = R1
        T_rect_imu = T_rect_cam0 @ T_cam0_imu
        self.T_imu_rect = np.linalg.inv(T_rect_imu)

    def frame(self, i):
        t_ns, p0 = self.cam0[i]
        p1 = self.cam1.get(t_ns)
        g0 = cv2.imread(p0, cv2.IMREAD_GRAYSCALE)
        g1 = cv2.imread(p1, cv2.IMREAD_GRAYSCALE) if p1 else None
        r0 = cv2.remap(g0, *self.map0, cv2.INTER_LINEAR)
        if g1 is None:
            return t_ns * 1e-9, r0, None
        r1 = cv2.remap(g1, *self.map1, cv2.INTER_LINEAR)
        disp = self.sgbm.compute(r0, r1).astype(np.float32) / 16.0
        depth = np.full(disp.shape, np.nan, np.float32)
        valid = disp > 0.5
        depth[valid] = (self.K_rect[0, 0] * self.baseline / disp[valid]).astype(np.float32)
        return t_ns * 1e-9, r0, depth

    def gt_pose_at(self, t):
        """Nearest mocap pose (T_world_imu) within 10 ms, else None."""
        i = np.searchsorted(self.gt_t, t)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(self.gt_t) and abs(self.gt_t[j] - t) < 0.01:
                if best is None or abs(self.gt_t[j] - t) < abs(self.gt_t[best] - t):
                    best = j
        if best is None:
            return None
        return self.gt_p[best], self.gt_q[best]

"""Frame-to-frame RGB-D ICP visual odometry (OpenCV contrib `rgbd` module).

`step()` returns (ok, D, t_src, t_dst) where D is the 4x4 pose of the new camera frame expressed in
the source camera frame (T_src^-1 * T_dst). The source frame only advances on success; after more than
`max_fails` consecutive failures the current frame becomes the new source (re-seed).
"""
import numpy as np
import cv2


class RgbdIcpVO:
    def __init__(self, K, max_depth=4.0, max_depth_diff=0.05, max_rotation=15, max_translation=0.15,
                 min_depth=0.0, max_fails=10):
        o = cv2.rgbd.RgbdICPOdometry_create()
        o.setCameraMatrix(K.astype(np.float64))
        o.setMaxDepth(max_depth)
        o.setMaxDepthDiff(max_depth_diff)
        o.setMaxRotation(max_rotation)
        o.setMaxTranslation(max_translation)
        o.setMinDepth(min_depth)
        o.setIterationCounts(np.array([[10, 5, 3]], np.int32))
        o.setMinGradientMagnitudes(np.array([[5, 2, 1]], np.int32))
        self.odo = o
        self.max_fails = max_fails
        self.last_rt = np.eye(4)
        self.source = None  # (gray, depth, t)
        self.fail_count = 0
        self.fails = 0
        self.resets = 0
        self.calls = 0

    def step(self, gray, depth, t):
        if self.source is None:
            self.source = (gray, depth, t)
            return False, None, None, None
        if self.fail_count > self.max_fails:
            self.source = (gray, depth, t)        # re-seed on the current frame
            self.fail_count = 0
            self.resets += 1
            return False, None, None, None
        src_g, src_d, src_t = self.source
        self.calls += 1
        try:
            ok, rt = self.odo.compute(src_g, src_d, None, gray, depth, None, initRt=self.last_rt)
        except cv2.error:
            ok, rt = False, None
        if ok and rt is not None and np.all(np.isfinite(rt)):
            self.last_rt = rt.copy()
            self.fail_count = 0
            D = np.linalg.inv(rt)                 # OpenCV returns dst->src; we want the pose of dst in src
            self.source = (gray, depth, t)
            return True, D, src_t, t
        self.fail_count += 1
        self.fails += 1
        return False, None, None, None


def vo_sources(steps, max_fails=10):
    """Re-derive, from a list of cached (ok, D, ...) results, which earlier frame each successful D is
    relative to (src_of[i]) and where the odometry re-seeded (resets). Filters need this to keep their
    cloned pose on the same frame as the VO source."""
    src_of, resets = {}, set()
    src, fc = None, 0
    for i, (ok, *_rest) in enumerate(steps):
        if src is None:
            src = i
            continue
        if fc > max_fails:
            src, fc = i, 0
            resets.add(i)
            continue
        if ok:
            src_of[i] = src
            src, fc = i, 0
        else:
            fc += 1
    return src_of, resets

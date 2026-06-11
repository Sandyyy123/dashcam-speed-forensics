"""Road-feature tracking with pyramidal Lucas-Kanade optical flow.

Tracks Shi-Tomasi corners restricted to the road region (lower frame).
Because the road is static, the metric displacement of road features between
frames equals the ego-vehicle displacement.
"""
import cv2
import numpy as np

LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
FEATURE_PARAMS = dict(maxCorners=300, qualityLevel=0.01, minDistance=12, blockSize=7)


def road_mask(shape, top_frac=0.60):
    """Mask selecting the road region: lower part of the frame."""
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[int(h * top_frac):, :] = 255
    return mask


def track_pairs(video_path, max_frames=None):
    """Yield (frame_idx, prev_pts, curr_pts) matched point pairs per frame.

    Points are re-detected each frame: for displacement measurement we only
    need frame-to-frame correspondence, and fresh detection avoids tracker
    drift accumulating into the measurement.
    """
    cap = cv2.VideoCapture(video_path)
    ok, prev = cap.read()
    if not ok:
        cap.release()
        raise IOError(f"cannot read first frame: {video_path}")
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    mask = road_mask(prev_gray.shape)

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and idx >= max_frames):
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        p0 = cv2.goodFeaturesToTrack(prev_gray, mask=mask, **FEATURE_PARAMS)
        if p0 is not None and len(p0) >= 8:
            p1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **LK_PARAMS)
            # forward-backward check: re-track p1 back to frame A and keep
            # only points that return to their origin (sub-pixel consistency)
            p0r, status_b, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **LK_PARAMS)
            fb_err = np.linalg.norm(p0.reshape(-1, 2) - p0r.reshape(-1, 2), axis=1)
            good = (status.ravel() == 1) & (status_b.ravel() == 1) & (fb_err < 0.8)
            if good.sum() >= 8:
                yield idx, p0.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]

        prev_gray = gray
        idx += 1
    cap.release()

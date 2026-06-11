"""Synthetic road scene at a known speed - the pipeline's ground truth.

Renders a forward-view road with standard lane markings moving past the
camera at an exact, configurable speed. Running the estimation pipeline on
this footage and comparing to the known speed gives the method error.
"""
import cv2
import numpy as np

from .calibration import ground_homography

STRIPE_M = 3.05   # 10 ft lane-marking stripe (MUTCD)
GAP_M = 9.14      # 30 ft gap


def render(path, speed_kmh=62.0, fps=30.0, seconds=8.0,
           w=1280, h=720, lane_width_m=3.7):
    """Write a synthetic dashcam clip at exactly speed_kmh."""
    H = ground_homography(w, h, lane_width_m=lane_width_m)
    Hinv = np.linalg.inv(H)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    v_ms = speed_kmh / 3.6
    cycle = STRIPE_M + GAP_M
    n_frames = int(seconds * fps)
    rng = np.random.default_rng(42)
    # static speckle texture on the road surface gives the tracker corners,
    # like real asphalt aggregate
    speckle = [(rng.uniform(0.2, lane_width_m - 0.2), rng.uniform(0, 120),
                int(rng.integers(60, 110))) for _ in range(2200)]

    for i in range(n_frames):
        travel = v_ms * (i / fps)
        img = np.full((h, w, 3), 28, dtype=np.uint8)
        img[:int(h * 0.55)] = (90, 70, 50)          # sky
        img[int(h * 0.55):] = (45, 45, 48)          # asphalt

        def to_px(X, Y):
            p = Hinv @ np.array([X, Y, 1.0])
            return int(p[0] / p[2]), int(p[1] / p[2])

        # asphalt speckle (moves toward camera as we travel)
        for X, Y0, shade in speckle:
            Y = (Y0 - travel) % 120.0
            if 0.3 < Y < 30.0:
                x, y = to_px(X, Y)
                if 0 <= x < w and int(h * 0.55) < y < h:
                    cv2.circle(img, (x, y), max(1, int(4 / (1 + Y * 0.2))),
                               (shade, shade, shade), -1)

        # center dashed line, correct stripe/gap cycle
        offset = travel % cycle
        Y = -offset
        while Y < 35.0:
            y0, y1 = max(Y, 0.3), min(Y + STRIPE_M, 35.0)
            if y1 > y0:
                a = to_px(lane_width_m / 2 - 0.06, y0)
                b = to_px(lane_width_m / 2 + 0.06, y1)
                cv2.rectangle(img, a, b, (200, 200, 205), -1)
            Y += cycle

        # solid edge lines
        for X in (0.0, lane_width_m):
            a, b = to_px(X, 0.3), to_px(X, 35.0)
            cv2.line(img, a, b, (170, 170, 175), 3)

        writer.write(img)
    writer.release()
    return path

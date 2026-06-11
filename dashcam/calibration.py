"""Ground-plane calibration.

Maps road-surface pixels to metric ground coordinates with a homography
anchored to known references. In this demo the reference is standard lane
geometry (lane width, e.g. 3.7 m US interstate); in casework it is surveyed
distances at the scene.
"""
import cv2
import numpy as np


def ground_homography(frame_w, frame_h, lane_width_m=3.7,
                      near_y_frac=0.95, far_y_frac=0.62,
                      near_half_frac=0.42, far_half_frac=0.06,
                      depth_m=30.0):
    """Build image->ground homography from a trapezoid on the road.

    The trapezoid spans the ego lane: wide at the bottom of the frame
    (near the bumper), narrow at the vanishing-point side. Its real-world
    shape is a rectangle lane_width_m wide and depth_m long.

    Returns H (3x3) mapping pixel (x, y, 1) -> ground (X_m, Y_m, 1),
    X lateral, Y longitudinal (direction of travel).
    """
    cx = frame_w / 2.0
    near_y, far_y = frame_h * near_y_frac, frame_h * far_y_frac
    src = np.float32([
        [cx - frame_w * near_half_frac, near_y],   # near left
        [cx + frame_w * near_half_frac, near_y],   # near right
        [cx + frame_w * far_half_frac,  far_y],    # far right
        [cx - frame_w * far_half_frac,  far_y],    # far left
    ])
    dst = np.float32([
        [0.0,          0.0],
        [lane_width_m, 0.0],
        [lane_width_m, depth_m],
        [0.0,          depth_m],
    ])
    return cv2.getPerspectiveTransform(src, dst)


def pixels_to_ground(points_px, H):
    """Project Nx2 pixel coordinates to metric ground coordinates."""
    pts = np.asarray(points_px, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)

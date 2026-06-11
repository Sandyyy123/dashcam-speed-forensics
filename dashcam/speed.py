"""Speed profile computation from tracked road features."""
import numpy as np

from .calibration import pixels_to_ground


def per_frame_speeds(pair_iter, H, fps):
    """Compute per-frame ego speed (km/h) from matched road-feature pairs.

    For each frame pair, project both point sets to ground coordinates and
    take the median longitudinal displacement across tracks. Median rejects
    outlier tracks (moving vehicles, shadows, wiper sweeps).
    """
    frames, speeds = [], []
    for idx, p0, p1 in pair_iter:
        g0 = pixels_to_ground(p0, H)
        g1 = pixels_to_ground(p1, H)
        dy = g0[:, 1] - g1[:, 1]      # road features flow toward the camera
        dy = dy[(dy > -0.5) & (dy < 5.0)]  # physically plausible per-frame range
        if len(dy) < 5:
            continue
        v_ms = np.median(dy) * fps
        frames.append(idx)
        speeds.append(v_ms * 3.6)
    return np.array(frames), np.array(speeds)


def smooth(speeds, window=15):
    """Centered rolling median; robust to single-frame glitches."""
    if len(speeds) < window:
        return speeds.copy()
    out = np.empty_like(speeds)
    half = window // 2
    for i in range(len(speeds)):
        lo, hi = max(0, i - half), min(len(speeds), i + half + 1)
        out[i] = np.median(speeds[lo:hi])
    return out


def summarize(frames, speeds_kmh, fps):
    """Summary statistics for the forensic conclusion."""
    if len(speeds_kmh) == 0:
        return {"n": 0}
    s = np.asarray(speeds_kmh)
    return {
        "n": int(len(s)),
        "t_start_s": round(float(frames[0]) / fps, 2),
        "t_end_s": round(float(frames[-1]) / fps, 2),
        "mean_kmh": round(float(s.mean()), 1),
        "median_kmh": round(float(np.median(s)), 1),
        "p5_kmh": round(float(np.percentile(s, 5)), 1),
        "p95_kmh": round(float(np.percentile(s, 95)), 1),
        "mean_mph": round(float(s.mean()) * 0.621371, 1),
        "median_mph": round(float(np.median(s)) * 0.621371, 1),
    }

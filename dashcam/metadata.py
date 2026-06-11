"""Frame timing verification.

The fps stamped in a video container is nominal. Forensic speed work derives
the true frame interval from decoded frame count vs container duration,
because a 1% timing error is a 1% speed error.
"""
import json
import shutil
import subprocess

import cv2


def probe_container(path):
    """Return container metadata via ffprobe when available, else None."""
    if shutil.which("ffprobe") is None:
        return None
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return json.loads(out.stdout) if out.returncode == 0 else None
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        return None


def verify_timing(path):
    """Cross-check nominal fps against decoded frames / duration.

    Returns dict with nominal_fps, decoded_frames, duration_s, true_fps,
    and a dropped_frames flag when nominal and true fps disagree > 0.5%.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    nominal_fps = cap.get(cv2.CAP_PROP_FPS)
    header_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # decode-count the frames; header counts lie on some dashcam firmwares
    decoded = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        decoded += 1
    cap.release()

    duration = None
    meta = probe_container(path)
    if meta and "format" in meta and "duration" in meta["format"]:
        duration = float(meta["format"]["duration"])

    if duration:
        true_fps = decoded / duration
    else:
        true_fps = nominal_fps  # no independent clock available

    drift = abs(true_fps - nominal_fps) / nominal_fps if nominal_fps else 0.0
    return {
        "nominal_fps": nominal_fps,
        "header_frames": header_frames,
        "decoded_frames": decoded,
        "duration_s": duration,
        "true_fps": true_fps,
        "fps_drift_pct": round(drift * 100, 3),
        "dropped_frames_suspected": drift > 0.005,
    }

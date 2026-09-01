> **⚠️ Proprietary — All Rights Reserved.** © 2026 Sandeep Grover. This repository is licensed to Sandeep Grover and may **not** be used, run, copied, modified, distributed, or used to train models without prior written permission. Public visibility does not grant a license. See [LICENSE](LICENSE).

---

# Dashcam Speed Forensics

Forensic vehicle speed estimation from dashcam video using photogrammetry and
optical flow, with built-in ground-truth validation on synthetic footage.

This is a demonstration pipeline showing the core methodology used for
collision speed analysis from multi-camera (front / rear / left / right)
dashcam systems.

## How it works

```
video file
   |
   v
+-------------------+     +----------------------+     +------------------+
| 1. METADATA       | --> | 2. GROUND-PLANE      | --> | 3. FEATURE       |
|    ffprobe fps,   |     |    CALIBRATION       |     |    TRACKING      |
|    frame count,   |     |    homography from   |     |    optical flow  |
|    duration check |     |    lane geometry     |     |    on road plane |
+-------------------+     +----------------------+     +------------------+
                                                              |
                                                              v
+-------------------+     +----------------------+     +------------------+
| 6. HTML REPORT    | <-- | 5. SPEED PROFILE     | <-- | 4. DISPLACEMENT  |
|    speed-time     |     |    median filter +   |     |    pixel -> m    |
|    curve, stats,  |     |    rolling smoothing |     |    per frame     |
|    uncertainty    |     |    km/h + mph        |     |    via homography|
+-------------------+     +----------------------+     +------------------+
```

### Method summary

1. **Frame timing verification** - the nominal frame rate stamped in the
   container is not trusted. True fps is derived from container duration and
   decoded frame count; dropped frames shift speed estimates and must be
   detected first.
2. **Ground-plane calibration** - a homography maps image pixels in the road
   region to metric ground coordinates, anchored to known references
   (standard lane width, lane-marking stripe/gap cycle).
3. **Feature tracking** - Shi-Tomasi corners on the road surface tracked with
   pyramidal Lucas-Kanade optical flow, restricted to the lower (road) region
   of the frame.
4. **Speed computation** - per-frame metric displacement of road features
   equals ego-vehicle displacement (road is static). Median across tracks
   rejects outliers (other vehicles, shadows); a rolling window smooths the
   profile.
5. **Validation** - a synthetic road scene rendered at a *known* speed runs
   through the identical pipeline; recovered speed vs ground truth gives the
   method error.

## Quick start

```bash
pip install -r requirements.txt

# Validate the pipeline against synthetic footage with known ground truth
python main.py --demo

# Analyze a real dashcam clip
python main.py --video clip.mp4 --lane-width 3.7 --out report.html
```

`--demo` renders a synthetic road video at a configurable true speed
(default 62 km/h), runs the full estimation pipeline on it, and reports
estimated vs true speed with percent error.

## Multi-camera extension (production methodology)

With 4 synchronized cameras the same principle extends to:

- **Cross-view object handoff** - a fixed roadside object (pole, joint,
  marking) passes front -> side -> rear views; the time offset across views
  with known camera baseline gives an independent speed estimate.
- **Cross-validation** - each camera yields an independent profile; agreement
  bounds the uncertainty reported in the forensic conclusion.
- **Impact kinematics** - speed-time profile before/at/after impact, braking
  onset detection from deceleration signature.

## Output

`report.html` - self-contained report with speed-time curve, summary
statistics (mean / p50 / p95), method description, and uncertainty notes.

## Limitations of this demo

- Single-camera only; multi-view fusion is project work.
- Calibration here uses assumed lane geometry; casework uses surveyed
  references or total-station measurements when available.
- Not a substitute for a full forensic report with chain-of-custody
  documentation.

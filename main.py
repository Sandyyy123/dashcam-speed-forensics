#!/usr/bin/env python3
"""Dashcam speed forensics - demo pipeline.

Usage:
  python main.py --demo                      # validate against synthetic ground truth
  python main.py --video clip.mp4            # analyze a real clip
"""
import argparse
import os
import sys
import tempfile

from dashcam.calibration import ground_homography
from dashcam.metadata import verify_timing
from dashcam.report import write_report
from dashcam.speed import per_frame_speeds, smooth, summarize
from dashcam.tracking import track_pairs

import cv2


def analyze(video, lane_width, out_html, truth_kmh=None):
    print(f"[1/4] frame timing verification: {video}")
    timing = verify_timing(video)
    fps = timing["true_fps"]
    print(f"      nominal {timing['nominal_fps']:.3f} fps | true {fps:.3f} fps "
          f"| drift {timing['fps_drift_pct']}% "
          f"| dropped frames suspected: {timing['dropped_frames_suspected']}")

    cap = cv2.VideoCapture(video)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    print(f"[2/4] ground-plane calibration ({w}x{h}, lane width {lane_width} m)")
    H = ground_homography(w, h, lane_width_m=lane_width)

    print("[3/4] optical-flow tracking + speed computation")
    frames, speeds = per_frame_speeds(track_pairs(video), H, fps)
    speeds_s = smooth(speeds)
    stats = summarize(frames, speeds_s, fps)
    if not stats.get("n"):
        print("ERROR: no usable speed samples - check road visibility/calibration")
        sys.exit(2)
    print(f"      {stats['n']} samples | median {stats['median_kmh']} km/h "
          f"({stats['median_mph']} mph) | p5-p95 {stats['p5_kmh']}-{stats['p95_kmh']} km/h")

    print(f"[4/4] report -> {out_html}")
    write_report(out_html, os.path.basename(video), timing, stats,
                 frames, speeds_s, fps, truth_kmh=truth_kmh)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", help="dashcam clip to analyze")
    ap.add_argument("--demo", action="store_true",
                    help="render synthetic footage at known speed and validate")
    ap.add_argument("--demo-speed", type=float, default=62.0,
                    help="ground-truth speed for --demo (km/h)")
    ap.add_argument("--lane-width", type=float, default=3.7,
                    help="lane width in meters (calibration reference)")
    ap.add_argument("--out", default="report.html", help="output HTML report")
    args = ap.parse_args()

    if args.demo:
        from dashcam.synthetic import render
        clip = os.path.join(tempfile.gettempdir(), "synthetic_road.mp4")
        print(f"[0/4] rendering synthetic clip at {args.demo_speed} km/h -> {clip}")
        render(clip, speed_kmh=args.demo_speed)
        stats = analyze(clip, args.lane_width, args.out, truth_kmh=args.demo_speed)
        err = abs(stats["median_kmh"] - args.demo_speed) / args.demo_speed * 100
        print(f"\nVALIDATION: true {args.demo_speed} km/h | "
              f"estimated {stats['median_kmh']} km/h | error {err:.1f}%")
    elif args.video:
        analyze(args.video, args.lane_width, args.out)
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

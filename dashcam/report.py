"""Self-contained HTML report with inline SVG speed-time curve."""


def _svg_curve(frames, speeds, fps, w=860, h=300, pad=46):
    if len(speeds) == 0:
        return "<p>No speed samples.</p>"
    t = [f / fps for f in frames]
    smin, smax = min(speeds) * 0.92, max(speeds) * 1.08
    sx = (w - 2 * pad) / max(t[-1] - t[0], 1e-6)
    sy = (h - 2 * pad) / max(smax - smin, 1e-6)
    pts = " ".join(
        f"{pad + (ti - t[0]) * sx:.1f},{h - pad - (si - smin) * sy:.1f}"
        for ti, si in zip(t, speeds))
    grid = ""
    for i in range(5):
        y = pad + i * (h - 2 * pad) / 4
        val = smax - i * (smax - smin) / 4
        grid += (f'<line x1="{pad}" y1="{y:.0f}" x2="{w-pad}" y2="{y:.0f}" '
                 f'stroke="#2a2a3a"/>'
                 f'<text x="{pad-8}" y="{y+4:.0f}" fill="#8888a8" font-size="11" '
                 f'text-anchor="end">{val:.0f}</text>')
    return (f'<svg viewBox="0 0 {w} {h}" style="width:100%;background:#12121a;'
            f'border-radius:10px">{grid}'
            f'<polyline points="{pts}" fill="none" stroke="#6c5ce7" stroke-width="2.5"/>'
            f'<text x="{w/2}" y="{h-8}" fill="#8888a8" font-size="11" '
            f'text-anchor="middle">time (s)</text>'
            f'<text x="14" y="{h/2}" fill="#8888a8" font-size="11" '
            f'transform="rotate(-90 14 {h/2})" text-anchor="middle">km/h</text></svg>')


def write_report(path, video, timing, stats, frames, speeds, fps, truth_kmh=None):
    rows = "".join(
        f"<tr><td>{k}</td><td><b>{v}</b></td></tr>"
        for k, v in stats.items())
    timing_rows = "".join(
        f"<tr><td>{k}</td><td><b>{v}</b></td></tr>"
        for k, v in timing.items())
    truth_block = ""
    if truth_kmh is not None and stats.get("n"):
        err = abs(stats["median_kmh"] - truth_kmh) / truth_kmh * 100
        truth_block = (f'<div class="card"><h3>Ground-truth validation</h3>'
                       f'<p>True speed: <b>{truth_kmh:.1f} km/h</b> &middot; '
                       f'Estimated (median): <b>{stats["median_kmh"]} km/h</b> &middot; '
                       f'Error: <b>{err:.1f}%</b></p></div>')
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Speed Analysis Report</title><style>
body{{background:#0a0a0f;color:#e2e2f0;font-family:system-ui;padding:40px;max-width:980px;margin:auto}}
h1{{font-size:24px}} h3{{color:#a29bfe;margin-bottom:8px}}
.card{{background:#12121a;border:1px solid #2a2a3a;border-radius:12px;padding:22px;margin:18px 0}}
table{{border-collapse:collapse;width:100%;font-size:14px}}
td{{padding:7px 12px;border-bottom:1px solid #2a2a3a}}
.note{{color:#8888a8;font-size:12px}}</style></head><body>
<h1>Vehicle Speed Analysis &mdash; {video}</h1>
<div class="card"><h3>Frame timing verification</h3><table>{timing_rows}</table></div>
<div class="card"><h3>Speed-time profile</h3>{_svg_curve(list(frames), list(speeds), fps)}</div>
<div class="card"><h3>Summary statistics</h3><table>{rows}</table></div>
{truth_block}
<p class="note">Methodology: ground-plane homography photogrammetry with
pyramidal Lucas-Kanade optical flow on road-surface features; median across
tracks per frame; rolling-median smoothing. Demonstration pipeline -
casework adds multi-camera cross-validation and surveyed references.</p>
</body></html>"""
    with open(path, "w") as f:
        f.write(html)
    return path

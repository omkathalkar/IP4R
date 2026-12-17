"""Standalone verification script for Step 2 (Automatic Phase Finder).

Runs Step 1 (LCD extraction) + Step 2 (Phase classification) on a video and saves
per-remote outputs to lcd_qc_v2/outputs/step2/<video_stem>/:
  - phase_timeline.csv              : Per-frame metrics and phase for every remote
  - timeline_chart.png              : Visual timeline showing ALL_ON / SWEEP / NORMAL
  - remote_<k>_best_allon.jpg       : Top-ranked All-ON frame(s) side-by-side
  - remote_<k>_sample_sweep.jpg     : Sample Sweep frame(s) (if present)
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from step1_lcd_extractor import LCDExtractor, stabilize_video_boxes
from step2_phase_finder import FramePhaseInfo, PhaseFinder


PHASE_COLORS = {
    "ALL_ON": (0, 200, 0),    # green
    "SWEEP":  (255, 165, 0),  # orange/blue in BGR -> let's use BGR carefully
    "NORMAL": (200, 200, 0),  # cyan
    "BLANK":  (120, 120, 120),
}
PHASE_BGR = {
    "ALL_ON": (0, 200, 0),
    "SWEEP":  (0, 165, 255),
    "NORMAL": (200, 180, 0),
    "BLANK":  (120, 120, 120),
}


def _draw_timeline_chart(
    summaries: list, total_frames: int, out_path: Path
) -> None:
    """Draw a clean horizontal phase timeline bar + contrast graph per remote."""
    n_remotes = len(summaries)
    w = max(800, min(1600, total_frames * 4))
    row_h = 130
    h = 40 + n_remotes * row_h
    canvas = np.full((h, w, 3), 24, dtype=np.uint8)

    # Legend at top
    lx = 20
    for phase, bgr in PHASE_BGR.items():
        cv2.rectangle(canvas, (lx, 10), (lx + 18, 26), bgr, -1)
        cv2.putText(canvas, phase, (lx + 24, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        lx += 130

    bar_x0, bar_x1 = 150, w - 30
    bar_w = bar_x1 - bar_x0

    for idx, summary in enumerate(summaries):
        y0 = 45 + idx * row_h
        cv2.putText(
            canvas,
            f"Remote {summary.remote_index}",
            (15, y0 + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            canvas,
            f"ALL_ON: {len(summary.allon_indices)}",
            (15, y0 + 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 220, 0),
            1,
        )
        cv2.putText(
            canvas,
            f"SWEEP:  {len(summary.sweep_indices)}",
            (15, y0 + 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 165, 255),
            1,
        )

        n = max(1, len(summary.frames))
        for f in summary.frames:
            px0 = bar_x0 + int(f.frame_idx * bar_w / n)
            px1 = max(px0 + 1, bar_x0 + int((f.frame_idx + 1) * bar_w / n))
            cv2.rectangle(canvas, (px0, y0 + 10), (px1, y0 + 48), PHASE_BGR[f.phase], -1)

            # Contrast bar below timeline
            c_norm = min(1.0, f.contrast / 50.0)
            cy = y0 + 105 - int(c_norm * 45)
            cv2.line(canvas, (px0, y0 + 105), (px0, cy), (200, 200, 200), 1)

        # Highlight top-1 chosen ALL_ON frame
        if summary.top_allon_indices:
            best_idx = summary.top_allon_indices[0]
            bx = bar_x0 + int((best_idx + 0.5) * bar_w / n)
            cv2.line(canvas, (bx, y0 + 4), (bx, y0 + 54), (255, 255, 255), 2)
            cv2.putText(
                canvas,
                f"Best #{best_idx}",
                (min(bx + 4, w - 95), y0 + 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )

    cv2.imwrite(str(out_path), canvas)


def run_step2_test(video_path: Path, cfg: dict, out_root: Path) -> None:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    extractor = LCDExtractor(cfg)
    finder = PhaseFinder(cfg)
    stab_n = int(cfg["step1"].get("stabilize_frames", 10))

    print(f"\n[Step 2] Analyzing phases in: {video_path.name}")
    boxes = stabilize_video_boxes(extractor, video_path, sample_frames=stab_n)
    if not boxes:
        print("  ERROR: Step 1 found no LCD screens!")
        return

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    per_remote_infos: dict[int, list[FramePhaseInfo]] = {i: [] for i in range(1, len(boxes) + 1)}
    per_remote_crops: dict[int, dict[int, np.ndarray]] = {i: {} for i in range(1, len(boxes) + 1)}

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        dets = extractor.crop_with_boxes(frame, boxes)
        for d in dets:
            info = finder.analyze_frame(d.normalized_bgr, frame_idx, fps)
            per_remote_infos[d.remote_index].append(info)
            per_remote_crops[d.remote_index][frame_idx] = d.normalized_bgr
        frame_idx += 1
    cap.release()

    out_dir = out_root / video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    csv_rows = []
    for r_idx in sorted(per_remote_infos.keys()):
        summary = finder.summarize(r_idx, per_remote_infos[r_idx])
        summaries.append(summary)

        print(
            f"  Remote {r_idx}: total={len(summary.frames)} | "
            f"ALL_ON={len(summary.allon_indices)} | "
            f"SWEEP={len(summary.sweep_indices)} | "
            f"NORMAL={len(summary.normal_indices)} | "
            f"BLANK={len(summary.blank_indices)}"
        )
        print(f"    Top ALL_ON frame indices (best-first): {summary.top_allon_indices}")

        for f in summary.frames:
            csv_rows.append({
                "remote": r_idx,
                "frame_idx": f.frame_idx,
                "time_sec": round(f.timestamp_sec, 3),
                "phase": f.phase,
                "contrast": round(f.contrast, 2),
                "total_ink": round(f.total_ink, 4),
                "z1_top_icons": round(f.zone_inks["z1_top_icons"], 4),
                "z2_clocks": round(f.zone_inks["z2_clocks"], 4),
                "z3_temp_fan": round(f.zone_inks["z3_temp_fan"], 4),
                "z4_mid_icons": round(f.zone_inks["z4_mid_icons"], 4),
                "z5_footer": round(f.zone_inks["z5_footer"], 4),
                "allon_score": round(f.allon_score, 4),
            })

        # Save top ALL_ON frames strip
        if summary.top_allon_indices:
            panels = []
            for fidx in summary.top_allon_indices[:3]:
                img = per_remote_crops[r_idx][fidx].copy()
                finfo = summary.frames[fidx]
                cv2.putText(
                    img,
                    f"ALL_ON #{fidx} ({finfo.timestamp_sec:.2f}s)",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    img,
                    f"C={finfo.contrast:.1f} ink={finfo.total_ink:.2f}",
                    (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )
                panels.append(img)
            cv2.imwrite(str(out_dir / f"remote_{r_idx}_best_allon.jpg"), np.hstack(panels))

        # Save sample SWEEP frames strip (start, middle, end of sweep)
        if summary.sweep_indices:
            picks = sorted(set([
                summary.sweep_indices[0],
                summary.sweep_indices[len(summary.sweep_indices) // 2],
                summary.sweep_indices[-1],
            ]))
            panels = []
            for fidx in picks:
                img = per_remote_crops[r_idx][fidx].copy()
                finfo = summary.frames[fidx]
                cv2.putText(
                    img,
                    f"SWEEP #{fidx} ({finfo.timestamp_sec:.2f}s)",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2,
                )
                panels.append(img)
            cv2.imwrite(str(out_dir / f"remote_{r_idx}_sample_sweep.jpg"), np.hstack(panels))

    # Write CSV & timeline chart
    csv_path = out_dir / "phase_timeline.csv"
    if csv_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    _draw_timeline_chart(summaries, frame_idx, out_dir / "timeline_chart.png")
    print(f"  Outputs saved to: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Step 2: Automatic Phase Finder")
    parser.add_argument("--video", required=True, help="Path to input .mp4 video")
    parser.add_argument("--config", default=str(ROOT / "config" / "settings.yaml"))
    parser.add_argument("--out", default=str(ROOT / "outputs" / "step2"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_step2_test(Path(args.video), cfg, Path(args.out))


if __name__ == "__main__":
    main()

"""Standalone verification script for Step 1 (LCD Extraction).

Outputs saved to lcd_qc_v2/outputs/step1/<video_stem>/:
  - detection_overlay.jpg       : Full frame showing detected Remote 1 / Remote 2 boxes
  - side_by_side_preview.jpg    : Normalized 480x640 LCD crops side-by-side
  - remote_<k>/frame_XXXX.jpg   : Sample cropped frames across the video
  - cropped_preview.mp4         : Side-by-side cropped LCD video for easy visual review
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from step1_lcd_extractor import LCDExtractor, stabilize_video_boxes


def run_step1_test(video_path: Path, cfg: dict, out_root: Path, save_video: bool = True) -> None:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    extractor = LCDExtractor(cfg)
    s1_cfg = cfg["step1"]
    stab_n = int(s1_cfg.get("stabilize_frames", 10))

    print(f"\n[Step 1] Testing video: {video_path.name}")
    boxes = stabilize_video_boxes(extractor, video_path, sample_frames=stab_n)
    if not boxes:
        print("  ERROR: No LCD screens detected in this video!")
        return

    print(f"  Detected {len(boxes)} remote LCD(s):")
    for idx, b in enumerate(boxes, start=1):
        print(f"    Remote {idx}: bbox={b} (w={b[2]-b[0]}, h={b[3]-b[1]})")

    out_dir = out_root / video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    sample_indices = set(np.linspace(0, max(0, total_frames - 1), num=min(8, total_frames), dtype=int).tolist())
    writer = None
    overlay_saved = False

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        dets = extractor.crop_with_boxes(frame, boxes)

        # Save full-frame overlay on an early frame & midpoint frame
        if not overlay_saved or frame_idx == total_frames // 2:
            vis = frame.copy()
            for d in dets:
                x1, y1, x2, y2 = d.bbox
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(
                    vis,
                    f"Remote {d.remote_index} LCD",
                    (x1, max(30, y1 - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                )
            tag = "start" if not overlay_saved else "mid"
            cv2.imwrite(str(out_dir / f"detection_overlay_{tag}.jpg"), vis)
            overlay_saved = True

        # Build side-by-side normalized LCD canvas
        labeled_crops = []
        for d in dets:
            panel = d.normalized_bgr.copy()
            cv2.putText(
                panel,
                f"Remote {d.remote_index} | frame {frame_idx}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            labeled_crops.append(panel)

            if frame_idx in sample_indices:
                r_dir = out_dir / f"remote_{d.remote_index}"
                r_dir.mkdir(exist_ok=True)
                cv2.imwrite(str(r_dir / f"frame_{frame_idx:04d}.jpg"), d.normalized_bgr)

        canvas = np.hstack(labeled_crops)
        if frame_idx == total_frames // 2 or frame_idx in sample_indices:
            cv2.imwrite(str(out_dir / "side_by_side_preview.jpg"), canvas)

        if save_video:
            if writer is None:
                ch, cw = canvas.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_dir / "cropped_preview.mp4"), fourcc, fps, (cw, ch))
            writer.write(canvas)

        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    print(f"  Processed {frame_idx} frames. Outputs saved to: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Step 1: LCD Detection & Cropping")
    parser.add_argument("--video", required=True, help="Path to input .mp4 video")
    parser.add_argument("--config", default=str(ROOT / "config" / "settings.yaml"))
    parser.add_argument("--out", default=str(ROOT / "outputs" / "step1"))
    parser.add_argument("--no-video", action="store_true", help="Skip writing cropped_preview.mp4")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_step1_test(Path(args.video), cfg, Path(args.out), save_video=not args.no_video)


if __name__ == "__main__":
    main()

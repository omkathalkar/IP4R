"""End-to-End QC Runner (Single Video or Batch Dataset Evaluation).

Examples:
  # Single video (1 or 2 remotes):
  python lcd_qc_v2/scripts/run_qc.py --video "C:\\Users\\Mohit\\Downloads\\video@12FPS_20261209_174338 (1).mp4"

  # Batch evaluation over a dataset containing GOOD/ and NOT GOOD/ subfolders:
  python lcd_qc_v2/scripts/run_qc.py --dataset "Aug-28-2026/12 FPS"
"""
from __future__ import annotations

import argparse
from datetime import datetime
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from step4_pipeline import LCDQCPipeline


def _save_video_outputs(
    pipeline: LCDQCPipeline, res, out_dir: Path, save_video: bool = False
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    overlays = [rv.overlay_bgr for rv in res.remotes if rv.overlay_bgr is not None]
    if overlays:
        canvas = np.hstack(overlays)
        cv2.imwrite(str(out_dir / f"{Path(res.video_path).stem}_verdict.jpg"), canvas)
    if save_video:
        out_mp4 = out_dir / f"{Path(res.video_path).stem}_annotated.mp4"
        pipeline.render_annotated_video(res.video_path, res, out_mp4)


def run_single(
    pipeline: LCDQCPipeline, video_path: Path, out_dir: Path, save_video: bool = False
) -> None:
    t0 = time.time()
    res = pipeline.inspect_video(video_path)
    dt = time.time() - t0
    _save_video_outputs(pipeline, res, out_dir, save_video=save_video)

    print(f"\n=== QC RESULT: {video_path.name} ({dt:.2f}s) ===")
    print(f"Overall Verdict: {res.overall_verdict}")
    for rv in res.remotes:
        print(
            f"  Remote {rv.remote_index}: {rv.verdict} | {rv.reason} "
            f"(ALL_ON={rv.n_allon_frames}, SWEEP={rv.n_sweep_frames}, ECC={rv.best_ecc_cc:.3f})"
        )
        if rv.best_inspection and rv.failed_rois:
            for rs in rv.best_inspection.roi_scores:
                if not rs.passed:
                    print(f"    - FAIL {rs.name}: {rs.reason}")
    print(f"Saved overlay image to: {out_dir}")


def run_batch(
    pipeline: LCDQCPipeline, dataset_dir: Path, out_dir: Path, save_video: bool = False
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    has_gt_dirs = (dataset_dir / "GOOD").exists() or (dataset_dir / "NOT GOOD").exists()

    if has_gt_dirs:
        groups = []
        for gt_label in ["GOOD", "NOT GOOD"]:
            sub = dataset_dir / gt_label
            if sub.exists():
                groups.append((gt_label, sorted(sub.glob("*.mp4"))))
    else:
        groups = [("UNLABELED", sorted(dataset_dir.rglob("*.mp4")))]

    for group_label, videos in groups:
        for idx, vid in enumerate(videos, start=1):
            t0 = time.time()
            res = pipeline.inspect_video(vid)
            dt = time.time() - t0
            rel_parent = vid.parent.relative_to(dataset_dir)
            verdict_dir = out_dir / rel_parent / res.overall_verdict
            _save_video_outputs(pipeline, res, verdict_dir, save_video=save_video)

            per_r_summary = " | ".join(
                f"R{r.remote_index}:{r.verdict}" for r in res.remotes
            )
            failed_all = ", ".join(
                f"R{r.remote_index}:{','.join(r.failed_rois)}"
                for r in res.remotes if r.failed_rois
            )
            reasons = " | ".join(f"R{r.remote_index}: {r.reason}" for r in res.remotes)

            src_tag = str(rel_parent) if str(rel_parent) != "." else group_label
            print(
                f"[{src_tag} {idx}/{len(videos)}] {vid.name}: {res.overall_verdict} "
                f"[{per_r_summary}] ({dt:.1f}s)"
            )
            row = {
                "Video Name": vid.name,
                "Source Folder": src_tag,
                "Overall Verdict": res.overall_verdict,
                "Per Remote": per_r_summary,
                "Reason": reasons,
                "Failed ROIs": failed_all,
                "Min ECC": round(min((r.best_ecc_cc for r in res.remotes), default=0.0), 3),
                "Time (s)": round(dt, 2),
            }
            if has_gt_dirs:
                row["Ground Truth"] = group_label
            rows.append(row)

    if not rows:
        print(f"No .mp4 videos found in: {dataset_dir}")
        return

    df = pd.DataFrame(rows)
    excel_path = out_dir / "evaluation_report.xlsx"
    df.to_excel(excel_path, index=False)

    print("\n================ SUMMARY ================")
    if has_gt_dirs:
        print(df.groupby(["Ground Truth", "Overall Verdict"]).size().to_string())
        good_df = df[df["Ground Truth"] == "GOOD"]
        bad_df = df[df["Ground Truth"] == "NOT GOOD"]
        good_ok = int((good_df["Overall Verdict"] == "PASS").sum())
        bad_ok = int((bad_df["Overall Verdict"] == "FAIL").sum())
        correct_total = good_ok + bad_ok
        print(f"\nGOOD accuracy:     {good_ok}/{len(good_df)} PASS")
        print(f"NOT GOOD accuracy: {bad_ok}/{len(bad_df)} FAIL")
        print(f"Overall accuracy:  {correct_total}/{len(df)} ({100.0 * correct_total / max(1, len(df)):.1f}%)")
    else:
        print(df.groupby(["Source Folder", "Overall Verdict"]).size().to_string())
    print(f"Saved report: {excel_path}")
    print(f"Saved overlays: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LCD QC v2 End-to-End Pipeline")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", help="Path to a single .mp4 video")
    group.add_argument("--dataset", help="Path to dataset root containing GOOD/ and NOT GOOD/")
    parser.add_argument("--config", default=str(ROOT / "config" / "settings.yaml"))
    parser.add_argument("--out", default=str(ROOT / "outputs" / "final"))
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Also render an annotated MP4 video showing live phase & ROI boxes",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pipeline = LCDQCPipeline(cfg, ROOT)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.video:
        run_single(
            pipeline, Path(args.video), Path(args.out) / f"single_{run_tag}", save_video=args.save_video
        )
    else:
        run_batch(
            pipeline,
            Path(args.dataset),
            Path(args.out) / f"{Path(args.dataset).name}_{run_tag}",
            save_video=args.save_video,
        )


if __name__ == "__main__":
    main()

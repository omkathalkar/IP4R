"""Worker bridge running LCDQCPipeline and producing overlay + JSON matching server_v2."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

_ROOT_DIR = Path(__file__).resolve().parent.parent
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from step4_pipeline import LCDQCPipeline, RemoteVerdict, VideoQCResult


def build_pipeline(cfg: dict, root_dir: Path = _ROOT_DIR) -> LCDQCPipeline:
    """Instantiate LCDQCPipeline from loaded settings YAML."""
    return LCDQCPipeline(cfg, root_dir)


def _render_fallback_panel(rv: RemoteVerdict, width: int = 480, height: int = 640) -> np.ndarray:
    """Create a dark diagnostic panel when no aligned overlay image is available."""
    panel = np.full((height, width, 3), 24, dtype=np.uint8)
    color = (0, 200, 0) if rv.verdict == "PASS" else (0, 180, 255) if rv.verdict == "MANUAL_CHECK" else (30, 30, 220)
    cv2.putText(panel, f"R{rv.remote_index}: {rv.verdict}", (24, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    cv2.putText(panel, rv.reason[:48], (24, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    return panel


def _compose_overlay(result: VideoQCResult) -> np.ndarray:
    """Stitch per-remote overlay images side-by-side into a single JPEG canvas."""
    panels = [
        rv.overlay_bgr if rv.overlay_bgr is not None else _render_fallback_panel(rv)
        for rv in result.remotes
    ]
    if not panels:
        canvas = np.full((320, 480, 3), 24, dtype=np.uint8)
        cv2.putText(canvas, f"{result.overall_verdict}: No remotes detected", (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 255), 2, cv2.LINE_AA)
        return canvas

    target_h = max(p.shape[0] for p in panels)
    padded = []
    for i, p in enumerate(panels):
        if p.shape[0] != target_h:
            scale = target_h / p.shape[0]
            p = cv2.resize(p, (int(round(p.shape[1] * scale)), target_h))
        padded.append(p)
        if i < len(panels) - 1:
            padded.append(np.full((target_h, 8, 3), 15, dtype=np.uint8))
    return cv2.hconcat(padded)


def process_video(
    job_id: str,
    video_path: str,
    job_dir: Path,
    pipeline: LCDQCPipeline,
) -> dict:
    """Run LCDQCPipeline on an uploaded video and return API-compatible result dict."""
    t0 = time.perf_counter()
    res = pipeline.inspect_video(video_path)
    t_ms = (time.perf_counter() - t0) * 1000.0

    job_dir.mkdir(parents=True, exist_ok=True)
    overlay = _compose_overlay(res)
    cv2.imwrite(str(job_dir / "overlay.jpg"), overlay)

    roi_results: list[dict] = []
    all_failed_rois: list[str] = []
    remotes_payload: list[dict] = []

    for rv in res.remotes:
        ghost_set = set(rv.ghost_rois)
        r_rois: list[dict] = []
        if rv.best_inspection is not None:
            for rs in rv.best_inspection.roi_scores:
                is_ghost = rs.name in ghost_set
                passed = rs.passed and not is_ghost
                reason = "Sweep ghost / post-idle stuck" if is_ghost else rs.reason
                entry = {
                    "remote": rv.remote_index,
                    "name": rs.name,
                    "kind": rs.kind,
                    "nc_ratio": round(float(rs.nc_ratio), 3),
                    "seg_recall": round(float(rs.seg_recall), 3),
                    "norm_ssim": round(float(rs.norm_ssim), 3),
                    "min_sub_nc": round(float(rs.min_sub_nc), 3),
                    "passed": passed,
                    "reason": reason,
                    # Legacy keys preserved for older clients
                    "coverage": round(float(rs.seg_recall), 3),
                    "min_cov": round(float(rs.nc_ratio), 3),
                }
                r_rois.append(entry)
                roi_results.append(entry)

        for fname in rv.failed_rois:
            all_failed_rois.append(f"R{rv.remote_index}:{fname}")

        remotes_payload.append({
            "remote_index": rv.remote_index,
            "verdict": rv.verdict,
            "reason": rv.reason,
            "n_allon_frames": rv.n_allon_frames,
            "n_sweep_frames": rv.n_sweep_frames,
            "best_frame_idx": rv.best_frame_idx,
            "best_ecc_cc": round(float(rv.best_ecc_cc), 3),
            "failed_rois": list(rv.failed_rois),
            "ghost_rois": list(rv.ghost_rois),
            "roi_scores": r_rois,
        })

    passed = res.overall_verdict == "PASS"
    return {
        "job_id": job_id,
        "passed": passed,
        "verdict": res.overall_verdict,
        "failed_rois": all_failed_rois,
        "roi_results": roi_results,
        "remotes": remotes_payload,
        "inference_ms": round(t_ms, 1),
    }

"""Step 4: End-to-End Multi-Remote QC Pipeline.

Checks 3 stages per remote independently:
  1) ALL_ON burst: align top-K frames & verify every icon, label, and 7-segment digit
  2) Before-ALL_ON SWEEP: check Must-Be-OFF icon zones for faint/dark ghost shorts
  3) Post-ALL_ON IDLE (when present): check for impossible simultaneous stuck modes
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np

from step1_lcd_extractor import LCDExtractor, stabilize_video_boxes
from step2_phase_finder import FramePhaseInfo, PhaseFinder
from step3_align_inspect import FrameInspection, GoldenInspector, ROIScore


@dataclass
class RemoteVerdict:
    remote_index: int
    verdict: str                    # "PASS" | "FAIL" | "MANUAL_CHECK"
    reason: str
    n_allon_frames: int
    n_sweep_frames: int
    best_frame_idx: int | None
    best_ecc_cc: float
    lcd_bbox: tuple[int, int, int, int] | None = None
    failed_rois: list[str] = field(default_factory=list)
    ghost_rois: list[str] = field(default_factory=list)
    sweep_frame_indices: set[int] = field(default_factory=set)
    best_inspection: FrameInspection | None = None
    overlay_bgr: np.ndarray | None = None


@dataclass
class VideoQCResult:
    video_path: str
    overall_verdict: str            # "PASS" if all remotes PASS, else worst verdict
    remotes: list[RemoteVerdict] = field(default_factory=list)


def _find_pre_allon_sweep_window(
    frames: list[FramePhaseInfo], first_allon_pos: int
) -> list[int]:
    """Identify true SWEEP frame indices strictly before the ALL_ON burst.

    Skips pre-test idle screens (at t=0) by starting after the lowest-ink reset
    point prior to ALL_ON, then keeping frames with active digits (contrast >= 12)
    where lower icons (z4) are not fully lit.
    """
    if first_allon_pos <= 2:
        return []

    pre = frames[:first_allon_pos]
    # Find reset valley (minimum total_ink prior to ALL_ON, usually around BLANK/18:88 start)
    min_pos = min(range(len(pre)), key=lambda i: pre[i].total_ink)
    # If there is a clear reset drop, sweep runs from right after min_pos up to ALL_ON;
    # otherwise (if video started mid-sweep) sweep runs from start up to ALL_ON.
    sweep_start = min_pos + 1 if pre[min_pos].total_ink < 0.06 else 0

    candidates = [
        f.frame_idx
        for f in pre[sweep_start:]
        if f.phase != "BLANK"
        and f.contrast >= 12.0
        and f.zone_inks.get("z4_mid_icons", 0.0) < 0.045
        and f.total_ink < 0.145
    ]
    return candidates


def _find_post_allon_idle_frame(
    frames: list[FramePhaseInfo], last_allon_pos: int
) -> int | None:
    """Return a clean idle frame strictly after the ALL_ON burst (if video returns to idle)."""
    post = [
        f
        for f in frames[last_allon_pos + 1:]
        if f.phase != "ALL_ON" and f.phase != "BLANK" and f.contrast >= 15.0 and f.total_ink < 0.14
    ]
    if len(post) < 2:
        return None
    # Pick the second-to-last clean frame (avoids abrupt end-of-video fade)
    return post[-2].frame_idx


class LCDQCPipeline:
    """Complete end-to-end QC pipeline supporting 1, 2, or N remotes per video."""

    def __init__(self, cfg: dict, root_dir: Path):
        self.cfg = cfg
        self.root_dir = root_dir
        self.extractor = LCDExtractor(cfg)
        self.phase_finder = PhaseFinder(cfg)
        self.inspector = GoldenInspector(cfg, root_dir)

        s4 = cfg.get("step4", {})
        self.stab_frames = int(cfg["step1"].get("stabilize_frames", 10))
        self.frame_stride = max(1, int(cfg.get("step2", {}).get("frame_stride", 2)))
        self.sweep_ghost_min_frames = int(s4.get("sweep_ghost_min_frames", 2))
        self.sweep_sample_count = int(s4.get("sweep_sample_count", 6))
        self.min_failed_rois = int(s4.get("min_failed_rois_to_fail", 1))

    def inspect_video(self, video_path: str | Path) -> VideoQCResult:
        video_path = Path(video_path)
        boxes = stabilize_video_boxes(self.extractor, video_path, sample_frames=self.stab_frames)
        if not boxes:
            return VideoQCResult(
                video_path=str(video_path),
                overall_verdict="MANUAL_CHECK",
                remotes=[
                    RemoteVerdict(
                        remote_index=1,
                        verdict="MANUAL_CHECK",
                        reason="No LCD screens detected",
                        n_allon_frames=0,
                        n_sweep_frames=0,
                        best_frame_idx=None,
                        best_ecc_cc=0.0,
                    )
                ],
            )

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 12.0

        per_remote_infos: dict[int, list[FramePhaseInfo]] = {i: [] for i in range(1, len(boxes) + 1)}
        per_remote_crops: dict[int, dict[int, np.ndarray]] = {i: {} for i in range(1, len(boxes) + 1)}

        frame_idx = 0
        while True:
            if frame_idx % self.frame_stride != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue
            ret, frame = cap.read()
            if not ret:
                break
            dets = self.extractor.crop_with_boxes(frame, boxes)
            for d in dets:
                info = self.phase_finder.analyze_frame(d.normalized_bgr, frame_idx, fps)
                per_remote_infos[d.remote_index].append(info)
                # Keep non-blank crops indexed by frame_idx for ALL_ON, sweep, and post-idle checks
                if info.phase != "BLANK":
                    per_remote_crops[d.remote_index][frame_idx] = d.normalized_bgr
            frame_idx += 1
        cap.release()

        remote_verdicts: list[RemoteVerdict] = []
        for r_idx in sorted(per_remote_infos.keys()):
            infos = per_remote_infos[r_idx]
            summary = self.phase_finder.summarize(r_idx, infos)
            crops = per_remote_crops[r_idx]

            # Determine candidate ALL_ON (or highest-ink fallback) frames
            candidate_indices = list(summary.top_allon_indices)
            if not candidate_indices:
                non_blank = sorted(
                    [f for f in infos if f.phase != "BLANK"],
                    key=lambda f: f.total_ink * f.contrast,
                    reverse=True,
                )
                candidate_indices = [f.frame_idx for f in non_blank[:3]]

            if not candidate_indices:
                remote_verdicts.append(
                    RemoteVerdict(
                        remote_index=r_idx,
                        verdict="MANUAL_CHECK",
                        reason="No usable LCD frames found",
                        n_allon_frames=0,
                        n_sweep_frames=len(summary.sweep_indices),
                        best_frame_idx=None,
                        best_ecc_cc=0.0,
                    )
                )
                continue

            # Step 3: Align and inspect top-K ALL_ON frames
            inspections: list[FrameInspection] = []
            for fidx in candidate_indices:
                insp = self.inspector.inspect_frame(crops[fidx], fidx)
                if insp.alignment_ok:
                    inspections.append(insp)

            if not inspections:
                remote_verdicts.append(
                    RemoteVerdict(
                        remote_index=r_idx,
                        verdict="MANUAL_CHECK",
                        reason="Alignment failed on all candidate frames",
                        n_allon_frames=len(summary.allon_indices),
                        n_sweep_frames=len(summary.sweep_indices),
                        best_frame_idx=candidate_indices[0],
                        best_ecc_cc=0.0,
                    )
                )
                continue

            inspections.sort(key=lambda x: x.ecc_cc, reverse=True)
            best_insp = inspections[0]

            # Multi-frame ROI aggregation across top-K ALL_ON frames
            roi_pass_any: dict[str, bool] = {}
            for insp in inspections:
                for rs in insp.roi_scores:
                    roi_pass_any[rs.name] = roi_pass_any.get(rs.name, False) or rs.passed

            failed_rois = [
                rs.name for rs in best_insp.roi_scores if not roi_pass_any.get(rs.name, False)
            ]

            # Step 4a: Before-ALL_ON (SWEEP) Must-Be-OFF ghost/short check
            allon_positions = [i for i, f in enumerate(infos) if f.phase == "ALL_ON"]
            # Prefer main ALL_ON burst (latest contiguous burst if t=0 also started ALL_ON)
            main_allon_start = 0
            if allon_positions:
                # Find first ALL_ON after a non-ALL_ON gap, or the first ALL_ON if none
                gaps = [p for p in allon_positions if p > 0 and infos[p - 1].phase != "ALL_ON"]
                main_allon_start = gaps[-1] if gaps else allon_positions[0]

            sweep_cands = _find_pre_allon_sweep_window(infos, main_allon_start)
            ghost_counter: Counter[str] = Counter()
            if sweep_cands and best_insp.homography is not None:
                # Sample evenly across the confirmed sweep window (skip first/last edge frame)
                if len(sweep_cands) > self.sweep_sample_count:
                    pick_idx = np.linspace(1, len(sweep_cands) - 2, self.sweep_sample_count, dtype=int)
                    sampled_sweep = [sweep_cands[i] for i in pick_idx]
                else:
                    sampled_sweep = sweep_cands

                for s_fidx in sampled_sweep:
                    if s_fidx not in crops:
                        continue
                    aligned_sweep = self.inspector.apply_transform(
                        crops[s_fidx], best_insp.homography, best_insp.ecc_warp
                    )
                    for gname in self.inspector.detect_ghost_rois(aligned_sweep):
                        ghost_counter[gname] += 1

            min_hits = min(self.sweep_ghost_min_frames, max(1, len(sweep_cands)))
            ghost_rois = [name for name, cnt in ghost_counter.items() if cnt >= min_hits]

            # Step 4b: Post-ALL_ON idle impossible-mode short check (when video returns to idle)
            post_issues: list[str] = []
            if allon_positions and best_insp.homography is not None:
                idle_fidx = _find_post_allon_idle_frame(infos, allon_positions[-1])
                if idle_fidx is not None and idle_fidx in crops:
                    aligned_idle = self.inspector.apply_transform(
                        crops[idle_fidx], best_insp.homography, best_insp.ecc_warp
                    )
                    post_issues = self.inspector.detect_post_allon_stuck_modes(aligned_idle)

            all_ghosts = sorted(set(ghost_rois + post_issues))
            all_failed = sorted(set(failed_rois + all_ghosts))

            vis_insp = FrameInspection(
                frame_idx=best_insp.frame_idx,
                aligned_bgr=best_insp.aligned_bgr,
                ecc_cc=best_insp.ecc_cc,
                n_matches=best_insp.n_matches,
                n_inliers=best_insp.n_inliers,
                alignment_ok=True,
                c_sample=best_insp.c_sample,
                homography=best_insp.homography,
                ecc_warp=best_insp.ecc_warp,
                roi_scores=[
                    ROIScore(
                        name=rs.name,
                        kind=rs.kind,
                        bbox=rs.bbox,
                        nc_ratio=rs.nc_ratio,
                        seg_recall=rs.seg_recall,
                        norm_ssim=rs.norm_ssim,
                        min_sub_nc=rs.min_sub_nc,
                        min_sub_recall=rs.min_sub_recall,
                        missing_7seg=rs.missing_7seg,
                        passed=roi_pass_any.get(rs.name, rs.passed),
                        reason=rs.reason,
                    )
                    for rs in best_insp.roi_scores
                ],
            )

            reasons_parts = []
            if len(failed_rois) >= self.min_failed_rois:
                reasons_parts.append(f"ALL_ON failed ({', '.join(failed_rois[:4])})")
            if ghost_rois:
                reasons_parts.append(f"Sweep ghost ({', '.join(ghost_rois[:4])})")
            if post_issues:
                reasons_parts.append(f"Post-idle stuck ({', '.join(post_issues[:4])})")

            if reasons_parts:
                verdict = "FAIL"
                reason = " | ".join(reasons_parts)
            else:
                verdict = "PASS"
                reason = "All LCD segments and icons verified"

            title = f"R{r_idx}: {verdict} (#{best_insp.frame_idx}, ECC={best_insp.ecc_cc:.2f})"
            overlay = self.inspector.draw_overlay(
                vis_insp, title=title, extra_fail_rois=set(all_ghosts)
            )

            remote_verdicts.append(
                RemoteVerdict(
                    remote_index=r_idx,
                    verdict=verdict,
                    reason=reason,
                    n_allon_frames=len(summary.allon_indices),
                    n_sweep_frames=len(sweep_cands),
                    best_frame_idx=best_insp.frame_idx,
                    best_ecc_cc=best_insp.ecc_cc,
                    lcd_bbox=boxes[r_idx - 1],
                    failed_rois=all_failed,
                    ghost_rois=all_ghosts,
                    sweep_frame_indices=set(sweep_cands),
                    best_inspection=vis_insp,
                    overlay_bgr=overlay,
                )
            )

        verdicts = [rv.verdict for rv in remote_verdicts]
        if "FAIL" in verdicts:
            overall = "FAIL"
        elif "MANUAL_CHECK" in verdicts:
            overall = "MANUAL_CHECK"
        else:
            overall = "PASS"

        return VideoQCResult(
            video_path=str(video_path),
            overall_verdict=overall,
            remotes=remote_verdicts,
        )

    def render_annotated_video(
        self, video_path: str | Path, result: VideoQCResult, out_video_path: str | Path
    ) -> Path:
        """Render an annotated MP4 showing live phase, ROI boxes, and defects."""
        from step3_align_inspect import MUST_BE_OFF_SWEEP_ROIS

        video_path = Path(video_path)
        out_video_path = Path(out_video_path)
        out_video_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (w, h))

        # Precompute projected full-frame polygons & per-remote final ROI failure sets
        boxes = []
        roi_polys_by_r: dict[int, dict[str, np.ndarray]] = {}
        allon_fail_by_r: dict[int, set[str]] = {}
        ghost_fail_by_r: dict[int, set[str]] = {}

        for rv in result.remotes:
            if rv.lcd_bbox is None:
                continue
            boxes.append(rv.lcd_bbox)
            if rv.best_inspection and rv.best_inspection.homography is not None:
                roi_polys_by_r[rv.remote_index] = self.inspector.project_rois_to_frame(
                    rv.best_inspection.homography,
                    rv.best_inspection.ecc_warp,
                    rv.lcd_bbox,
                )
                allon_fail_by_r[rv.remote_index] = {
                    rs.name for rs in rv.best_inspection.roi_scores if not rs.passed
                }
                ghost_fail_by_r[rv.remote_index] = set(rv.ghost_rois)

        verdict_bgr = {"PASS": (0, 200, 0), "FAIL": (0, 0, 255), "MANUAL_CHECK": (0, 180, 255)}

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            vis = frame.copy()

            if boxes:
                dets = self.extractor.crop_with_boxes(frame, boxes)
                for d in dets:
                    rv = result.remotes[d.remote_index - 1]
                    x1, y1, x2, y2 = d.bbox
                    info = self.phase_finder.analyze_frame(d.normalized_bgr, frame_idx, fps)
                    in_sweep_win = (
                        bool(rv.sweep_frame_indices)
                        and min(rv.sweep_frame_indices) <= frame_idx <= max(rv.sweep_frame_indices)
                        and info.phase != "ALL_ON"
                        and info.phase != "BLANK"
                    )
                    disp_phase = "SWEEP" if in_sweep_win else info.phase
                    vcolor = verdict_bgr.get(rv.verdict, (200, 200, 200))

                    # Outer remote LCD box + live phase label
                    cv2.rectangle(vis, (x1, y1), (x2, y2), vcolor, 3)
                    cv2.putText(
                        vis,
                        f"R{rv.remote_index}: {rv.verdict} | {disp_phase}",
                        (x1, max(58, y1 - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        vcolor,
                        2,
                    )

                    polys = roi_polys_by_r.get(rv.remote_index)
                    bi = rv.best_inspection
                    if not polys or not bi or bi.homography is None:
                        continue

                    if disp_phase == "ALL_ON":
                        fail_set = allon_fail_by_r.get(rv.remote_index, set())
                        for rname, poly in polys.items():
                            is_fail = rname in fail_set
                            col = (0, 0, 255) if is_fail else (0, 210, 0)
                            cv2.polylines(vis, [poly], True, col, 2 if is_fail else 1)
                            if is_fail:
                                px, py = int(poly[0][0]), int(poly[0][1])
                                cv2.putText(
                                    vis, rname, (px, max(20, py - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2
                                )

                    elif disp_phase == "SWEEP":
                        aligned_sw = self.inspector.apply_transform(
                            d.normalized_bgr, bi.homography, bi.ecc_warp
                        )
                        live_ghosts = set(self.inspector.detect_ghost_rois(aligned_sw))
                        for rname, poly in polys.items():
                            if rname not in MUST_BE_OFF_SWEEP_ROIS:
                                continue
                            is_ghost = rname in live_ghosts
                            col = (0, 0, 255) if is_ghost else (80, 170, 80)
                            cv2.polylines(vis, [poly], True, col, 2 if is_ghost else 1)
                            if is_ghost:
                                px, py = int(poly[0][0]), int(poly[0][1])
                                cv2.putText(
                                    vis, f"GHOST:{rname}", (px, max(20, py - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2
                                )
                        # Highlight AM/PM ghost boxes if detected on sweep
                        for gname in live_ghosts:
                            if gname.endswith("_AM") or gname.endswith("_PM"):
                                base = gname.rsplit("_", 1)[0]
                                if base in polys:
                                    cv2.polylines(vis, [polys[base]], True, (0, 0, 255), 2)
                                    px, py = int(polys[base][0][0]), int(polys[base][0][1])
                                    cv2.putText(
                                        vis, f"GHOST:{gname}", (px, max(20, py - 4)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2
                                    )

                    elif disp_phase == "NORMAL":
                        aligned_id = self.inspector.apply_transform(
                            d.normalized_bgr, bi.homography, bi.ecc_warp
                        )
                        stuck = set(self.inspector.detect_post_allon_stuck_modes(aligned_id))
                        for rname in stuck:
                            if rname in polys:
                                cv2.polylines(vis, [polys[rname]], True, (0, 0, 255), 2)
                                px, py = int(polys[rname][0][0]), int(polys[rname][0][1])
                                cv2.putText(
                                    vis, f"STUCK:{rname}", (px, max(20, py - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2
                                )

            # Top status bar
            cv2.rectangle(vis, (0, 0), (w, 42), (18, 18, 18), -1)
            ov_col = verdict_bgr.get(result.overall_verdict, (255, 255, 255))
            summary_txt = " | ".join(
                f"R{rv.remote_index}: {rv.verdict} ({rv.reason})" for rv in result.remotes
            )
            cv2.putText(
                vis,
                f"Overall: {result.overall_verdict}  |  {summary_txt}"[:135],
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                ov_col,
                2,
            )

            writer.write(vis)
            frame_idx += 1

        cap.release()
        writer.release()
        return out_video_path

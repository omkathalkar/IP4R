"""Step 3: CLAHE + ORB + Segment-ECC Alignment & Per-ROI / Per-Digit Inspection.

Aligns each candidate ALL_ON LCD crop to the golden reference (golden_lcd.png)
using CLAHE-enhanced ORB+RANSAC followed by ECC on local background-subtracted
segments, then evaluates:
  1) ALL_ON must-be-dark & complete check across all 28 ROIs + 7-segment digits
  2) Before-ALL_ON (SWEEP) must-be-OFF ghost / short-circuit check
  3) Post-ALL_ON idle multi-mode short-circuit check
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np
import yaml
from skimage.metrics import structural_similarity as ssim


_SEG_BOXES = {
    "a": (0.27, 0.09, 0.52, 0.16),
    "b": (0.72, 0.26, 0.20, 0.26),
    "c": (0.72, 0.60, 0.20, 0.27),
    "d": (0.27, 0.83, 0.52, 0.14),
    "e": (0.27, 0.60, 0.20, 0.27),
    "f": (0.27, 0.26, 0.20, 0.26),
    "g": (0.27, 0.46, 0.52, 0.14),
}

# Fixed slot fractions inside timer_off / timer_on ("18:88 AM/PM")
_TIMER_DIGIT_SLOTS = [
    ("d2", 0.11, 0.30),
    ("d3", 0.35, 0.55),
    ("d4", 0.55, 0.76),
]

# Icons & labels that MUST be completely OFF during the pre-ALL_ON digit sweep
# ('clock' excluded because it touches the adjacent sweeping timer_on edge)
MUST_BE_OFF_SWEEP_ROIS = {
    "auto_mode", "cool_mode", "dry_mode", "fan_mode", "heat_mode", "ir_transmission",
    "label_time_off", "label_time_on",
    "label_celsius", "label_set_temp", "label_auto", "sleep_mode",
    "energy_save_mode", "lock", "turbo", "ion",
    "battery", "light", "h_swing", "v_swing",
}

MODE_ICON_ROIS = ("auto_mode", "cool_mode", "dry_mode", "fan_mode", "heat_mode")


@dataclass
class ROIDef:
    name: str
    kind: str
    x: float
    y: float
    w: float
    h: float
    n_digits: int | None = None

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        x = max(0, min(int(round(self.x * width)), width - 1))
        y = max(0, min(int(round(self.y * height)), height - 1))
        w = max(1, min(int(round(self.w * width)), width - x))
        h = max(1, min(int(round(self.h * height)), height - y))
        return x, y, w, h


@dataclass
class ROIScore:
    name: str
    kind: str
    bbox: tuple[int, int, int, int]
    nc_ratio: float
    seg_recall: float
    norm_ssim: float
    min_sub_nc: float
    min_sub_recall: float
    missing_7seg: list[str] = field(default_factory=list)
    passed: bool = True
    reason: str = ""


@dataclass
class FrameInspection:
    frame_idx: int
    aligned_bgr: np.ndarray | None
    ecc_cc: float
    n_matches: int
    n_inliers: int
    alignment_ok: bool
    c_sample: float
    homography: np.ndarray | None = None
    ecc_warp: np.ndarray | None = None
    roi_scores: list[ROIScore] = field(default_factory=list)

    @property
    def failed_rois(self) -> list[ROIScore]:
        return [r for r in self.roi_scores if not r.passed]


def load_rois(path: str | Path) -> list[ROIDef]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    out: list[ROIDef] = []
    for item in data.get("rois", []):
        out.append(
            ROIDef(
                name=item["name"],
                kind=item["kind"],
                x=float(item["x"]),
                y=float(item["y"]),
                w=float(item["w"]),
                h=float(item["h"]),
                n_digits=item.get("n_digits"),
            )
        )
    return out


class GoldenInspector:
    """Aligns cropped LCD frames to golden_lcd and inspects ON/OFF states."""

    def __init__(self, cfg: dict, root_dir: Path):
        s3 = cfg.get("step3", cfg)
        s4 = cfg.get("step4", {})
        golden_path = Path(s3["golden_image"])
        if not golden_path.is_absolute():
            golden_path = root_dir / golden_path
        rois_path = Path(s3["rois_file"])
        if not rois_path.is_absolute():
            rois_path = root_dir / rois_path

        self.golden_bgr = cv2.imread(str(golden_path))
        if self.golden_bgr is None:
            raise FileNotFoundError(f"Golden image not found: {golden_path}")
        self.golden_gray = cv2.cvtColor(self.golden_bgr, cv2.COLOR_BGR2GRAY)
        self.h, self.w = self.golden_gray.shape[:2]
        self.rois = load_rois(rois_path)

        self.orb_features = int(s3.get("orb_features", 3000))
        self.ransac_thresh = float(s3.get("ransac_reproj_thresh", 4.0))
        self.min_matches = int(s3.get("min_matches", 15))
        self.ecc_iters = int(s3.get("ecc_iterations", 80))
        self.min_ecc_cc = float(s3.get("min_ecc_cc", 0.70))
        self.min_inliers_fallback = int(s3.get("min_inliers_fallback", 25))
        self.min_ecc_fallback = float(s3.get("min_ecc_fallback", 0.45))

        k = int(s3.get("bg_blur_ksize", 35))
        k = k if k % 2 == 1 else k + 1
        self._close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

        self.nc_ratio_min = float(s3.get("nc_ratio_min", 0.44))
        self.seg_recall_min = float(s3.get("seg_recall_min", 0.54))
        self.sub_slice_nc_min = float(s3.get("sub_slice_nc_min", 0.36))
        self.sub_slice_recall_min = float(s3.get("sub_slice_recall_min", 0.55))
        self.norm_ssim_min = float(s3.get("norm_ssim_min", 0.25))

        self.ghost_nc_ratio_min = float(s4.get("ghost_nc_ratio_min", 0.22))
        self.ghost_recall_min = float(s4.get("ghost_recall_min", 0.25))

        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self._orb = cv2.ORB_create(self.orb_features)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING)

        # Strictly inside LCD glass so outer white/black borders never bleed into ROIs
        self._inner_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self._inner_mask[
            int(self.h * 0.032):int(self.h * 0.968),
            int(self.w * 0.04):int(self.w * 0.96),
        ] = 255

        self._golden_eq = self._clahe.apply(self.golden_gray)
        self._kp_g, self._des_g = self._orb.detectAndCompute(self._golden_eq, self._inner_mask)
        self._golden_diff = self._bg_diff(self.golden_gray)
        self._c_golden = max(8.0, float(np.percentile(self._golden_diff[self._inner_mask > 0], 99)))

        # Precompute golden ink masks and relative contrasts per ROI
        self._roi_golden_cache: dict[str, tuple[np.ndarray, float]] = {}
        for roi in self.rois:
            x, y, rw, rh = roi.to_pixels(self.w, self.h)
            gd = self._golden_diff[y:y + rh, x:x + rw]
            roi_inner = self._inner_mask[y:y + rh, x:x + rw] > 0
            gd_masked = np.where(roi_inner, gd, 0.0)
            g_roi_peak = max(10.0, float(np.percentile(gd_masked, 95)))
            g_mask = gd_masked > max(8.0, 0.30 * g_roi_peak)
            if int(g_mask.sum()) < 10:
                g_mask = gd > np.percentile(gd, 75)
            nc_g = float(np.mean(gd[g_mask])) / self._c_golden
            self._roi_golden_cache[roi.name] = (g_mask, nc_g)

    def _bg_diff(self, gray: np.ndarray) -> np.ndarray:
        gh, gw = gray.shape[:2]
        my, mx = max(2, int(gh * 0.028)), max(2, int(gw * 0.035))
        work = gray.copy()
        med = int(np.median(work[my:gh - my, mx:gw - mx]))
        work[:my, :] = med
        work[gh - my:, :] = med
        work[:, :mx] = med
        work[:, gw - mx:] = med
        bg = cv2.morphologyEx(work, cv2.MORPH_CLOSE, self._close_k)
        return np.clip(bg.astype(np.float32) - work.astype(np.float32), 0.0, 255.0)

    def align(
        self, crop_bgr: np.ndarray
    ) -> tuple[np.ndarray | None, float, int, int, np.ndarray | None, np.ndarray | None]:
        """Align sample crop to golden_lcd using CLAHE-ORB + segment-ECC."""
        sg = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        if sg.shape[:2] != (self.h, self.w):
            crop_bgr = cv2.resize(crop_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
            sg = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

        sg_eq = self._clahe.apply(sg)
        kp_s, des_s = self._orb.detectAndCompute(sg_eq, self._inner_mask)
        if des_s is None or len(kp_s) < self.min_matches:
            return None, 0.0, 0, 0, None, None

        matches = self._bf.knnMatch(des_s, self._des_g, k=2)
        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
        if len(good) < self.min_matches:
            return None, 0.0, len(good), 0, None, None

        src_pts = np.float32([kp_s[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([self._kp_g[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, inl = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.ransac_thresh)
        if H is None:
            return None, 0.0, len(good), 0, None, None

        n_inl = int(inl.sum()) if inl is not None else 0
        warped = cv2.warpPerspective(crop_bgr, H, (self.w, self.h))

        gd_u8 = self._golden_diff.astype(np.uint8)
        wd_u8 = self._bg_diff(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)).astype(np.uint8)
        warp_mat = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, self.ecc_iters, 1e-5)
        ecc_used = None
        try:
            cc, warp_mat = cv2.findTransformECC(
                gd_u8, wd_u8, warp_mat, cv2.MOTION_AFFINE, criteria, inputMask=self._inner_mask
            )
            warped = cv2.warpAffine(
                warped, warp_mat, (self.w, self.h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
            )
            ecc_used = warp_mat
        except cv2.error:
            cc = float(cv2.matchTemplate(wd_u8, gd_u8, cv2.TM_CCOEFF_NORMED)[0, 0])

        return warped, float(cc), len(good), n_inl, H, ecc_used

    def apply_transform(
        self, crop_bgr: np.ndarray, H: np.ndarray, ecc_warp: np.ndarray | None
    ) -> np.ndarray:
        """Reuse an existing ALL_ON alignment transform on another frame (e.g. sweep)."""
        if crop_bgr.shape[:2] != (self.h, self.w):
            crop_bgr = cv2.resize(crop_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        warped = cv2.warpPerspective(crop_bgr, H, (self.w, self.h))
        if ecc_warp is not None:
            warped = cv2.warpAffine(
                warped, ecc_warp, (self.w, self.h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
            )
        return warped

    def project_rois_to_frame(
        self,
        H: np.ndarray,
        ecc_warp: np.ndarray | None,
        crop_bbox: tuple[int, int, int, int],
    ) -> dict[str, np.ndarray]:
        """Map golden ROI boxes back onto original full-frame pixel polygons [4, 2]."""
        H_inv = np.linalg.inv(H)
        x1, y1, x2, y2 = crop_bbox
        sx = (x2 - x1) / float(self.w)
        sy = (y2 - y1) / float(self.h)

        # With WARP_INVERSE_MAP, ecc_warp already maps golden -> warped
        if ecc_warp is not None:
            M_aff = np.vstack([ecc_warp, [0.0, 0.0, 1.0]]).astype(np.float64)
            M_total = H_inv @ M_aff
        else:
            M_total = H_inv

        polys: dict[str, np.ndarray] = {}
        for roi in self.rois:
            rx, ry, rw, rh = roi.to_pixels(self.w, self.h)
            pts = np.array(
                [[[rx, ry]], [[rx + rw, ry]], [[rx + rw, ry + rh]], [[rx, ry + rh]]],
                dtype=np.float32,
            )
            mapped = cv2.perspectiveTransform(pts, M_total).reshape(-1, 2)
            mapped[:, 0] = mapped[:, 0] * sx + x1
            mapped[:, 1] = mapped[:, 1] * sy + y1
            polys[roi.name] = mapped.astype(np.int32)
        return polys

    @staticmethod
    def _norm_ssim(gp: np.ndarray, sp: np.ndarray) -> float:
        if min(gp.shape[:2]) < 7:
            return 1.0
        if np.std(gp) > 3.0 and np.std(sp) > 3.0:
            gp_n = cv2.normalize(gp, None, 0, 255, cv2.NORM_MINMAX)
            sp_n = cv2.normalize(sp, None, 0, 255, cv2.NORM_MINMAX)
        else:
            gp_n, sp_n = gp, sp
        win = min(7, min(gp.shape[:2]))
        if win % 2 == 0:
            win = max(3, win - 1)
        return float(ssim(gp_n, sp_n, win_size=win, data_range=255))

    def _check_7seg(
        self, sub_gd: np.ndarray, sub_sd: np.ndarray, sub_gm: np.ndarray, c_sample: float, prefix: str = ""
    ) -> list[str]:
        sh_d, sw_d = sub_gd.shape[:2]
        missing: list[str] = []
        for seg, (sx, sy, sw, sh) in _SEG_BOXES.items():
            bx0, by0 = int(sx * sw_d), int(sy * sh_d)
            bx1 = max(bx0 + 2, int((sx + sw) * sw_d))
            by1 = max(by0 + 2, int((sy + sh) * sh_d))
            sg_m = sub_gm[by0:by1, bx0:bx1]
            if int(sg_m.sum()) < 4:
                continue
            sg_nc_g = float(np.mean(sub_gd[by0:by1, bx0:bx1][sg_m])) / self._c_golden
            sg_nc_s = float(np.mean(sub_sd[by0:by1, bx0:bx1][sg_m])) / c_sample
            if (sg_nc_s / max(0.05, sg_nc_g)) < self.sub_slice_nc_min:
                missing.append(f"{prefix}{seg}")
        return missing

    def _homography_is_sane(self, H: np.ndarray | None) -> bool:
        """Verify warped crop corners stay well-formed and near the golden canvas."""
        if H is None:
            return False
        pts = np.float32([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]]).reshape(-1, 1, 2)
        tc = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
        if not np.all(np.isfinite(tc)):
            return False
        xs, ys = tc[:, 0], tc[:, 1]
        if xs.min() < -0.25 * self.w or xs.max() > 1.25 * self.w:
            return False
        if ys.min() < -0.25 * self.h or ys.max() > 1.25 * self.h:
            return False
        top_w = float(np.linalg.norm(tc[1] - tc[0]))
        bot_w = float(np.linalg.norm(tc[2] - tc[3]))
        left_h = float(np.linalg.norm(tc[3] - tc[0]))
        right_h = float(np.linalg.norm(tc[2] - tc[1]))
        if min(top_w, bot_w) < 0.60 * self.w or max(top_w, bot_w) > 1.40 * self.w:
            return False
        if min(left_h, right_h) < 0.60 * self.h or max(left_h, right_h) > 1.40 * self.h:
            return False
        area = 0.5 * float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
        return area > 0.35 * (self.w * self.h)

    def inspect_frame(self, crop_bgr: np.ndarray, frame_idx: int) -> FrameInspection:
        aligned, cc, n_match, n_inl, H, ecc_warp = self.align(crop_bgr)
        sane_h = self._homography_is_sane(H)
        geom_locked = sane_h and (
            cc >= self.min_ecc_cc
            or (n_inl >= self.min_inliers_fallback and cc >= self.min_ecc_fallback)
        )
        if aligned is None or not geom_locked:
            return FrameInspection(
                frame_idx=frame_idx,
                aligned_bgr=aligned,
                ecc_cc=cc,
                n_matches=n_match,
                n_inliers=n_inl,
                alignment_ok=False,
                c_sample=0.0,
                homography=H,
                ecc_warp=ecc_warp,
            )

        ag = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        s_diff = self._bg_diff(ag)
        c_sample = max(6.0, float(np.percentile(s_diff[self._inner_mask > 0], 99)))

        roi_scores: list[ROIScore] = []
        for roi in self.rois:
            x, y, rw, rh = roi.to_pixels(self.w, self.h)
            gd = self._golden_diff[y:y + rh, x:x + rw]
            sd = s_diff[y:y + rh, x:x + rw]
            g_mask, nc_g = self._roi_golden_cache[roi.name]

            nc_s = float(np.mean(sd[g_mask])) / c_sample
            nc_ratio = nc_s / max(0.05, nc_g)

            s_thresh = max(5.0, 0.20 * max(float(np.percentile(sd, 95)), 0.45 * c_sample))
            seg_recall = float(np.mean(sd[g_mask] > s_thresh))
            n_ssim = self._norm_ssim(gd.astype(np.uint8), sd.astype(np.uint8))

            min_sub_nc = nc_ratio
            min_sub_rec = seg_recall
            missing_7seg: list[str] = []

            if roi.name in ("timer_off", "timer_on"):
                # Fixed proportional slots so adjacent digits ("87") never merge
                sub_ncs, sub_recs = [], []
                for slot_tag, f0, f1 in _TIMER_DIGIT_SLOTS:
                    sx0, sx1 = int(f0 * rw), int(f1 * rw)
                    sub_gd, sub_sd, sm = gd[:, sx0:sx1], sd[:, sx0:sx1], g_mask[:, sx0:sx1]
                    if int(sm.sum()) >= 8:
                        s_nc = (float(np.mean(sub_sd[sm])) / c_sample) / max(0.05, float(np.mean(sub_gd[sm])) / self._c_golden)
                        sub_ncs.append(s_nc)
                        sub_recs.append(float(np.mean(sub_sd[sm] > s_thresh)))
                        missing_7seg.extend(self._check_7seg(sub_gd, sub_sd, sm, c_sample, prefix=f"{slot_tag}_"))
                # Check AM (top-right) and PM (bottom-right) individually
                ax0, ax1 = int(0.76 * rw), int(0.97 * rw)
                for lbl, ay0, ay1 in [("AM", 0, int(0.48 * rh)), ("PM", int(0.50 * rh), int(0.96 * rh))]:
                    sm = g_mask[ay0:ay1, ax0:ax1]
                    if int(sm.sum()) >= 6:
                        s_nc = (float(np.mean(sd[ay0:ay1, ax0:ax1][sm])) / c_sample) / max(
                            0.05, float(np.mean(gd[ay0:ay1, ax0:ax1][sm])) / self._c_golden
                        )
                        s_rec = float(np.mean(sd[ay0:ay1, ax0:ax1][sm] > s_thresh))
                        sub_ncs.append(s_nc)
                        sub_recs.append(s_rec)
                        if s_nc < self.sub_slice_nc_min:
                            missing_7seg.append(lbl)
                if sub_ncs:
                    min_sub_nc = float(min(sub_ncs))
                    min_sub_rec = float(min(sub_recs))

            elif roi.n_digits and roi.n_digits >= 2:
                # Multi-digit strip (foot_display = 5 spaced '8's)
                col_has_ink = g_mask.any(axis=0)
                runs: list[tuple[int, int]] = []
                in_run, r_start = False, 0
                for cx in range(len(col_has_ink)):
                    if col_has_ink[cx] and not in_run:
                        in_run, r_start = True, cx
                    elif not col_has_ink[cx] and in_run:
                        in_run = False
                        if cx - r_start >= 12:
                            runs.append((r_start, cx))
                if in_run and len(col_has_ink) - r_start >= 12:
                    runs.append((r_start, len(col_has_ink)))
                if len(runs) != roi.n_digits:
                    cols = np.where(col_has_ink)[0]
                    if len(cols) >= roi.n_digits * 4:
                        edges = np.linspace(int(cols[0]), int(cols[-1]) + 1, roi.n_digits + 1, dtype=int)
                        runs = [(int(edges[i]), int(edges[i + 1])) for i in range(roi.n_digits)]

                sub_ncs, sub_recs = [], []
                for idx_d, (sx0, sx1) in enumerate(runs):
                    sub_gd, sub_sd, sm = gd[:, sx0:sx1], sd[:, sx0:sx1], g_mask[:, sx0:sx1]
                    if int(sm.sum()) < 8:
                        continue
                    s_nc = (float(np.mean(sub_sd[sm])) / c_sample) / max(0.05, float(np.mean(sub_gd[sm])) / self._c_golden)
                    sub_ncs.append(s_nc)
                    sub_recs.append(float(np.mean(sub_sd[sm] > s_thresh)))
                    if roi.name == "foot_display":
                        missing_7seg.extend(self._check_7seg(sub_gd, sub_sd, sm, c_sample, prefix=f"d{idx_d+1}_"))
                if sub_ncs:
                    min_sub_nc = float(min(sub_ncs))
                    min_sub_rec = float(min(sub_recs))

            elif roi.kind == "digit" and roi.n_digits == 1:
                missing_7seg.extend(self._check_7seg(gd, sd, g_mask, c_sample))

            reasons = []
            if nc_ratio < self.nc_ratio_min:
                reasons.append(f"nc={nc_ratio:.2f}<{self.nc_ratio_min:.2f}")
            if seg_recall < self.seg_recall_min:
                reasons.append(f"rec={seg_recall:.2f}<{self.seg_recall_min:.2f}")
            if min_sub_nc < self.sub_slice_nc_min or min_sub_rec < self.sub_slice_recall_min:
                reasons.append(f"sub_digit(nc={min_sub_nc:.2f},rec={min_sub_rec:.2f})")
            if missing_7seg:
                reasons.append(f"7seg_off={','.join(missing_7seg)}")
            if n_ssim < self.norm_ssim_min and nc_ratio < 0.75:
                reasons.append(f"ssim={n_ssim:.2f}<{self.norm_ssim_min:.2f}")

            roi_scores.append(
                ROIScore(
                    name=roi.name,
                    kind=roi.kind,
                    bbox=(x, y, rw, rh),
                    nc_ratio=nc_ratio,
                    seg_recall=seg_recall,
                    norm_ssim=n_ssim,
                    min_sub_nc=min_sub_nc,
                    min_sub_recall=min_sub_rec,
                    missing_7seg=missing_7seg,
                    passed=(len(reasons) == 0),
                    reason="; ".join(reasons),
                )
            )

        return FrameInspection(
            frame_idx=frame_idx,
            aligned_bgr=aligned,
            ecc_cc=cc,
            n_matches=n_match,
            n_inliers=n_inl,
            alignment_ok=True,
            c_sample=c_sample,
            homography=H,
            ecc_warp=ecc_warp,
            roi_scores=roi_scores,
        )

    def _ghost_bg_diff(self, gray: np.ndarray) -> np.ndarray:
        """Background subtraction for ghost/idle checks using BORDER_REPLICATE from
        strictly inside the glass (y >= 4.5%), eliminating bezel shadows/gradients."""
        gh, gw = gray.shape[:2]
        y0, y1 = int(gh * 0.045), int(gh * 0.96)
        x0, x1 = int(gw * 0.04), int(gw * 0.96)
        inner = gray[y0:y1, x0:x1]
        padded = cv2.copyMakeBorder(inner, y0, gh - y1, x0, gw - x1, cv2.BORDER_REPLICATE)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        bg = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, k)
        return np.clip(bg.astype(np.float32) - padded.astype(np.float32), 0.0, 255.0)

    def detect_ghost_rois(self, aligned_bgr: np.ndarray, roi_names: set[str] | None = None) -> list[str]:
        """Return names of Must-Be-OFF ROIs that show dark or faint ghost segments."""
        ag = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
        s_diff = self._ghost_bg_diff(ag)
        c_frame = float(np.percentile(s_diff[self._inner_mask > 0], 99))
        if c_frame < 12.0:
            return []

        target_names = roi_names if roi_names is not None else MUST_BE_OFF_SWEEP_ROIS
        top_cut_y = int(self.h * 0.045)
        s_thresh = max(5.5, 0.18 * c_frame)
        ghosts: list[str] = []

        for roi in self.rois:
            if roi.name not in target_names:
                continue
            x, y, rw, rh = roi.to_pixels(self.w, self.h)
            sd = s_diff[y:y + rh, x:x + rw]
            g_mask, nc_g = self._roi_golden_cache[roi.name]

            valid_y0 = max(0, top_cut_y - y)
            gm_clean = g_mask.copy()
            if valid_y0 > 0:
                gm_clean[:valid_y0, :] = False
            if int(gm_clean.sum()) < 6:
                continue

            nc_s = float(np.mean(sd[gm_clean])) / c_frame
            nc_ratio = nc_s / max(0.05, nc_g)
            seg_recall = float(np.mean(sd[gm_clean] > s_thresh))

            if nc_ratio >= self.ghost_nc_ratio_min and seg_recall >= self.ghost_recall_min:
                ghosts.append(roi.name)

        # Also check AM and PM sub-regions inside timer_off / timer_on during sweep
        if roi_names is None:
            for roi in self.rois:
                if roi.name not in ("timer_off", "timer_on"):
                    continue
                x, y, rw, rh = roi.to_pixels(self.w, self.h)
                sd = s_diff[y:y + rh, x:x + rw]
                gd = self._golden_diff[y:y + rh, x:x + rw]
                gm = self._roi_golden_cache[roi.name][0]
                ax0, ax1 = int(0.76 * rw), int(0.97 * rw)
                for lbl, ay0, ay1 in [("AM", 0, int(0.48 * rh)), ("PM", int(0.50 * rh), int(0.96 * rh))]:
                    sm = gm[ay0:ay1, ax0:ax1]
                    if int(sm.sum()) < 6:
                        continue
                    nc_g_sub = float(np.mean(gd[ay0:ay1, ax0:ax1][sm])) / self._c_golden
                    nc_s_sub = float(np.mean(sd[ay0:ay1, ax0:ax1][sm])) / c_frame
                    nc_ratio = nc_s_sub / max(0.05, nc_g_sub)
                    seg_recall = float(np.mean(sd[ay0:ay1, ax0:ax1][sm] > s_thresh))
                    if nc_ratio >= self.ghost_nc_ratio_min and seg_recall >= self.ghost_recall_min:
                        ghosts.append(f"{roi.name}_{lbl}")

        return ghosts

    def detect_post_allon_stuck_modes(self, aligned_bgr: np.ndarray) -> list[str]:
        """On post-ALL_ON idle screens, flag if >=2 mutually exclusive modes or z4 icons are ON."""
        lit_modes = self.detect_ghost_rois(aligned_bgr, set(MODE_ICON_ROIS))
        lit_z4 = self.detect_ghost_rois(aligned_bgr, {"energy_save_mode", "lock", "turbo", "ion"})
        issues: list[str] = []
        if len(lit_modes) >= 2:
            issues.extend(lit_modes)
        issues.extend(lit_z4)
        return issues

    @staticmethod
    def draw_overlay(inspection: FrameInspection, title: str = "", extra_fail_rois: set[str] | None = None) -> np.ndarray | None:
        if inspection.aligned_bgr is None:
            return None
        vis = inspection.aligned_bgr.copy()
        extra_fail = extra_fail_rois or set()
        for r in inspection.roi_scores:
            x, y, rw, rh = r.bbox
            is_pass = r.passed and (r.name not in extra_fail)
            color = (0, 200, 0) if is_pass else (0, 0, 255)
            thick = 1 if is_pass else 2
            cv2.rectangle(vis, (x, y), (x + rw, y + rh), color, thick)
            if not is_pass:
                tag = f"{r.name}*" if r.name in extra_fail and r.passed else r.name
                cv2.putText(
                    vis,
                    tag,
                    (x, max(12, y - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (0, 0, 255),
                    1,
                )
        if title:
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (0, 0, 0), -1)
            cv2.putText(vis, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
        return vis

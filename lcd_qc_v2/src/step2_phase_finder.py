"""Step 2: Automatic Phase Finder on cropped LCD frames (no hardcoded timers).

Classifies each cropped LCD frame into one of:
  - 'ALL_ON'     : All display zones (top icons, clocks, temp, lower icons, footer) are lit
  - 'SWEEP'      : Segment-by-segment sweep (top icon row OFF while digits sweep)
  - 'NORMAL'     : Operating screen (e.g. 24C / 12:00 PM) or transition frame
  - 'BLANK'      : Dark/blank/too-low-contrast frame

Ranks ALL_ON frames by sharpness/contrast * ink coverage so Step 3 evaluates the
cleanest frames (e.g. skipping dim mid-fade frames when brighter ones exist).
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


# Five horizontal bands of the normalized 480x640 LCD screen (y_start, y_end)
ZONES = {
    "z1_top_icons": (0.06, 0.145),
    "z2_clocks":    (0.16, 0.34),
    "z3_temp_fan":  (0.37, 0.56),
    "z4_mid_icons": (0.60, 0.75),
    "z5_footer":    (0.78, 0.93),
}


@dataclass
class FramePhaseInfo:
    frame_idx: int
    timestamp_sec: float
    phase: str                  # "ALL_ON" | "SWEEP" | "NORMAL" | "BLANK"
    contrast: float             # 95th-percentile (local_bg - gray) contrast
    total_ink: float            # fraction of inner LCD pixels lit
    zone_inks: dict[str, float] # active ink fraction per horizontal band
    allon_score: float          # quality score for ranking ALL_ON frames


@dataclass
class RemotePhaseSummary:
    remote_index: int
    frames: list[FramePhaseInfo]
    allon_indices: list[int]
    top_allon_indices: list[int]   # sorted best-first
    sweep_indices: list[int]
    normal_indices: list[int]
    blank_indices: list[int]


class PhaseFinder:
    """Brightness-invariant phase classifier for cropped LCD panels."""

    def __init__(self, cfg: dict):
        s2 = cfg.get("step2", cfg)
        self.margin_x = float(s2.get("margin_x", 0.09))
        self.margin_y = float(s2.get("margin_y", 0.06))
        k = int(s2.get("bg_blur_ksize", 35))
        self.bg_ksize = k if k % 2 == 1 else k + 1
        self.min_contrast = float(s2.get("min_contrast", 7.0))
        self.min_allon_total_ink = float(s2.get("min_allon_total_ink", 0.175))
        self.zone1_allon_min = float(s2.get("zone1_allon_min", 0.100))
        self.zone4_allon_min = float(s2.get("zone4_allon_min", 0.100))
        self.sweep_zone1_max = float(s2.get("sweep_zone1_max", 0.050))
        self.sweep_zone4_max = float(s2.get("sweep_zone4_max", 0.035))
        self.min_allon_zones = int(s2.get("min_allon_zones", 4))
        self.top_k_allon = int(s2.get("top_k_allon", 5))

        self._close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.bg_ksize, self.bg_ksize)
        )

    def analyze_frame(
        self, crop_bgr: np.ndarray, frame_idx: int, fps: float
    ) -> FramePhaseInfo:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        # Restrict to interior LCD region BEFORE morphological closing so any bright
        # white outer bezel/rim never leaks into the local background estimate.
        x1 = int(round(w * self.margin_x))
        x2 = int(round(w * (1.0 - self.margin_x)))
        y1 = int(round(h * self.margin_y))
        y2 = int(round(h * (1.0 - self.margin_y)))

        inner_gray = gray[y1:y2, x1:x2]
        # Downscale 0.5x inside PhaseFinder for 4x faster morphological background estimation
        small = cv2.resize(
            inner_gray,
            (max(32, inner_gray.shape[1] // 2), max(32, inner_gray.shape[0] // 2)),
            interpolation=cv2.INTER_AREA,
        )
        sk = max(7, (self.bg_ksize // 2) | 1)
        small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sk, sk))
        local_bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, small_kernel)
        inner_diff = np.clip(
            local_bg.astype(np.float32) - small.astype(np.float32), 0.0, 255.0
        )

        contrast = float(np.percentile(inner_diff, 99))

        # Adaptive threshold relative to frame contrast, with floor to suppress sensor noise
        ink_thresh = max(8.0, contrast * 0.35)
        inner_ink = (inner_diff > ink_thresh).astype(np.float32)

        total_ink = float(np.mean(inner_ink))

        ih, iw = inner_ink.shape[:2]
        zone_inks: dict[str, float] = {}
        active_zones = 0
        for zname, (zy0, zy1) in ZONES.items():
            # Map full-frame zone coordinates into the downscaled inner_ink array
            ry0 = max(0, min(ih - 1, int(round((h * zy0 - y1) * 0.5))))
            ry1 = max(ry0 + 1, min(ih, int(round((h * zy1 - y1) * 0.5))))
            z_ink = float(np.mean(inner_ink[ry0:ry1, :]))
            zone_inks[zname] = z_ink
            if z_ink >= 0.030:
                active_zones += 1

        z1 = zone_inks["z1_top_icons"]
        z4 = zone_inks["z4_mid_icons"]

        if contrast < self.min_contrast or total_ink < 0.008:
            phase = "BLANK"
        elif (
            total_ink >= self.min_allon_total_ink
            and z1 >= self.zone1_allon_min
            and z4 >= self.zone4_allon_min
            and active_zones >= self.min_allon_zones
        ):
            phase = "ALL_ON"
        elif z1 <= self.sweep_zone1_max and z4 <= self.sweep_zone4_max:
            phase = "SWEEP"
        else:
            phase = "NORMAL"

        # Rank ALL_ON frames by both total segment presence and crispness/contrast
        allon_score = (total_ink * contrast) if phase == "ALL_ON" else 0.0

        return FramePhaseInfo(
            frame_idx=frame_idx,
            timestamp_sec=frame_idx / max(1.0, fps),
            phase=phase,
            contrast=contrast,
            total_ink=total_ink,
            zone_inks=zone_inks,
            allon_score=allon_score,
        )

    def summarize(self, remote_index: int, frame_infos: list[FramePhaseInfo]) -> RemotePhaseSummary:
        allon = [f for f in frame_infos if f.phase == "ALL_ON"]
        allon_sorted = sorted(allon, key=lambda f: f.allon_score, reverse=True)

        return RemotePhaseSummary(
            remote_index=remote_index,
            frames=frame_infos,
            allon_indices=[f.frame_idx for f in allon],
            top_allon_indices=[f.frame_idx for f in allon_sorted[: self.top_k_allon]],
            sweep_indices=[f.frame_idx for f in frame_infos if f.phase == "SWEEP"],
            normal_indices=[f.frame_idx for f in frame_infos if f.phase == "NORMAL"],
            blank_indices=[f.frame_idx for f in frame_infos if f.phase == "BLANK"],
        )

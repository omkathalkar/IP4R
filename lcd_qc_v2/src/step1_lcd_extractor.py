"""Step 1: Detect and crop every LCD screen in a camera frame (1, 2, or N remotes).

Supports:
- 'opencv_bezel': Training-free detector that locates white remote bodies on the
  dark jig, extracts the recessed LCD window inside each body, and trims any thick
  black outer bezel down to the active LCD glass.
- 'yolo': Optional 1-class YOLOv8 detector ('lcd_screen') if weights are provided.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


@dataclass
class LCDDetection:
    """Single detected LCD region sorted left-to-right."""
    remote_index: int               # 1-based index (1 = leftmost remote, 2 = next, ...)
    bbox: tuple[int, int, int, int] # (x1, y1, x2, y2) in original frame coordinates
    body_bbox: tuple[int, int, int, int] | None
    confidence: float
    crop_bgr: np.ndarray            # Original-aspect crop from frame
    normalized_bgr: np.ndarray      # Resized to config output_size (W, H)


def _clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))
    return x1, y1, x2, y2


class LCDExtractor:
    """Extracts one crop per AC remote LCD panel in a frame."""

    def __init__(self, cfg: dict):
        s1 = cfg.get("step1", cfg)
        self.method = s1.get("method", "opencv_bezel")
        self.yolo_weights = s1.get("yolo_weights", "")
        self.yolo_conf = float(s1.get("yolo_conf", 0.50))
        out_size = s1.get("output_size", [480, 640])
        self.out_w, self.out_h = int(out_size[0]), int(out_size[1])

        self.white_thresh = int(s1.get("white_thresh", 165))
        self.min_remote_area = int(s1.get("min_remote_area", 40000))
        self.lcd_dark_thresh = int(s1.get("lcd_dark_thresh", 150))
        self.bezel_trim_thresh = int(s1.get("bezel_trim_thresh", 45))
        self.min_lcd_area = int(s1.get("min_lcd_area", 10000))
        self.pad_px = int(s1.get("pad_px", 4))

        self._yolo = None
        if self.method == "yolo":
            if not self.yolo_weights or not Path(self.yolo_weights).exists():
                raise FileNotFoundError(f"YOLO weights not found: {self.yolo_weights}")
            from ultralytics import YOLO
            self._yolo = YOLO(self.yolo_weights)

    def detect_frame(self, frame_bgr: np.ndarray) -> list[LCDDetection]:
        """Detect all LCD screens in a single BGR frame, sorted left-to-right."""
        if self.method == "yolo":
            return self._detect_yolo(frame_bgr)
        return self._detect_opencv_bezel(frame_bgr)

    def crop_with_boxes(
        self, frame_bgr: np.ndarray, boxes: list[tuple[int, int, int, int]]
    ) -> list[LCDDetection]:
        """Extract crops using pre-stabilized bounding boxes."""
        h, w = frame_bgr.shape[:2]
        detections: list[LCDDetection] = []
        for idx, (x1, y1, x2, y2) in enumerate(boxes, start=1):
            cx1, cy1, cx2, cy2 = _clamp_box(x1, y1, x2, y2, w, h)
            crop = frame_bgr[cy1:cy2, cx1:cx2].copy()
            norm = cv2.resize(crop, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
            detections.append(
                LCDDetection(
                    remote_index=idx,
                    bbox=(cx1, cy1, cx2, cy2),
                    body_bbox=None,
                    confidence=1.0,
                    crop_bgr=crop,
                    normalized_bgr=norm,
                )
            )
        return detections

    def _detect_yolo(self, frame_bgr: np.ndarray) -> list[LCDDetection]:
        h, w = frame_bgr.shape[:2]
        res = self._yolo(frame_bgr, verbose=False)[0]
        raw = []
        for box in res.boxes:
            conf = float(box.conf[0])
            if conf < self.yolo_conf:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1, x2, y2 = _clamp_box(x1, y1, x2, y2, w, h)
            raw.append((x1, y1, x2, y2, conf))

        raw.sort(key=lambda b: b[0])
        out: list[LCDDetection] = []
        for idx, (x1, y1, x2, y2, conf) in enumerate(raw, start=1):
            crop = frame_bgr[y1:y2, x1:x2].copy()
            norm = cv2.resize(crop, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
            out.append(LCDDetection(idx, (x1, y1, x2, y2), None, conf, crop, norm))
        return out

    def _detect_opencv_bezel(self, frame_bgr: np.ndarray) -> list[LCDDetection]:
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Isolate bright white plastic remote bodies
        _, white_mask = cv2.threshold(gray, self.white_thresh, 255, cv2.THRESH_BINARY)
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        white_closed = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel_close)

        contours, _ = cv2.findContours(white_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_remote_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 120 or bh < 200:
                continue

            # Fill the outer white body contour so the recessed LCD becomes an interior hole.
            # Use almost the entire visible white body (95%) so clipped-bottom frames
            # (like dual-remote jigs) never slice off the bottom of the LCD.
            filled_body = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(filled_body, [cnt], -1, 255, thickness=-1)

            upper_y2 = by + int(bh * 0.95)
            roi_gray = gray[by:upper_y2, bx:bx + bw]
            roi_filled = filled_body[by:upper_y2, bx:bx + bw]

            # Inner LCD + bezel = dark pixels strictly inside the filled white body
            hole_mask = ((roi_filled == 255) & (roi_gray < self.lcd_dark_thresh)).astype(np.uint8) * 255
            # Erode slightly from outer contour boundary so edge shadows don't connect
            erode_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
            inner_valid = cv2.erode(roi_filled, erode_k)
            hole_mask = cv2.bitwise_and(hole_mask, inner_valid)

            # Clean small speckles
            hole_mask = cv2.morphologyEx(
                hole_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            )
            hole_mask = cv2.morphologyEx(
                hole_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
            )

            hole_cnts, _ = cv2.findContours(hole_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not hole_cnts:
                continue

            # Pick the top-most large dark rectangular hole (avoids bottom green buttons)
            valid_holes = []
            for hc in hole_cnts:
                if cv2.contourArea(hc) < self.min_lcd_area:
                    continue
                hx, hy, hw, hh = cv2.boundingRect(hc)
                aspect = hh / max(1, hw)
                if 0.9 <= aspect <= 2.2:
                    valid_holes.append((cv2.contourArea(hc), hx, hy, hw, hh))
            if not valid_holes:
                continue

            # Largest valid LCD candidate
            _, hx, hy, hw, hh = max(valid_holes, key=lambda t: t[0])

            # Refine inside the hole: if there's a thick black outer bezel (like 1-remote jig),
            # trim inward to the actual greenish LCD glass.
            lx1, ly1, lx2, ly2 = self._trim_outer_bezel(
                roi_gray[hy:hy + hh, hx:hx + hw], bx + hx, by + hy
            )
            lx1, ly1, lx2, ly2 = _clamp_box(
                lx1 - self.pad_px, ly1 - self.pad_px, lx2 + self.pad_px, ly2 + self.pad_px, w, h
            )

            candidates.append((lx1, ly1, lx2, ly2, (bx, by, bx + bw, by + bh)))

        # Sort left-to-right so Remote 1 is always left, Remote 2 is right
        candidates.sort(key=lambda c: c[0])

        detections: list[LCDDetection] = []
        for idx, (lx1, ly1, lx2, ly2, body_box) in enumerate(candidates, start=1):
            crop = frame_bgr[ly1:ly2, lx1:lx2].copy()
            norm = cv2.resize(crop, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
            detections.append(
                LCDDetection(
                    remote_index=idx,
                    bbox=(lx1, ly1, lx2, ly2),
                    body_bbox=body_box,
                    confidence=1.0,
                    crop_bgr=crop,
                    normalized_bgr=norm,
                )
            )
        return detections

    def _trim_outer_bezel(
        self, hole_gray: np.ndarray, offset_x: int, offset_y: int
    ) -> tuple[int, int, int, int]:
        """Trim thick dark outer plastic bezel around the LCD glass if present."""
        hh, hw = hole_gray.shape[:2]
        # Check if the outer ring of the hole is dark bezel (median brightness < 70)
        border_strip = np.concatenate([
            hole_gray[:max(2, hh // 20), :].ravel(),
            hole_gray[-max(2, hh // 20):, :].ravel(),
            hole_gray[:, :max(2, hw // 20)].ravel(),
            hole_gray[:, -max(2, hw // 20):].ravel(),
        ])
        if float(np.median(border_strip)) >= 75.0:
            return offset_x, offset_y, offset_x + hw, offset_y + hh

        # Look for bright-ish LCD glass inside the dark bezel (avoid outer edge reflections)
        inner = hole_gray.copy()
        margin = max(4, min(hw, hh) // 25)
        inner[:margin, :] = 0
        inner[-margin:, :] = 0
        inner[:, :margin] = 0
        inner[:, -margin:] = 0

        glass_mask = (inner > max(self.bezel_trim_thresh, 60)).astype(np.uint8) * 255
        glass_mask = cv2.morphologyEx(
            glass_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        )
        cnts, _ = cv2.findContours(glass_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return offset_x, offset_y, offset_x + hw, offset_y + hh

        largest = max(cnts, key=cv2.contourArea)
        area_ratio = cv2.contourArea(largest) / max(1, hw * hh)
        if area_ratio >= 0.45:
            gx, gy, gw, gh = cv2.boundingRect(largest)
            if gw >= 0.6 * hw and gh >= 0.6 * hh:
                return offset_x + gx, offset_y + gy, offset_x + gx + gw, offset_y + gy + gh

        return offset_x, offset_y, offset_x + hw, offset_y + hh


def stabilize_video_boxes(
    extractor: LCDExtractor, video_path: str | Path, sample_frames: int = 10
) -> list[tuple[int, int, int, int]]:
    """Compute median LCD bounding boxes over early frames to prevent jitter."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // max(1, sample_frames))
    samples_by_count: dict[int, list[list[tuple[int, int, int, int]]]] = {}

    for i in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue
        dets = extractor.detect_frame(frame)
        if dets:
            boxes = [d.bbox for d in dets]
            samples_by_count.setdefault(len(boxes), []).append(boxes)
        if sum(len(v) for v in samples_by_count.values()) >= sample_frames:
            break

    cap.release()
    if not samples_by_count:
        return []

    # Pick the most frequently observed remote count (e.g., 1 or 2 remotes)
    dominant_count = max(samples_by_count.keys(), key=lambda k: len(samples_by_count[k]))
    box_groups = np.array(samples_by_count[dominant_count], dtype=np.float32)  # [N, K, 4]
    median_boxes = np.median(box_groups, axis=0).astype(int)
    return [tuple(map(int, b)) for b in median_boxes]

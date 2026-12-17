# LCD QC v2 — Step-by-Step Pipeline

A clean, modular quality-control pipeline for AC remote LCD panels, built from scratch.
Works for **1 remote, 2 remotes, or multiple remotes** in the same camera frame.

## Folder Structure
- `config/settings.yaml` — Central configuration for each step.
- `src/` — Core step-by-step modules:
  - `step1_lcd_extractor.py` — Step 1: Detect and crop each LCD screen (`Remote 1`, `Remote 2`, ...).
  - `step2_phase_finder.py` — Step 2: Automatically classify each frame (`ALL_ON`, `SWEEP`, `NORMAL`, `BLANK`) and rank the sharpest `ALL_ON` frames.
  - `step3_align_inspect.py` — Step 3: Align `ALL_ON` frames to the golden reference (`data/golden_lcd.png`) and verify all 28 LCD ROIs + 7-segment digits.
  - `step4_pipeline.py` — Step 4: Full end-to-end pipeline combining Steps 1–3 + Sweep Ghost Check.
- `scripts/` — Standalone test & runner scripts:
  - `test_step1_extract.py` — Test Step 1 (LCD extraction)
  - `test_step2_phases.py` — Test Step 2 (Phase finder)
  - `run_qc.py` — Run full end-to-end QC on a single video or an entire dataset (`GOOD/` + `NOT GOOD/`)
- `data/` — Master reference `golden_lcd.png` and `rois.yaml`
- `outputs/` — Saved debug overlays, cropped previews, and Excel evaluation reports

## Step 1: Test LCD Extraction
Run on a single video (works with 1-remote or 2-remote videos):
```bash
python lcd_qc_v2/scripts/test_step1_extract.py --video "C:\Users\Mohit\Downloads\video@12FPS_20261209_174338 (1).mp4"
```

## Step 2: Test Automatic Phase Finder
```bash
python lcd_qc_v2/scripts/test_step2_phases.py --video "C:\Users\Mohit\Downloads\video@12FPS_20261209_174338 (1).mp4"
```

## Step 3 & 4: Run Full End-to-End QC
Single video (1 or 2 remotes):
```bash
python lcd_qc_v2/scripts/run_qc.py --video "C:\Users\Mohit\Downloads\video@12FPS_20261209_174338 (1).mp4"
```
Batch dataset evaluation (generates `evaluation_report.xlsx` + overlays):
```bash
python lcd_qc_v2/scripts/run_qc.py --dataset "Aug-28-2026/12 FPS"
```

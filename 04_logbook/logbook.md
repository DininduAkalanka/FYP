# Logbook

## Week 1 (2026-12-29)
- Did: Audited local VisDrone2019-DET dataset (matches official counts: train 6,471, val 548, test-dev 1,610, test-challenge 1,580 unlabeled; 0 missing pairs). Discovered 24 shared video sequence prefixes between official `train` (297 imgs) and `val` (28 imgs). Fixed leakage by writing and running `05_research/src/make_splits.py` (seed 0), forcing all 24 shared sequences into `D_sel`. Generated `splits/d_det.txt` (4,875 imgs, 147 seqs), `splits/d_sel.txt` (1,596 imgs, 61 seqs), `splits/val.txt`, `splits/test_dev.txt`, `splits/groups.csv`, `splits/split_summary.json`, and `configs/visdrone_ddet.yaml`.
- Problems: Rare classes (`tricycle`, `awning-tricycle`) are slightly higher share in `D_sel` due to group splitting; worth noting in Methodology.
- Next: Convert original VisDrone annotations to YOLO format (keeping original `annotations/` untouched), complete `01_explore_data.ipynb`, and run the Week 4 pilot (`YOLOv8s` & `YOLOv8l` ~10 epochs on Colab).

## Training record
| Model | GPU | Epochs | Time | Colab or Kaggle | Notes |
|---|---|---|---|---|---|
| pilot_v8s | Tesla T4 (14,913 MiB) | 10 | 20.8 min | Colab | Ultralytics 8.4.265, torch 2.14.1+cu130, 28.5 GFLOPs (fused), val mAP50=0.311, mAP50-95=0.175, P=0.429, R=0.324 (`pilot_v8s-3`). |
| pilot_v8l | Tesla T4 (14,913 MiB) | 10 | 43.3 min | Colab | Ultralytics 8.4.265, torch 2.14.1+cu130, 164.8 GFLOPs (fused), val mAP50=0.387, mAP50-95=0.226, P=0.500, R=0.386 (`pilot_v8l`). |
| v8s | | | | | |
| v8m | | | | | |
| v8l | | | | | |

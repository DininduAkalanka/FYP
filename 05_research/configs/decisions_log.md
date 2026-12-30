# Decisions log

Write every fixed choice here with the date. Do not change a choice without adding a new line saying why.

| Date | Decision | Why |
|------|----------|-----|
|      | Detectors: YOLOv8 s / m / l, COCO weights, fine-tuned on D_det | Same family, three sizes |
|      | Input size 640, 100 epochs, batch 8, seed 0 (same for all three) | Fair comparison, fits a T4 |
|      | Confidence threshold 0.25, IoU 0.5 for per-image F1 | |
|      | tau = 0.95 main; 0.90 and 0.98 for sensitivity | |
| 2026-12-29 | Split by video sequence prefix (`D_det` = 4,875 imgs / 147 seqs, 75.34%; `D_sel` = 1,596 imgs / 61 seqs, 24.66%; seed 0) | No leakage between detector training and selector/val/test |
| 2026-12-29 | Force all 24 `train`–`val` shared sequence prefixes (297 train imgs / 28 val imgs) into `D_sel`, never `D_det` | Guarantees 0 sequence overlap between `D_det` and `D_sel`, `val`, and `test_dev`; `StratifiedGroupKFold(groups=video_id)` keeps those 24 sequences together during Phase 2 CV |

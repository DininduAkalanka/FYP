# Decisions log

Write every fixed choice here with the date. Do not change a choice without adding a new line saying why.

| Date | Decision | Why |
|------|----------|-----|
|      | Detectors: YOLOv8 s / m / l, COCO weights, fine-tuned on D_det | Same family, three sizes |
|      | Input size 640, 100 epochs, batch 8, seed 0 (same for all three) | Fair comparison, fits a T4 |
|      | Confidence threshold 0.25, IoU 0.5 for per-image F1 | |
|      | tau = 0.95 main; 0.90 and 0.98 for sensitivity | |
|      | Split by video sequence (D_det about 75%, D_sel the rest) | No leakage between parts |

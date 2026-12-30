"""Convert VisDrone2019-DET annotations to Ultralytics YOLO format.

Reads original 8-column annotations (`x,y,w,h,score,category,truncation,occlusion`)
from `<split>/annotations/*.txt` and writes normalized YOLO labels
(`<class_id> <xc> <yc> <w> <h>`) to `<split>/labels/*.txt`.

- Maps VisDrone categories 1..10 -> YOLO class IDs 0..9.
- Drops category 0 (ignored regions) and category 11 (others) from YOLO labels.
- Keeps original `annotations/` folder completely untouched for F1 masking & RQ1.
"""

from __future__ import annotations

from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 05_research/
DATA_DIR = PROJECT_ROOT / "data"

SPLIT_FOLDERS = [
    "VisDrone2019-DET-train",
    "VisDrone2019-DET-val",
    "Visdrone2019DET TEST DEV",
]


def convert_split(folder_name: str) -> None:
    split_dir = DATA_DIR / folder_name
    img_dir = split_dir / "images"
    ann_dir = split_dir / "annotations"
    lbl_dir = split_dir / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted(
        f for f in img_dir.iterdir()
        if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    total_boxes = 0
    skipped_ignored = 0
    skipped_others = 0
    skipped_invalid = 0
    empty_label_files = 0

    for img_path in imgs:
        ann_path = ann_dir / f"{img_path.stem}.txt"
        out_path = lbl_dir / f"{img_path.stem}.txt"

        if not ann_path.is_file():
            raise FileNotFoundError(f"Missing annotation for {img_path.name}: {ann_path}")

        im = cv2.imread(str(img_path))
        if im is None:
            raise ValueError(f"Could not read image: {img_path}")
        img_h, img_w = im.shape[:2]

        lines_out: list[str] = []
        with ann_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                parts = raw.strip().split(",")
                if len(parts) < 6:
                    continue
                x, y, w, h = map(float, parts[:4])
                cat = int(parts[5])

                if cat == 0:
                    skipped_ignored += 1
                    continue
                if cat == 11:
                    skipped_others += 1
                    continue
                if not (1 <= cat <= 10):
                    skipped_invalid += 1
                    continue
                if w <= 0 or h <= 0:
                    skipped_invalid += 1
                    continue

                # Clamp box inside image bounds
                x1 = max(0.0, x)
                y1 = max(0.0, y)
                x2 = min(float(img_w), x + w)
                y2 = min(float(img_h), y + h)
                cw = x2 - x1
                ch = y2 - y1
                if cw <= 0 or ch <= 0:
                    skipped_invalid += 1
                    continue

                xc = (x1 + cw / 2.0) / img_w
                yc = (y1 + ch / 2.0) / img_h
                nw = cw / img_w
                nh = ch / img_h
                cls_id = cat - 1  # 1..10 -> 0..9

                lines_out.append(f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")
                total_boxes += 1

        if not lines_out:
            empty_label_files += 1

        with out_path.open("w", encoding="utf-8", newline="\n") as out:
            out.writelines(lines_out)

    print(
        f"{folder_name}: {len(imgs)} images -> {len(imgs)} label files | "
        f"kept={total_boxes} boxes, dropped_ignored={skipped_ignored}, "
        f"dropped_others={skipped_others}, dropped_invalid={skipped_invalid}, "
        f"empty_files={empty_label_files}"
    )


def main() -> None:
    for folder in SPLIT_FOLDERS:
        convert_split(folder)
    print("DONE: YOLO labels generated. Original annotations/ folders were left untouched.")


if __name__ == "__main__":
    main()

"""Create leak-free, video-sequence-grouped splits for VisDrone2019-DET.

Fixes the 24 shared sequence prefixes between official train and val by forcing
all overlapping train sequences into D_sel (never D_det), guaranteeing zero
sequence overlap between detector training (D_det) and D_sel, val, and test-dev.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 0
TARGET_DDET_FRAC = 0.75

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 05_research/
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = PROJECT_ROOT / "splits"

SPLIT_FOLDERS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test_dev": "Visdrone2019DET TEST DEV",
}


def list_images(folder_name: str) -> list[str]:
    img_dir = DATA_DIR / folder_name / "images"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {img_dir}")
    return sorted(
        f.name for f in img_dir.iterdir()
        if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def seq_id(filename: str) -> str:
    return filename.split("_", 1)[0]


def count_classes(folder_name: str, image_names: list[str]) -> Counter[int]:
    """Count valid VisDrone object categories (1..10) for the given images."""
    ann_dir = DATA_DIR / folder_name / "annotations"
    counts: Counter[int] = Counter()
    for name in image_names:
        ann_path = ann_dir / (Path(name).stem + ".txt")
        if not ann_path.is_file():
            continue
        with ann_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split(",")
                if len(parts) < 6:
                    continue
                cat = int(parts[5])
                if 1 <= cat <= 10:
                    counts[cat] += 1
    return counts


def main() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    train_imgs = list_images(SPLIT_FOLDERS["train"])
    val_imgs = list_images(SPLIT_FOLDERS["val"])
    test_imgs = list_images(SPLIT_FOLDERS["test_dev"])

    # Group train images by video sequence prefix
    train_by_seq: dict[str, list[str]] = defaultdict(list)
    for img in train_imgs:
        train_by_seq[seq_id(img)].append(img)

    val_seqs = {seq_id(img) for img in val_imgs}
    test_seqs = {seq_id(img) for img in test_imgs}
    train_seqs = set(train_by_seq.keys())

    # Identify train <-> val overlapping sequence prefixes
    shared_train_val = sorted(train_seqs & val_seqs)
    shared_set = set(shared_train_val)

    # Force ALL train sequences that also appear in val into D_sel
    dsel_seqs = set(shared_set)
    remaining_seqs = sorted(train_seqs - shared_set)

    # Deterministically shuffle remaining sequences and fill D_det up to ~75% of train
    rng = random.Random(SEED)
    rng.shuffle(remaining_seqs)

    target_ddet_count = round(len(train_imgs) * TARGET_DDET_FRAC)
    ddet_seqs: set[str] = set()
    ddet_count = 0

    for s in remaining_seqs:
        n = len(train_by_seq[s])
        # Add to D_det if doing so gets us closer to (or stays within) the target
        if abs((ddet_count + n) - target_ddet_count) <= abs(ddet_count - target_ddet_count):
            ddet_seqs.add(s)
            ddet_count += n
        else:
            dsel_seqs.add(s)

    ddet_imgs = sorted(img for s in ddet_seqs for img in train_by_seq[s])
    dsel_imgs = sorted(img for s in dsel_seqs for img in train_by_seq[s])

    # ---- Strict zero-leakage assertions ----
    assert len(ddet_imgs) + len(dsel_imgs) == len(train_imgs), "Train image count mismatch"
    assert set(ddet_imgs).isdisjoint(dsel_imgs), "Image overlap: D_det <-> D_sel"
    assert ddet_seqs.isdisjoint(dsel_seqs), "Sequence overlap: D_det <-> D_sel"
    assert ddet_seqs.isdisjoint(val_seqs), "Sequence overlap: D_det <-> val"
    assert ddet_seqs.isdisjoint(test_seqs), "Sequence overlap: D_det <-> test_dev"
    assert dsel_seqs.isdisjoint(test_seqs), "Sequence overlap: D_sel <-> test_dev"
    assert val_seqs.isdisjoint(test_seqs), "Sequence overlap: val <-> test_dev"

    # ---- Write split path lists (relative to 05_research/data/) ----
    def write_list(out_name: str, folder_name: str, imgs: list[str]) -> None:
        out_path = SPLITS_DIR / out_name
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            for img in imgs:
                fh.write(f"./{folder_name}/images/{img}\n")

    write_list("d_det.txt", SPLIT_FOLDERS["train"], ddet_imgs)
    write_list("d_sel.txt", SPLIT_FOLDERS["train"], dsel_imgs)
    write_list("val.txt", SPLIT_FOLDERS["val"], val_imgs)
    write_list("test_dev.txt", SPLIT_FOLDERS["test_dev"], test_imgs)

    # ---- Write master groups.csv ----
    groups_path = SPLITS_DIR / "groups.csv"
    with groups_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "image_id", "rel_path", "video_id", "in_train_val_overlap", "forced_to_dsel"])
        for split_name, folder_name, imgs in [
            ("d_det", SPLIT_FOLDERS["train"], ddet_imgs),
            ("d_sel", SPLIT_FOLDERS["train"], dsel_imgs),
            ("val", SPLIT_FOLDERS["val"], val_imgs),
            ("test_dev", SPLIT_FOLDERS["test_dev"], test_imgs),
        ]:
            for img in imgs:
                vid = seq_id(img)
                overlap = vid in shared_set
                forced = overlap and split_name == "d_sel"
                writer.writerow([
                    split_name,
                    Path(img).stem,
                    f"{folder_name}/images/{img}",
                    vid,
                    int(overlap),
                    int(forced),
                ])

    # ---- Class balance check (VisDrone categories 1..10) ----
    ddet_cls = count_classes(SPLIT_FOLDERS["train"], ddet_imgs)
    dsel_cls = count_classes(SPLIT_FOLDERS["train"], dsel_imgs)
    val_cls = count_classes(SPLIT_FOLDERS["val"], val_imgs)

    ddet_total_objs = sum(ddet_cls.values())
    dsel_total_objs = sum(dsel_cls.values())

    class_names = {
        1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van",
        6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor",
    }

    summary = {
        "seed": SEED,
        "target_ddet_fraction": TARGET_DDET_FRAC,
        "shared_train_val_prefixes_count": len(shared_train_val),
        "shared_train_val_prefixes": shared_train_val,
        "forced_train_images_to_dsel": sum(len(train_by_seq[s]) for s in shared_train_val),
        "val_images_in_shared_prefixes": sum(1 for img in val_imgs if seq_id(img) in shared_set),
        "counts": {
            "d_det": {"images": len(ddet_imgs), "sequences": len(ddet_seqs), "frac_of_train": round(len(ddet_imgs) / len(train_imgs), 4)},
            "d_sel": {"images": len(dsel_imgs), "sequences": len(dsel_seqs), "frac_of_train": round(len(dsel_imgs) / len(train_imgs), 4)},
            "val": {"images": len(val_imgs), "sequences": len(val_seqs)},
            "test_dev": {"images": len(test_imgs), "sequences": len(test_seqs)},
        },
        "overlap_checks": {
            "d_det_vs_d_sel_sequences": len(ddet_seqs & dsel_seqs),
            "d_det_vs_val_sequences": len(ddet_seqs & val_seqs),
            "d_det_vs_test_dev_sequences": len(ddet_seqs & test_seqs),
            "d_sel_vs_test_dev_sequences": len(dsel_seqs & test_seqs),
            "val_vs_test_dev_sequences": len(val_seqs & test_seqs),
            "d_sel_vs_val_sequences_note": len(dsel_seqs & val_seqs),
        },
        "class_distribution": {
            class_names[c]: {
                "d_det": ddet_cls[c],
                "d_det_pct": round(100 * ddet_cls[c] / ddet_total_objs, 2),
                "d_sel": dsel_cls[c],
                "d_sel_pct": round(100 * dsel_cls[c] / dsel_total_objs, 2),
                "val": val_cls[c],
            }
            for c in range(1, 11)
        },
    }

    summary_path = SPLITS_DIR / "split_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    # ---- Print clean summary ----
    print("SUCCESS: Leak-free splits created and verified.")
    print(f"  D_det   : {len(ddet_imgs):4d} imgs ({100*len(ddet_imgs)/len(train_imgs):.2f}% of train), {len(ddet_seqs):3d} sequences")
    print(f"  D_sel   : {len(dsel_imgs):4d} imgs ({100*len(dsel_imgs)/len(train_imgs):.2f}% of train), {len(dsel_seqs):3d} sequences "
          f"(includes {summary['forced_train_images_to_dsel']} forced imgs from {len(shared_train_val)} val-shared seqs)")
    print(f"  val     : {len(val_imgs):4d} imgs, {len(val_seqs):3d} sequences")
    print(f"  test_dev: {len(test_imgs):4d} imgs, {len(test_seqs):3d} sequences")
    print("\nZero-leakage sequence overlap checks:")
    for k, v in summary["overlap_checks"].items():
        print(f"  {k}: {v}")
    print("\nClass balance (object % share):")
    for c in range(1, 11):
        name = class_names[c]
        row = summary["class_distribution"][name]
        print(f"  {c:2d} {name:16s}: D_det {row['d_det_pct']:5.2f}% ({row['d_det']:6d}) | D_sel {row['d_sel_pct']:5.2f}% ({row['d_sel']:5d})")
    print(f"\nSaved to: {SPLITS_DIR}")


if __name__ == "__main__":
    main()

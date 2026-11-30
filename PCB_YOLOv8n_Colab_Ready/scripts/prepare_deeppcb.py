import argparse
import random
import shutil
from pathlib import Path
import yaml

CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
NAME_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

def parse_label_line(line):
    parts = line.strip().replace(",", " ").split()
    if len(parts) < 5:
        return None
    x1, y1, x2, y2 = map(float, parts[:4])
    raw_cls = parts[4].lower()
    if raw_cls in NAME_TO_ID:
        cls_id = NAME_TO_ID[raw_cls]
    else:
        # DeepPCB sering menyimpan kelas sebagai angka 1..6.
        cls_num = int(float(raw_cls))
        if 1 <= cls_num <= 6:
            cls_id = cls_num - 1
        elif 0 <= cls_num <= 5:
            cls_id = cls_num
        else:
            raise ValueError(f"ID kelas tidak dikenal: {raw_cls}")
    return x1, y1, x2, y2, cls_id

def find_pairs(root):
    root = Path(root)
    label_by_stem = {}
    for txt in root.rglob("*.txt"):
        label_by_stem[txt.stem] = txt

    pairs = []
    for image in root.rglob("*_test.jpg"):
        stem = image.stem[:-5] if image.stem.endswith("_test") else image.stem
        label = label_by_stem.get(stem)
        if label is None:
            # Fallback: cari file txt dengan nama dasar yang sama.
            candidates = list(image.parent.parent.rglob(stem + ".txt"))
            if candidates:
                label = candidates[0]
        if label is not None:
            pairs.append((image, label))
    return pairs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="/content/DeepPCB/PCBData")
    parser.add_argument("--output", default="/content/pcb_dataset")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pairs = find_pairs(args.source)
    if not pairs:
        raise SystemExit(
            "Tidak menemukan pasangan *_test.jpg dan .txt. "
            "Periksa struktur dataset dengan find /content/DeepPCB -type f | head."
        )

    # Pisahkan berdasarkan folder group teratas untuk mengurangi kebocoran antar papan.
    groups = {}
    for image, label in pairs:
        rel = image.relative_to(Path(args.source))
        group = rel.parts[0] if len(rel.parts) > 1 else image.parent.name
        groups.setdefault(group, []).append((image, label))

    group_names = sorted(groups)
    random.Random(args.seed).shuffle(group_names)
    n = len(group_names)
    n_train = max(1, int(n * 0.70))
    n_val = max(1, int(n * 0.15)) if n >= 3 else 0
    train_groups = set(group_names[:n_train])
    val_groups = set(group_names[n_train:n_train+n_val])
    test_groups = set(group_names[n_train+n_val:])
    if not test_groups and len(group_names) >= 2:
        moved = sorted(train_groups)[-1]
        train_groups.remove(moved)
        test_groups.add(moved)

    split_for_group = {}
    for g in train_groups: split_for_group[g] = "train"
    for g in val_groups: split_for_group[g] = "val"
    for g in test_groups: split_for_group[g] = "test"

    output = Path(args.output)
    counts = {"train": 0, "val": 0, "test": 0}
    for image, label in pairs:
        rel = image.relative_to(Path(args.source))
        group = rel.parts[0] if len(rel.parts) > 1 else image.parent.name
        split = split_for_group[group]
        from PIL import Image
        with Image.open(image) as im:
            width, height = im.size
        yolo_lines = []
        for line in label.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            parsed = parse_label_line(line)
            if parsed is None:
                continue
            x1, y1, x2, y2, cls_id = parsed
            x1, x2 = sorted((max(0.0, min(float(width), x1)), max(0.0, min(float(width), x2))))
            y1, y2 = sorted((max(0.0, min(float(height), y1)), max(0.0, min(float(height), y2))))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            xc = ((x1 + x2) / 2) / width
            yc = ((y1 + y2) / 2) / height
            yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw/width:.6f} {bh/height:.6f}")

        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{rel.parts[0]}_{image.stem}.jpg"
        shutil.copy2(image, image_dir / out_name)
        (label_dir / (Path(out_name).stem + ".txt")).write_text(
            "\n".join(yolo_lines), encoding="utf-8"
        )
        counts[split] += 1

    data_yaml = {
        "path": str(output),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)}
    }
    (output / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8"
    )
    print("Pasangan gambar ditemukan:", len(pairs))
    print("Jumlah per split:", counts)
    print("Konfigurasi:", output / "data.yaml")

if __name__ == "__main__":
    main()

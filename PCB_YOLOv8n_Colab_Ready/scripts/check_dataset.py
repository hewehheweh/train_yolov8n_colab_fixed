import argparse
from pathlib import Path
import yaml

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/content/pcb_dataset/data.yaml")
    args = p.parse_args()
    cfg_path = Path(args.data)
    cfg = yaml.safe_load(cfg_path.read_text())
    root = Path(cfg.get("path", cfg_path.parent))
    names = cfg["names"]
    print("Root:", root)
    print("Kelas:", names)
    errors = []
    for split in ("train", "val", "test"):
        if split not in cfg:
            continue
        image_dir = root / cfg[split]
        label_dir = root / "labels" / split
        images = [x for x in image_dir.glob("*") if x.suffix.lower() in {".jpg",".jpeg",".png",".bmp"}]
        print(f"{split}: {len(images)} gambar")
        if not image_dir.exists():
            errors.append(f"Folder gambar tidak ada: {image_dir}")
            continue
        if not label_dir.exists():
            errors.append(f"Folder label tidak ada: {label_dir}")
            continue
        for image in images:
            label = label_dir / (image.stem + ".txt")
            if not label.exists():
                errors.append(f"Label tidak ditemukan: {label}")
                continue
            for line_no, line in enumerate(label.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"Format salah: {label}:{line_no}")
                    continue
                try:
                    cls = int(parts[0])
                    vals = list(map(float, parts[1:]))
                    if cls < 0 or cls >= len(names):
                        errors.append(f"ID kelas di luar rentang: {label}:{line_no}")
                    if any(v < 0 or v > 1 for v in vals):
                        errors.append(f"Koordinat tidak ternormalisasi: {label}:{line_no}")
                except ValueError:
                    errors.append(f"Nilai bukan angka: {label}:{line_no}")
    if errors:
        print("\nDitemukan masalah:")
        for e in errors[:50]: print("-", e)
        raise SystemExit(f"Total masalah: {len(errors)}")
    print("Pemeriksaan struktur dan label selesai tanpa error.")

if __name__ == "__main__":
    main()

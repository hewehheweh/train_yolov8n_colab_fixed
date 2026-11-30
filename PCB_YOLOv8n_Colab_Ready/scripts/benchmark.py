import argparse
import time
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/content/runs/pcb/yolov8n_pcb/weights/best.pt")
    p.add_argument("--images", default="/content/pcb_dataset/images/test")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--limit", type=int, default=100)
    args = p.parse_args()

    paths = [x for x in Path(args.images).glob("*") if x.suffix.lower() in {".jpg",".jpeg",".png"}]
    paths = paths[:args.limit]
    if not paths:
        raise SystemExit("Tidak ada gambar untuk benchmark.")
    model = YOLO(args.model)

    for _ in range(5):
        model.predict(str(paths[0]), imgsz=args.imgsz, device=args.device, verbose=False)
    if str(args.device) != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()

    times = []
    for path in paths:
        if str(args.device) != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        model.predict(str(path), imgsz=args.imgsz, device=args.device, verbose=False)
        if str(args.device) != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)

    print("Jumlah gambar:", len(times))
    print(f"Rata-rata inferensi: {np.mean(times):.2f} ms/gambar")
    print(f"Median inferensi   : {np.median(times):.2f} ms/gambar")
    print(f"Std deviasi        : {np.std(times):.2f} ms")

if __name__ == "__main__":
    main()

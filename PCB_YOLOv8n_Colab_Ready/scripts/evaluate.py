import argparse
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/content/runs/pcb/yolov8n_pcb/weights/best.pt")
    p.add_argument("--data", default="/content/pcb_dataset/data.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    args = p.parse_args()

    model = YOLO(args.model)
    metrics = model.val(
        data=args.data, split="test", imgsz=args.imgsz,
        device=args.device, plots=True
    )
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"mAP50     : {float(metrics.box.map50):.4f}")
    print(f"mAP50-95  : {float(metrics.box.map):.4f}")

if __name__ == "__main__":
    main()

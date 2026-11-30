import argparse
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/content/pcb_dataset/data.yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--project", default="/content/runs/pcb")
    p.add_argument("--name", default="yolov8n_pcb")
    args = p.parse_args()

    model = YOLO("yolov8n.pt")
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=2,
        patience=20,
        pretrained=True,
        project=args.project,
        name=args.name,
        plots=True,
        seed=42,
        deterministic=True
    )

if __name__ == "__main__":
    main()

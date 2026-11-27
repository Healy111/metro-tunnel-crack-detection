"""基于预训练 YOLOv8n-crack-seg 在地铁隧道裂缝+管片接缝抗干扰数据集上微调训练。"""

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="微调地铁隧道混凝土裂缝 YOLO-seg 模型")
    parser.add_argument("--data", type=str, default="data/yolo_tunnel_seg/dataset.yaml")
    parser.add_argument("--base-weights", type=str, default="models/pretrained_base/yolov8n/weights/best.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=384)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out-weight", type=str, default="models/tunnel_crack_yolov8n_seg.pt")
    args = parser.parse_args()

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Training device: {device} | base weights: {args.base_weights}")

    model = YOLO(args.base_weights)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project="runs/tunnel_seg",
        name="yolov8n_tunnel_seam_ft",
        exist_ok=True,
        workers=args.workers,
        patience=8,
        lr0=0.002,
        lrf=0.05,
        cos_lr=True,
        weight_decay=0.0005,
        hsv_h=0.01,
        hsv_s=0.35,
        hsv_v=0.40,  # 模拟隧道暗角与光照变化
        degrees=10.0,
        translate=0.10,
        scale=0.35,
        fliplr=0.5,
        flipud=0.3,
        mosaic=0.4,
        close_mosaic=4,
        overlap_mask=True,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    out_pt = Path(args.out_weight)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_pt)
    print(f"Saved fine-tuned tunnel crack YOLO-seg model to: {out_pt.resolve()}")


if __name__ == "__main__":
    main()

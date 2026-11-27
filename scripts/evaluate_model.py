"""评估微调前后的 YOLO-seg 模型在真实隧道裂缝与纯管片接缝负样本上的对比表现。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from ultralytics import YOLO

from core.config import DetectionConfig
from core.detector import TunnelCrackDetector


def eval_on_val(model_path: str, data_yaml: str, val_img_dir: str, conf: float = 0.25) -> None:
    print(f"\n================ Evaluating: {model_path} ================")
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, imgsz=384, device="cpu", verbose=False)
    print(
        f"Box mAP50: {metrics.box.map50:.4f} | Box mAP50-95: {metrics.box.map:.4f} | "
        f"Mask mAP50: {metrics.seg.map50:.4f} | Mask mAP50-95: {metrics.seg.map:.4f}"
    )

    # 专门统计在纯管片拼装缝（seam_neg_*.jpg）上的误检率（含几何接缝抑制开关前后对比）
    detector = TunnelCrackDetector(model_path)
    seam_imgs = sorted(Path(val_img_dir).glob("seam_neg_*.jpg"))
    fp_raw = 0
    fp_with_supp = 0
    for p in seam_imgs:
        img = cv2.imread(str(p))
        c_raw, _, _ = detector.detect(img, DetectionConfig(conf_threshold=conf, imgsz=384, enable_seam_suppression=False))
        c_sup, _, _ = detector.detect(img, DetectionConfig(conf_threshold=conf, imgsz=384, enable_seam_suppression=True))
        if len(c_raw) > 0:
            fp_raw += 1
        if len(c_sup) > 0:
            fp_with_supp += 1

    n = max(len(seam_imgs), 1)
    print(
        f"Pure Lining Seam Negative Control ({len(seam_imgs)} images): "
        f"Raw YOLO FP = {fp_raw}/{n} ({fp_raw/n*100:.1f}%) | "
        f"With Seam Suppression FP = {fp_with_supp}/{n} ({fp_with_supp/n*100:.1f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=str, default="models/pretrained_base/yolov8n/weights/best.pt")
    parser.add_argument("--finetuned", type=str, default="models/tunnel_crack_yolov8n_seg.pt")
    parser.add_argument("--data", type=str, default="data/yolo_tunnel_seg/dataset.yaml")
    parser.add_argument("--val-imgs", type=str, default="data/yolo_tunnel_seg/images/val")
    args = parser.parse_args()

    if Path(args.base).exists():
        eval_on_val(args.base, args.data, args.val_imgs)
    if Path(args.finetuned).exists():
        eval_on_val(args.finetuned, args.data, args.val_imgs)


if __name__ == "__main__":
    main()

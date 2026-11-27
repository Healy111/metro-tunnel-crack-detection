"""基于 Ultralytics YOLO-seg 的地铁隧道裂缝实例分割与管片接缝抑制模块。"""

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import List, Optional, Tuple

# 确保在 Streamlit Cloud 等只读主目录环境中 Ultralytics 配置目录可写
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "Ultralytics"))

import cv2
import numpy as np
from ultralytics import YOLO

from .config import DEFAULT_MODEL_RELATIVE_PATHS, DetectionConfig


@dataclass
class DetectedCrackRaw:
    """YOLO-seg 检出的单条裂缝原始掩膜与置信度。"""

    mask: np.ndarray  # uint8 (H, W), 0/255
    confidence: float
    bbox: Tuple[int, int, int, int]
    is_filtered_seam: bool = False


def resolve_default_model_path(base_dir: Optional[Path] = None) -> Path:
    """查找默认可用的 YOLO-seg 裂缝分割权重文件。"""
    root = base_dir if base_dir is not None else Path(__file__).resolve().parent.parent
    for rel in DEFAULT_MODEL_RELATIVE_PATHS:
        candidate = root / rel
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "未找到 YOLO-seg 裂缝分割权重文件，请确认 models/tunnel_crack_yolov8n_seg.pt 是否存在。"
    )


class TunnelCrackDetector:
    """地铁隧道混凝土裂缝实例分割器（YOLO-seg + 管片接缝几何抑制）。"""

    def __init__(self, model_path: Optional[str] = None):
        resolved = Path(model_path) if model_path else resolve_default_model_path()
        if not resolved.exists():
            raise FileNotFoundError(f"模型权重不存在：{resolved}")
        self.model_path = resolved
        self.model = YOLO(str(resolved))

    def detect(
        self,
        image_bgr: np.ndarray,
        config: DetectionConfig,
    ) -> Tuple[List[DetectedCrackRaw], List[DetectedCrackRaw], np.ndarray]:
        """对单张图像执行 YOLO-seg 推理。

        Returns:
            valid_cracks: 过滤后的真实裂缝列表
            filtered_seams: 被识别并抑制的疑似管片拼装缝列表
            combined_mask: 所有真实裂缝合并后的二值掩膜 (H, W) uint8
        """
        h, w = image_bgr.shape[:2]
        results = self.model.predict(
            source=image_bgr,
            conf=float(config.conf_threshold),
            iou=float(config.iou_threshold),
            imgsz=int(config.imgsz),
            retina_masks=True,
            verbose=False,
        )

        valid_cracks: List[DetectedCrackRaw] = []
        filtered_seams: List[DetectedCrackRaw] = []
        combined_mask = np.zeros((h, w), dtype=np.uint8)

        if not results or results[0].masks is None:
            return valid_cracks, filtered_seams, combined_mask

        res = results[0]
        masks_data = res.masks.data.cpu().numpy()  # (N, H, W)
        confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.ones(len(masks_data))

        raw_candidates: List[DetectedCrackRaw] = []
        min_area = int(config.min_crack_area_px)
        for idx, m in enumerate(masks_data):
            if m.shape[0] != h or m.shape[1] != w:
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            mask_u8 = ((m > 0.5).astype(np.uint8)) * 255
            # 清理单个实例内部极微小的游离噪点（保留面积达标的主连通域）
            mask_u8 = self._clean_instance_noise(mask_u8, min_blob_area=max(16, min_area // 2))
            area = int(np.count_nonzero(mask_u8))
            if area < min_area:
                continue

            ys, xs = np.nonzero(mask_u8)
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            raw_candidates.append(
                DetectedCrackRaw(
                    mask=mask_u8,
                    confidence=float(confs[idx]),
                    bbox=bbox,
                )
            )

        # 合并同裂缝的邻近断裂片段，避免单条长裂缝被拆成多条零碎小段
        merged_candidates = self._merge_overlapping_instances(raw_candidates, h, w, min_area_px=min_area)

        for cand in merged_candidates:
            if config.enable_seam_suppression and self._is_likely_lining_seam(
                cand.mask,
                linearity_thresh=config.seam_linearity_threshold,
            ):
                cand.is_filtered_seam = True
                filtered_seams.append(cand)
            else:
                valid_cracks.append(cand)
                combined_mask = cv2.bitwise_or(combined_mask, cand.mask)

        # 按面积/置信度排序，确保编号稳定可读
        valid_cracks.sort(
            key=lambda c: (int(np.count_nonzero(c.mask)), c.confidence),
            reverse=True,
        )
        return valid_cracks, filtered_seams, combined_mask

    @staticmethod
    def _clean_instance_noise(mask_u8: np.ndarray, min_blob_area: int = 20) -> np.ndarray:
        """过滤单个掩膜内部面积过小或远离主干的孤立噪点。"""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        if num_labels <= 1:
            return mask_u8

        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(np.max(areas)) if len(areas) > 0 else 0
        cleaned = np.zeros_like(mask_u8)
        for lid in range(1, num_labels):
            area = int(stats[lid, cv2.CC_STAT_AREA])
            # 保留主连通域或面积达标的合理分段
            if area == max_area or (area >= min_blob_area and area >= max_area * 0.08):
                cleaned[labels == lid] = 255
        return cleaned

    @staticmethod
    def _merge_overlapping_instances(
        candidates: List[DetectedCrackRaw],
        h: int,
        w: int,
        min_area_px: int = 40,
    ) -> List[DetectedCrackRaw]:
        """按尺度自适应邻域聚类合并同裂缝掩膜碎片，保持精确原始掩膜像素不变。"""
        if not candidates:
            return candidates

        union = np.zeros((h, w), dtype=np.uint8)
        for c in candidates:
            union = cv2.bitwise_or(union, c.mask)

        # 使用约图像短边 4.5%（限制在 13~27 px）的邻域膨胀聚类同一条物理裂缝的微小断续
        k = max(13, min(27, int(min(h, w) * 0.045) | 1))
        dilated = cv2.dilate(union, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        num_labels, labels = cv2.connectedComponents(dilated, connectivity=8)

        merged: List[DetectedCrackRaw] = []
        for lid in range(1, num_labels):
            comp_mask = np.where((labels == lid) & (union > 0), 255, 0).astype(np.uint8)
            area = int(np.count_nonzero(comp_mask))
            if area < min_area_px:
                continue

            # 取覆盖该连通域的候选框最高置信度
            best_conf = 0.0
            for c in candidates:
                if np.any((c.mask > 0) & (comp_mask > 0)):
                    best_conf = max(best_conf, c.confidence)

            ys, xs = np.nonzero(comp_mask)
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            merged.append(
                DetectedCrackRaw(
                    mask=comp_mask,
                    confidence=best_conf,
                    bbox=bbox,
                )
            )
        return merged

    @staticmethod
    def _is_likely_lining_seam(mask_u8: np.ndarray, linearity_thresh: float = 0.994) -> bool:
        """基于几何线性度、轴向对齐度与跨幅特征判定是否为人工管片拼装缝（环缝/纵缝）。

        真实混凝土裂缝通常存在一定曲折与宽度起伏；
        盾构管片拼装缝具有极高直线性、严格贴近水平/竖直方向（±3.5°内）且贯穿图像大部分幅面。
        """
        h, w = mask_u8.shape[:2]
        ys, xs = np.nonzero(mask_u8)
        if len(xs) < 80:
            return False

        pts = np.column_stack([xs, ys]).astype(np.float64)
        centered = pts - np.mean(pts, axis=0)
        cov = np.cov(centered, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.sort(np.maximum(eigvals, 1e-9))
        linearity = float(eigvals[1] / (eigvals[0] + eigvals[1]))

        if linearity < linearity_thresh:
            return False

        # 计算主方向角（相对水平 0° 或竖直 90° 的偏差）
        principal = eigvecs[:, int(np.argmax(np.linalg.eigh(cov)[0]))]
        angle = float(np.degrees(np.arctan2(abs(principal[1]), abs(principal[0]))))
        axis_dev = min(angle, abs(90.0 - angle))

        # 跨幅比例：接缝通常贯穿图像的较长距离（≥ 72% 宽度或高度）
        span_x = float(xs.max() - xs.min()) / max(float(w), 1.0)
        span_y = float(ys.max() - ys.min()) / max(float(h), 1.0)
        major_span = max(span_x, span_y)

        # 法向投影标准差极小，说明几乎毫无弯折
        normal_vec = np.array([-principal[1], principal[0]])
        perp_proj = centered @ normal_vec
        perp_std = float(np.std(perp_proj))

        return (axis_dev <= 3.5) and (major_span >= 0.72) and (perp_std <= 3.2)

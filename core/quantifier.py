"""裂缝几何尺寸量化与形态/走向自动分类模块。

基于实例分割掩膜执行：
1. 形态学细化与骨架提取（Skeletonization）
2. 8 邻域真实弧长计算（长度 mm）
3. 欧氏距离变换计算最大宽度与平均宽度（宽度 mm）及最宽点定位
4. 骨架分叉拓扑分析 + PCA 主方向角分析，实现 4 类裂缝自动分类：
   - 纵向裂缝
   - 横向（环向）裂缝
   - 斜向裂缝
   - 网状/分支裂缝
"""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
from skimage.morphology import skeletonize

from .config import QuantConfig


@dataclass
class CrackMetrics:
    """单条裂缝的几何量化与分类结果。"""

    crack_id: int
    confidence: float
    category: str  # 纵向裂缝 / 横向（环向）裂缝 / 斜向裂缝 / 网状/分支裂缝
    angle_deg: float  # 与隧道纵轴的夹角 [0, 90]
    length_px: float
    length_mm: float
    max_width_px: float
    max_width_mm: float
    avg_width_px: float
    avg_width_mm: float
    area_px: int
    area_mm2: float
    tortuosity: float  # 曲折度 = 实际弧长 / 弦长
    branch_count: int  # 有效分叉节点数
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    max_width_point: Tuple[int, int]  # (x, y)
    mask: np.ndarray  # uint8 (H, W) 0/255
    skeleton: np.ndarray  # uint8 (H, W) 0/255


class CrackQuantifier:
    """裂缝几何参数量化与形态分类器。"""

    def __init__(self, config: QuantConfig):
        self.config = config

    def quantify_single(
        self,
        crack_id: int,
        mask_u8: np.ndarray,
        confidence: float,
    ) -> CrackMetrics:
        """对单条裂缝掩膜完成骨架提取、尺寸量化与类别判定。"""
        # 1. 掩膜清理与闭运算，消除极微小的 1px 断裂或空洞
        clean_mask = self._refine_mask(mask_u8)
        area_px = int(np.count_nonzero(clean_mask))
        if area_px == 0:
            raise ValueError(f"裂缝 #{crack_id} 掩膜为空。")

        ys, xs = np.nonzero(clean_mask)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

        # 在局部 ROI 内执行骨架化与距离变换，加速且降低大图内存开销
        pad = 4
        h, w = clean_mask.shape[:2]
        rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
        rx2, ry2 = min(w, x2 + pad + 1), min(h, y2 + pad + 1)
        roi_mask = clean_mask[ry1:ry2, rx1:rx2]

        # 2. 骨架提取
        skel_bool = skeletonize(roi_mask > 0)
        skel_roi = (skel_bool.astype(np.uint8)) * 255

        # 若极端细小目标骨架退化为空，取掩膜质心单点
        if np.count_nonzero(skel_roi) == 0:
            cy = int(np.mean(ys)) - ry1
            cx = int(np.mean(xs)) - rx1
            skel_roi[np.clip(cy, 0, skel_roi.shape[0] - 1), np.clip(cx, 0, skel_roi.shape[1] - 1)] = 255

        skel_full = np.zeros_like(clean_mask)
        skel_full[ry1:ry2, rx1:rx2] = skel_roi

        # 3. 欧氏距离变换计算裂缝局部宽度
        dist_map = cv2.distanceTransform(roi_mask, cv2.DIST_L2, 5)
        skel_ys, skel_xs = np.nonzero(skel_roi)
        # 局部半径 * 2 即为该骨架处的垂直裂缝宽度（最小不低于 1.0 px）
        widths_px = np.maximum(dist_map[skel_ys, skel_xs] * 2.0, 1.0)

        max_idx = int(np.argmax(widths_px))
        max_width_px = float(widths_px[max_idx])
        avg_width_px = float(np.mean(widths_px))
        max_w_pt = (int(skel_xs[max_idx] + rx1), int(skel_ys[max_idx] + ry1))

        # 4. 8 邻域骨架弧长计算
        length_px = self._compute_skeleton_length(skel_roi > 0)
        if length_px < 1.0:
            # 退化短小目标使用最小外接矩形长边
            rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
            length_px = float(max(rect[1][0], rect[1][1], 1.0))

        # 5. 曲折度计算（骨架弧长 / 端点最大弦长）
        chord_px = self._compute_chord_length(skel_xs, skel_ys)
        tortuosity = float(length_px / max(chord_px, 1.0))

        # 6. 有效分叉点检测与主方向角计算
        branch_count, secondary_ratio = self._analyze_branches(skel_roi > 0)
        angle_deg = self._compute_axis_angle(skel_xs, skel_ys)
        category = self._classify_crack(
            angle_deg=angle_deg,
            branch_count=branch_count,
            secondary_ratio=secondary_ratio,
            length_px=length_px,
        )

        # 7. 像素 → 物理尺寸换算
        scale = float(self.config.mm_per_pixel)
        length_mm = length_px * scale
        max_width_mm = max_width_px * scale
        avg_width_mm = avg_width_px * scale
        area_mm2 = float(area_px) * (scale ** 2)

        return CrackMetrics(
            crack_id=crack_id,
            confidence=round(float(confidence), 4),
            category=category,
            angle_deg=round(angle_deg, 1),
            length_px=round(length_px, 2),
            length_mm=round(length_mm, 2),
            max_width_px=round(max_width_px, 2),
            max_width_mm=round(max_width_mm, 3),
            avg_width_px=round(avg_width_px, 2),
            avg_width_mm=round(avg_width_mm, 3),
            area_px=area_px,
            area_mm2=round(area_mm2, 2),
            tortuosity=round(tortuosity, 3),
            branch_count=branch_count,
            bbox=(x1, y1, x2, y2),
            max_width_point=max_w_pt,
            mask=clean_mask,
            skeleton=skel_full,
        )

    @staticmethod
    def _refine_mask(mask_u8: np.ndarray) -> np.ndarray:
        """轻度闭运算并保留二值形态。"""
        binary = ((mask_u8 > 0).astype(np.uint8)) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return closed

    @staticmethod
    def _compute_skeleton_length(skel_bool: np.ndarray) -> float:
        """按 8 邻域连接计算骨架真实像素弧长（正交步长 1.0，对角步长 √2）。"""
        s = skel_bool.astype(np.uint8)
        if np.count_nonzero(s) <= 1:
            return float(np.count_nonzero(s))

        # 水平与垂直相邻对
        horiz = int(np.sum(s[:, :-1] & s[:, 1:]))
        vert = int(np.sum(s[:-1, :] & s[1:, :]))
        # 两条对角相邻对
        diag1 = int(np.sum(s[:-1, :-1] & s[1:, 1:]))
        diag2 = int(np.sum(s[:-1, 1:] & s[1:, :-1]))

        # 扣除 2×2 拐角处重复计数的对角边
        diag_total = diag1 + diag2
        return float(horiz + vert) + float(diag_total) * 1.41421356

    @staticmethod
    def _compute_chord_length(xs: np.ndarray, ys: np.ndarray) -> float:
        """近似计算骨架端点间的最大跨度（弦长）。"""
        if len(xs) < 2:
            return 1.0
        pts = np.column_stack([xs, ys]).astype(np.float32)
        if len(pts) > 250:
            hull = cv2.convexHull(pts).reshape(-1, 2)
        else:
            hull = pts
        diff = hull[:, None, :] - hull[None, :, :]
        dists = np.sqrt(np.sum(diff ** 2, axis=-1))
        return float(np.max(dists)) if dists.size > 0 else 1.0

    def _analyze_branches(self, skel_bool: np.ndarray) -> Tuple[int, float]:
        """识别有效骨架分叉节点数量及非主干分支长度占比（自动过滤微小毛刺）。"""
        s = skel_bool.astype(np.uint8)
        total_pts = int(np.count_nonzero(s))
        if total_pts < 20:
            return 0, 0.0

        # 计算每个骨架像素的 8 邻域骨架邻居数
        kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
        neighbor_count = cv2.filter2D(s, cv2.CV_8U, kernel, borderType=cv2.BORDER_CONSTANT)
        junction_mask = ((s > 0) & (neighbor_count >= 3)).astype(np.uint8)

        # 3×3 膨胀合并同一交叉处的相邻像素，避免一个交叉口被重复计数
        j_merged = cv2.dilate(junction_mask, np.ones((3, 3), dtype=np.uint8))
        num_j_labels, j_labels = cv2.connectedComponents(j_merged)
        if num_j_labels <= 1:
            return 0, 0.0

        # 去掉交叉点后统计各个分支片段的像素长度，仅保留大于毛刺阈值的有效分支
        segments_mask = ((s > 0) & (j_merged == 0)).astype(np.uint8)
        num_seg, seg_labels = cv2.connectedComponents(segments_mask, connectivity=8)

        seg_lengths: List[int] = []
        valid_seg_ids = set()
        min_branch_len = max(6, int(self.config.branch_min_length_px))

        for sid in range(1, num_seg):
            seg_len = int(np.count_nonzero(seg_labels == sid))
            if seg_len >= min_branch_len:
                seg_lengths.append(seg_len)
                valid_seg_ids.add(sid)

        if len(seg_lengths) <= 2:
            # 只有 1~2 条长分支，说明交叉点只是微小毛刺，不算真正分叉
            return 0, 0.0

        # 统计至少连接 3 条有效长分支的真实分叉簇数量
        valid_junctions = 0
        for jid in range(1, num_j_labels):
            j_region = cv2.dilate((j_labels == jid).astype(np.uint8), np.ones((3, 3), dtype=np.uint8))
            touched_segs = set(np.unique(seg_labels[j_region > 0])) & valid_seg_ids
            if len(touched_segs) >= 3:
                valid_junctions += 1

        seg_lengths.sort(reverse=True)
        # 最长两条近似视为主干，其余为次级分支
        main_sum = sum(seg_lengths[:2])
        secondary_sum = sum(seg_lengths[2:])
        secondary_ratio = float(secondary_sum / max(main_sum + secondary_sum, 1))
        return valid_junctions, secondary_ratio

    def _compute_axis_angle(self, xs: np.ndarray, ys: np.ndarray) -> float:
        """通过 PCA 主成分分析计算裂缝主方向与隧道纵轴的夹角 [0°, 90°]。"""
        if len(xs) < 2:
            return 0.0

        pts = np.column_stack([xs, ys]).astype(np.float64)
        pts_centered = pts - np.mean(pts, axis=0)
        cov = np.cov(pts_centered, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal_vec = eigvecs[:, int(np.argmax(eigvals))]  # (dx, dy)

        dx, dy = abs(float(principal_vec[0])), abs(float(principal_vec[1]))
        # 与图像水平轴的夹角 [0°, 90°]
        angle_from_horiz = float(np.degrees(np.arctan2(dy, dx)))

        if self.config.tunnel_axis == "vertical":
            # 若隧道纵轴在图像中呈竖直方向，则夹角互补
            return 90.0 - angle_from_horiz
        return angle_from_horiz

    @staticmethod
    def _classify_crack(
        angle_deg: float,
        branch_count: int,
        secondary_ratio: float,
        length_px: float,
    ) -> str:
        """综合骨架拓扑分叉特征与主轴倾角，输出 4 类工程裂缝类型。"""
        # 1. 网状/分支裂缝优先判定
        if branch_count >= 2 or (branch_count >= 1 and secondary_ratio >= 0.22 and length_px >= 60):
            return "网状/分支裂缝"

        # 2. 按与隧道纵轴夹角划分为纵向 / 斜向 / 横向（环向）
        if angle_deg < 30.0:
            return "纵向裂缝"
        if angle_deg <= 60.0:
            return "斜向裂缝"
        return "横向（环向）裂缝"

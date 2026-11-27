"""隧道衬砌图像预处理模块。

针对地铁隧道混凝土表面暗角多、照明不均匀、水渍与粗骨料纹理杂乱的特点，
提供可动态配置的非均匀光照校正、CLAHE 局部对比度增强与保边去噪流水线。
"""

from typing import Dict, Tuple

import cv2
import numpy as np

from .config import PreprocessConfig


class TunnelImagePreprocessor:
    """地铁隧道混凝土图像预处理器。"""

    def __init__(self, config: PreprocessConfig):
        self.config = config

    def process(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """执行预处理流水线并返回处理后的 BGR 图像及图像质量统计。"""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("输入图像为空，无法执行预处理。")

        out = image_bgr.copy()
        if out.ndim == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        elif out.shape[2] == 4:
            out = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)

        gray_before = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        mean_before = float(np.mean(gray_before))
        std_before = float(np.std(gray_before))

        # 1. 非均匀光照与暗角校正（基于 LAB 亮度通道的大尺度背景归一化）
        if self.config.enable_illum_correction:
            out = self._correct_illumination(out)

        # 2. CLAHE 自适应局部对比度增强（提升暗背景下的细微裂缝可见度）
        if self.config.enable_clahe:
            out = self._apply_clahe(out)

        # 3. 保边双边滤波去噪（抑制混凝土表面麻面噪点，同时保留裂缝边缘）
        if self.config.enable_denoise:
            out = self._apply_denoise(out)

        gray_after = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        stats = {
            "mean_brightness_before": round(mean_before, 2),
            "std_contrast_before": round(std_before, 2),
            "mean_brightness_after": round(float(np.mean(gray_after)), 2),
            "std_contrast_after": round(float(np.std(gray_after)), 2),
        }
        return out, stats

    @staticmethod
    def _correct_illumination(img_bgr: np.ndarray) -> np.ndarray:
        """利用大核高斯背景估计抑制隧道弧面暗角与局部反光。"""
        h, w = img_bgr.shape[:2]
        k = max(31, int(min(h, w) * 0.12) | 1)
        k = min(k, 151)

        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)

        l_float = l_ch.astype(np.float32) + 1.0
        bg = cv2.GaussianBlur(l_float, (k, k), 0)
        target_mean = float(np.clip(np.mean(l_float), 115.0, 155.0))

        # 温和归一化：70% 校正 + 30% 保留原始明暗层次，避免过度拉亮噪声
        l_norm = l_float * (target_mean / np.maximum(bg, 15.0))
        l_blend = 0.70 * l_norm + 0.30 * l_float
        l_out = np.clip(l_blend, 0, 255).astype(np.uint8)

        merged = cv2.merge([l_out, a_ch, b_ch])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def _apply_clahe(self, img_bgr: np.ndarray) -> np.ndarray:
        """在 LAB 亮度通道上执行 CLAHE，防止色彩失真。"""
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        grid = max(2, int(self.config.clahe_grid_size))
        clahe = cv2.createCLAHE(
            clipLimit=float(self.config.clahe_clip_limit),
            tileGridSize=(grid, grid),
        )
        l_eq = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    def _apply_denoise(self, img_bgr: np.ndarray) -> np.ndarray:
        """保边双边滤波。"""
        d = max(3, int(self.config.denoise_strength))
        sigma = float(d * 8)
        return cv2.bilateralFilter(img_bgr, d=d, sigmaColor=sigma, sigmaSpace=sigma)

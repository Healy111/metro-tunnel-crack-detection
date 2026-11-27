"""多阶段可视化对比图与高清标注图像生成模块。

采用 Matplotlib + 中文字体自适应加载，确保在 Windows、macOS、Linux（Streamlit Cloud）
环境下均可清晰渲染中文标题、裂缝编号、类型与等级标签。
"""

import io
from typing import List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from .config import GRADE_COLORS_BGR, GRADE_COLORS_HEX, GRADE_DEFINITIONS
from .detector import DetectedCrackRaw
from .evaluator import ImageAssessment


def configure_chinese_font() -> str:
    """自动检测并配置系统可用的中文字体（兼容 Windows、macOS 与 Streamlit Cloud Linux）。"""
    import glob
    import os

    # 在 Linux / Streamlit Cloud 环境中主动扫描并注册系统 CJK 字体文件
    if os.name != "nt":
        for pattern in (
            "/usr/share/fonts/truetype/wqy/*.ttc",
            "/usr/share/fonts/truetype/wqy/*.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK*.ttc",
            "/usr/share/fonts/noto-cjk/*.ttc",
        ):
            for fpath in glob.glob(pattern):
                try:
                    font_manager.fontManager.addfont(fpath)
                except Exception:
                    pass

    preferred = [
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Micro Hei",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "PingFang SC",
        "STHeiti",
        "Source Han Sans CN",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = "DejaVu Sans"
    for name in preferred:
        if name in available:
            chosen = name
            break

    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


class CrackVisualizer:
    """隧道裂缝检测多阶段可视化生成器。"""

    def __init__(self) -> None:
        self.font_name = configure_chinese_font()

    @staticmethod
    def _prepare_hd_canvas(image_bgr: np.ndarray, min_side: int = 1024) -> Tuple[np.ndarray, float]:
        """将低分辨率图像平滑超采至高清可视化画布（仅用于渲染展示，不影响量化测量精度）。"""
        h, w = image_bgr.shape[:2]
        long_side = max(h, w)
        if long_side >= min_side:
            return image_bgr.copy(), 1.0

        scale = float(min_side) / float(long_side)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        up = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        # 温和 USM 锐化，消除插值轻微发虚，保持混凝土纹理清晰
        blur = cv2.GaussianBlur(up, (0, 0), sigmaX=1.2)
        sharp = cv2.addWeighted(up, 1.25, blur, -0.25, 0)
        return sharp, scale

    @staticmethod
    def build_segmentation_overlay(
        image_bgr: np.ndarray,
        assessment: ImageAssessment,
        filtered_seams: Optional[List[DetectedCrackRaw]] = None,
        show_skeleton: bool = True,
        show_filtered_seams: bool = True,
        min_vis_side: int = 1024,
    ) -> Tuple[np.ndarray, float]:
        """在高清画布上叠加平滑抗锯齿掩膜、轮廓、骨架中心线与最宽点标记（返回 BGR 图像及缩放倍率）。"""
        canvas, scale = CrackVisualizer._prepare_hd_canvas(image_bgr, min_side=min_vis_side)
        uh, uw = canvas.shape[:2]
        overlay = canvas.copy()
        line_w = max(1, int(round(max(uh, uw) / 520.0)))

        # 若开启接缝抑制可视化，以虚淡青色轮廓标记被过滤掉的疑似管片拼装缝
        if show_filtered_seams and filtered_seams:
            for seam in filtered_seams:
                sm = cv2.resize(seam.mask, (uw, uh), interpolation=cv2.INTER_LINEAR)
                sm = ((sm > 127).astype(np.uint8)) * 255
                contours, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(canvas, contours, -1, (220, 200, 80), line_w, lineType=cv2.LINE_AA)

        scaled_masks: List[np.ndarray] = []
        for item in assessment.crack_assessments:
            color = GRADE_COLORS_BGR.get(item.final_grade, (42, 42, 201))
            if scale != 1.0:
                m_up = cv2.resize(item.metrics.mask, (uw, uh), interpolation=cv2.INTER_LINEAR)
                m_bin = ((m_up > 127).astype(np.uint8)) * 255
            else:
                m_bin = item.metrics.mask
            scaled_masks.append(m_bin)
            overlay[m_bin > 0] = color

        # 半透明掩膜融合
        canvas = cv2.addWeighted(overlay, 0.42, canvas, 0.58, 0)

        marker_r = max(6, int(round(max(uh, uw) / 90.0)))
        dot_r = max(2, int(round(marker_r * 0.4)))

        for item, m_bin in zip(assessment.crack_assessments, scaled_masks):
            color = GRADE_COLORS_BGR.get(item.final_grade, (42, 42, 201))
            # 平滑抗锯齿轮廓描边
            contours, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, color, line_w, lineType=cv2.LINE_AA)

            # 高清骨架中心线
            if show_skeleton:
                if scale != 1.0:
                    sk_up = cv2.resize(item.metrics.skeleton, (uw, uh), interpolation=cv2.INTER_LINEAR)
                    sk_bin = ((sk_up > 90).astype(np.uint8)) * 255
                else:
                    sk_bin = cv2.dilate(item.metrics.skeleton, np.ones((2, 2), dtype=np.uint8))
                canvas[sk_bin > 0] = (255, 255, 255)

            # 最宽点高清抗锯齿高亮标记
            wx = int(round(item.metrics.max_width_point[0] * scale))
            wy = int(round(item.metrics.max_width_point[1] * scale))
            cv2.circle(canvas, (wx, wy), marker_r, (0, 255, 255), max(2, line_w), lineType=cv2.LINE_AA)
            cv2.circle(canvas, (wx, wy), dot_r, (0, 0, 255), -1, lineType=cv2.LINE_AA)

        return canvas, scale

    def render_annotated_image_png(
        self,
        image_bgr: np.ndarray,
        assessment: ImageAssessment,
        filtered_seams: Optional[List[DetectedCrackRaw]] = None,
        dpi: int = 600,
    ) -> bytes:
        """生成 600 DPI 超高清中文编号、分类、宽长与等级角标标注结果图（PNG 字节流）。"""
        annotated_bgr, scale = self.build_segmentation_overlay(
            image_bgr, assessment, filtered_seams=filtered_seams, show_skeleton=True, min_vis_side=1024
        )
        uh, uw = annotated_bgr.shape[:2]
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        aspect = uw / max(uh, 1)
        fig_w = 6.8
        fig_h = max(4.8, min(7.8, fig_w / max(aspect, 0.55) + 0.75))
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
        ax.imshow(annotated_rgb, interpolation="bilinear")
        ax.axis("off")

        for item in assessment.crack_assessments:
            m = item.metrics
            x1, y1, x2, y2 = (v * scale for v in m.bbox)
            hex_color = GRADE_COLORS_HEX.get(item.final_grade, "#C92A2A")

            # 绘制外接检测框
            rect = mpatches.Rectangle(
                (x1, y1),
                max(x2 - x1, 1),
                max(y2 - y1, 1),
                linewidth=1.6,
                edgecolor=hex_color,
                facecolor="none",
                linestyle="--",
            )
            ax.add_patch(rect)

            label_text = (
                f"#{m.crack_id} {m.category} | {item.grade_code}\n"
                f"W:{m.max_width_mm:.2f}mm  L:{m.length_mm:.1f}mm"
            )
            pad_y = max(12.0, uh * 0.016)
            ty = max(pad_y, y1 - pad_y * 0.5)
            tx = min(max(4.0, x1), max(4.0, uw * 0.58))
            ax.text(
                tx,
                ty,
                label_text,
                color="white",
                fontsize=9.6,
                fontweight="bold",
                va="bottom" if y1 > uh * 0.14 else "top",
                ha="left",
                bbox=dict(
                    boxstyle="round,pad=0.28",
                    facecolor=hex_color,
                    edgecolor="white",
                    linewidth=0.8,
                    alpha=0.92,
                ),
            )

        title = (
            f"地铁隧道裂缝量化与分级标注  |  "
            f"检出 {assessment.crack_count} 条  |  "
            f"{assessment.overall_grade_code}（{assessment.overall_grade_name}）"
        )
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8, color="#0F172A")

        # 底部等级图例
        handles = [
            mpatches.Patch(color=GRADE_COLORS_HEX[g], label=GRADE_DEFINITIONS[g]["short"])
            for g in (1, 2, 3, 4)
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=4,
            frameon=False,
            fontsize=9.2,
            bbox_to_anchor=(0.5, 0.01),
        )
        fig.tight_layout(rect=[0, 0.05, 1, 0.98])

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white", pil_kwargs={"compress_level": 1})
        plt.close(fig)
        return buf.getvalue()

    def build_four_stage_panels(
        self,
        orig_bgr: np.ndarray,
        prep_bgr: np.ndarray,
        combined_mask: np.ndarray,
        assessment: ImageAssessment,
        filtered_seams: Optional[List[DetectedCrackRaw]] = None,
        min_vis_side: int = 1024,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """生成四阶段独立高清 RGB 图像面板，供网页原生网格无损清晰展示与组合导出共用。"""
        orig_hd, scale = self._prepare_hd_canvas(orig_bgr, min_side=min_vis_side)
        prep_hd, _ = self._prepare_hd_canvas(prep_bgr, min_side=min_vis_side)
        uh, uw = orig_hd.shape[:2]

        orig_rgb = cv2.cvtColor(orig_hd, cv2.COLOR_BGR2RGB)
        prep_rgb = cv2.cvtColor(prep_hd, cv2.COLOR_BGR2RGB)

        seg_canvas = prep_hd.copy()
        seg_overlay = prep_hd.copy()
        if scale != 1.0:
            cm_up = cv2.resize(combined_mask, (uw, uh), interpolation=cv2.INTER_LINEAR)
            cm_bin = ((cm_up > 127).astype(np.uint8)) * 255
        else:
            cm_bin = combined_mask
        seg_overlay[cm_bin > 0] = (0, 120, 255)
        seg_canvas = cv2.addWeighted(seg_overlay, 0.52, seg_canvas, 0.48, 0)
        if filtered_seams:
            line_w = max(1, int(round(max(uh, uw) / 520.0)))
            for seam in filtered_seams:
                sm = cv2.resize(seam.mask, (uw, uh), interpolation=cv2.INTER_LINEAR)
                sm = ((sm > 127).astype(np.uint8)) * 255
                cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(seg_canvas, cnts, -1, (220, 210, 60), line_w, lineType=cv2.LINE_AA)
        seg_rgb = cv2.cvtColor(seg_canvas, cv2.COLOR_BGR2RGB)

        quant_bgr, _ = self.build_segmentation_overlay(
            orig_bgr, assessment, filtered_seams=filtered_seams, show_skeleton=True, min_vis_side=min_vis_side
        )
        quant_rgb = cv2.cvtColor(quant_bgr, cv2.COLOR_BGR2RGB)
        return orig_rgb, prep_rgb, seg_rgb, quant_rgb, scale

    def render_four_stage_comparison_png(
        self,
        orig_bgr: np.ndarray,
        prep_bgr: np.ndarray,
        combined_mask: np.ndarray,
        assessment: ImageAssessment,
        filtered_seams: Optional[List[DetectedCrackRaw]] = None,
        dpi: int = 600,
    ) -> bytes:
        """生成 600 DPI 四阶段处理结果超高清可视化对比图（原图 / 预处理 / 分割掩膜 / 骨架量化分级标注）。"""
        orig_rgb, prep_rgb, seg_rgb, quant_rgb, scale = self.build_four_stage_panels(
            orig_bgr, prep_bgr, combined_mask, assessment, filtered_seams=filtered_seams, min_vis_side=1024
        )
        uh, uw = orig_rgb.shape[:2]

        fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.6), dpi=dpi)
        panels = [
            (axes[0, 0], orig_rgb, "(a) 原始隧道衬砌图像"),
            (axes[0, 1], prep_rgb, "(b) 光照均衡与对比度增强"),
            (axes[1, 0], seg_rgb, f"(c) YOLO-seg 实例分割（{assessment.crack_count} 条）"),
            (axes[1, 1], quant_rgb, f"(d) 骨架量化与分级（{assessment.overall_grade_code}）"),
        ]

        for ax, img_rgb, sub_title in panels:
            ax.imshow(img_rgb, interpolation="bilinear")
            ax.set_title(sub_title, fontsize=11.0, fontweight="bold", pad=5, color="#0F172A")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CBD5E1")
                spine.set_linewidth(0.9)

        # 在第 (d) 子图上绘制清晰编号与宽长标签
        ax_d = axes[1, 1]
        for item in assessment.crack_assessments:
            m = item.metrics
            x1, y1, x2, y2 = (v * scale for v in m.bbox)
            hex_color = GRADE_COLORS_HEX.get(item.final_grade, "#C92A2A")
            rect = mpatches.Rectangle(
                (x1, y1),
                max(x2 - x1, 1),
                max(y2 - y1, 1),
                linewidth=1.4,
                edgecolor=hex_color,
                facecolor="none",
                linestyle="--",
            )
            ax_d.add_patch(rect)
            tag = f"#{m.crack_id} {m.category[:2]}·{item.grade_code} ({m.max_width_mm:.2f}mm)"
            ax_d.text(
                min(max(4.0, x1), max(4.0, uw * 0.52)),
                max(14.0, y1 - uh * 0.012),
                tag,
                color="white",
                fontsize=8.6,
                fontweight="bold",
                va="bottom" if y1 > uh * 0.11 else "top",
                bbox=dict(boxstyle="round,pad=0.24", facecolor=hex_color, alpha=0.92, edgecolor="none"),
            )

        fig.suptitle(
            f"地铁隧道裂缝四阶段对比  |  最大宽度：{assessment.max_width_mm:.3f} mm  |  "
            f"累计长度：{assessment.total_length_mm:.1f} mm  |  健康指数：{assessment.health_score:.1f}",
            fontsize=11.8,
            fontweight="bold",
            color="#0F172A",
            y=0.985,
        )

        handles = [
            mpatches.Patch(color=GRADE_COLORS_HEX[g], label=GRADE_DEFINITIONS[g]["short"])
            for g in (1, 2, 3, 4)
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=4,
            frameon=False,
            fontsize=9.5,
            bbox_to_anchor=(0.5, 0.01),
        )
        fig.tight_layout(rect=[0, 0.04, 1, 0.95], h_pad=0.9, w_pad=0.6)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white", pil_kwargs={"compress_level": 1})
        plt.close(fig)
        return buf.getvalue()

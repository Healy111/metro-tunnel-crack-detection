"""地铁隧道混凝土裂缝识别与量化检测系统（Streamlit Web 界面）。"""

import base64
import io
import zipfile
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core import (
    CrackQuantifier,
    CrackVisualizer,
    DetectionConfig,
    EngineeringInfo,
    GRADE_COLORS_HEX,
    GRADE_DEFINITIONS,
    PreprocessConfig,
    QuantConfig,
    ReportGenerator,
    TunnelCrackDetector,
    TunnelCrackEvaluator,
    TunnelImagePreprocessor,
)
from core.config import CRACK_CATEGORY_DESC

APP_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = APP_DIR / "sample_images"
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

DEFAULT_PARAMS: Dict[str, object] = {
    "enable_preprocess": True,
    "conf_threshold": 0.25,
    "mm_per_pixel": 0.15,
    "tunnel_axis": "horizontal",
}

SAMPLE_LABELS: Dict[str, str] = {
    "01_tunnel_real_crack_A.jpg": "样例 1 · 隧道衬砌单条裂缝 A",
    "02_tunnel_real_crack_B.jpg": "样例 2 · 隧道衬砌较宽裂缝 B",
    "03_crack_with_ring_seam.jpg": "样例 3 · 裂缝与管片环缝共存",
    "04_crack_with_longitudinal_seam.jpg": "样例 4 · 裂缝与管片纵缝共存",
    "05_multi_segment_512_cracks_and_seams.jpg": "样例 5 · 多管片拼接综合场景",
    "06_pure_lining_seam_negative_control.jpg": "样例 6 · 纯管片拼装缝对照（无裂缝）",
}


st.set_page_config(
    page_title="地铁隧道裂缝检测系统",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* 全局字体与紧凑留白 */
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
            color: #0F172A;
        }
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1220px;
        }
        /* 隐藏默认顶部装饰条与页脚 */
        #MainMenu, footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background: rgba(247, 249, 252, 0.85);
            backdrop-filter: blur(8px);
        }

        /* 侧边栏精修 */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.4rem !important;
        }
        .sidebar-brand {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: 0.2px;
            margin-bottom: 0.2rem;
        }
        .sidebar-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-bottom: 1.0rem;
        }
        .sidebar-label {
            font-size: 0.76rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin: 0.9rem 0 0.45rem 0;
        }

        /* 顶部极简标题栏 */
        .page-header {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            padding-bottom: 0.85rem;
            margin-bottom: 1.1rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .page-title {
            font-size: 1.42rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.01em;
            margin: 0;
        }
        .page-badge {
            font-size: 0.76rem;
            font-weight: 600;
            color: #1D4E89;
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
        }

        /* 白底卡片容器 */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border-color: #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        /* 图像信息胶囊 */
        .meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.25rem 0 0.9rem 0;
        }
        .meta-chip {
            font-size: 0.8rem;
            color: #334155;
            background: #F1F5F9;
            border-radius: 6px;
            padding: 0.24rem 0.6rem;
        }

        /* 评定状态条 */
        .status-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid var(--grade-color);
            border-radius: 12px;
            padding: 1.05rem 1.25rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        .status-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.6rem;
            margin-bottom: 0.55rem;
        }
        .grade-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: var(--grade-color);
            color: #FFFFFF;
            font-size: 0.9rem;
            font-weight: 700;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
        }
        .score-text {
            font-size: 0.88rem;
            color: #475569;
        }
        .score-text strong {
            font-size: 1.15rem;
            color: #0F172A;
        }
        .status-advice {
            font-size: 0.87rem;
            line-height: 1.6;
            color: #334155;
            margin: 0;
        }

        /* 自定义 KPI 指标网格（避免受浏览器翻译插件影响导致数值错位） */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin-bottom: 0.6rem;
        }
        @media (max-width: 768px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.78rem 1.0rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .kpi-label {
            font-size: 0.78rem;
            color: #64748B;
            margin-bottom: 0.28rem;
        }
        .kpi-value {
            font-size: 1.32rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.25;
        }
        .kpi-unit {
            font-size: 0.85rem;
            font-weight: 500;
            color: #475569;
            margin-left: 0.2rem;
        }

        /* 按钮圆角与质感（确保主按钮在可用与禁用态下文字均为清晰白色） */
        .stButton > button, .stDownloadButton > button {
            border-radius: 8px !important;
            font-weight: 500 !important;
            transition: all 0.15s ease;
        }
        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"],
        button[data-testid="stBaseButton-primary"] {
            background-color: #1D4E89 !important;
            border-color: #1D4E89 !important;
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"] *,
        .stDownloadButton > button[kind="primary"] *,
        button[data-testid="stBaseButton-primary"] * {
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover:not(:disabled),
        .stDownloadButton > button[kind="primary"]:hover:not(:disabled),
        button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
            background-color: #163C6B !important;
            border-color: #163C6B !important;
        }
        .stButton > button[kind="primary"]:disabled,
        button[data-testid="stBaseButton-primary"]:disabled {
            background-color: #8DA9C4 !important;
            border-color: #8DA9C4 !important;
            color: #FFFFFF !important;
            opacity: 0.92 !important;
            cursor: not-allowed !important;
        }
        .stButton > button[kind="primary"]:disabled *,
        button[data-testid="stBaseButton-primary"]:disabled * {
            color: #FFFFFF !important;
        }

        /* 标签页样式 */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0.45rem 0.95rem;
            font-size: 0.88rem;
            font-weight: 500;
            color: #475569;
        }
        .stTabs [aria-selected="true"] {
            color: #1D4E89 !important;
            font-weight: 600 !important;
        }

        /* 折叠框简洁化 */
        div[data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
        }

        /* 小节标题 */
        .sec-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: #1E293B;
            margin: 1.0rem 0 0.55rem 0;
        }

        /* 纯 CSS 2×2 四阶段卡片网格与高清标注居中卡片（彻底避免嵌套 st.columns 图片塌缩） */
        .stage-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.9rem;
            max-width: 700px;
            margin: 0.35rem auto 0 auto;
        }
        @media (max-width: 680px) {
            .stage-grid { grid-template-columns: 1fr; }
        }
        .stage-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.65rem 0.75rem 0.75rem 0.75rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .stage-title {
            font-size: 0.84rem;
            font-weight: 600;
            color: #1E293B;
            text-align: center;
            margin-bottom: 0.45rem;
        }
        .stage-card img {
            width: 100%;
            height: auto;
            max-height: 290px;
            object-fit: contain;
            display: block;
            margin: 0 auto;
            border-radius: 6px;
        }
        .annot-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem;
            max-width: 560px;
            margin: 0.35rem auto 0 auto;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .annot-card img {
            width: 100%;
            height: auto;
            max-height: 540px;
            object-fit: contain;
            display: block;
            margin: 0 auto;
            border-radius: 6px;
        }
        .legend-bar {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 1.1rem;
            margin-top: 0.55rem;
            font-size: 0.8rem;
            color: #475569;
        }
        .legend-item {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
        }
        .legend-dot {
            width: 10px;
            height: 10px;
            border-radius: 3px;
            display: inline-block;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    if "mode" not in st.session_state:
        st.session_state.mode = "单图检测"
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "single_result" not in st.session_state:
        st.session_state.single_result = None
    if "selected_sample" not in st.session_state:
        st.session_state.selected_sample = "手动上传"
    if "batch_result" not in st.session_state:
        st.session_state.batch_result = None

    for k, v in DEFAULT_PARAMS.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_parameters() -> None:
    for k, v in DEFAULT_PARAMS.items():
        st.session_state[k] = v


def clear_single_data() -> None:
    st.session_state.single_result = None
    st.session_state.selected_sample = "手动上传"
    st.session_state.uploader_key += 1


@st.cache_resource(show_spinner="正在加载检测模型...")
def load_detector() -> TunnelCrackDetector:
    return TunnelCrackDetector()


def load_visualizer() -> CrackVisualizer:
    import importlib
    import core.visualizer as vis_mod

    if not hasattr(vis_mod.CrackVisualizer, "build_four_stage_panels"):
        importlib.reload(vis_mod)
    return vis_mod.CrackVisualizer()


def decode_image_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def rgb_to_data_uri(img_rgb: np.ndarray) -> str:
    """将 RGB 数组无损编码为 Base64 PNG Data URI，供纯 CSS 网格直接稳定渲染。"""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def png_bytes_to_data_uri(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def list_sample_files() -> List[Path]:
    if not SAMPLE_DIR.exists():
        return []
    return sorted([p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() in SUPPORTED_EXTS])


def run_single_pipeline(
    image_bgr: np.ndarray,
    image_name: str,
    eng_info: EngineeringInfo,
    prep_cfg: PreprocessConfig,
    det_cfg: DetectionConfig,
    quant_cfg: QuantConfig,
    include_plots: bool = True,
    plot_dpi: int = 600,
) -> Dict[str, object]:
    """执行单张图像的预处理、分割、量化分类、规范评级与可视化流水线。"""
    detector = load_detector()
    visualizer = load_visualizer()

    prep_bgr, prep_stats = TunnelImagePreprocessor(prep_cfg).process(image_bgr)
    valid_raw, filtered_seams, combined_mask = detector.detect(prep_bgr, det_cfg)

    quantifier = CrackQuantifier(quant_cfg)
    metrics_list = []
    for idx, raw in enumerate(valid_raw, start=1):
        try:
            metrics_list.append(quantifier.quantify_single(idx, raw.mask, raw.confidence))
        except ValueError:
            continue

    assessment = TunnelCrackEvaluator(structure_type=eng_info.structure_type).evaluate_image(
        metrics_list=metrics_list,
        filtered_seam_count=len(filtered_seams),
    )

    df = ReportGenerator.build_crack_dataframe(assessment, image_name=image_name)
    comparison_png = None
    annotated_png = None
    stage_panels = None
    if include_plots:
        stage_panels = visualizer.build_four_stage_panels(
            orig_bgr=image_bgr,
            prep_bgr=prep_bgr,
            combined_mask=combined_mask,
            assessment=assessment,
            filtered_seams=filtered_seams,
            min_vis_side=768,
        )[:4]
        comparison_png = visualizer.render_four_stage_comparison_png(
            orig_bgr=image_bgr,
            prep_bgr=prep_bgr,
            combined_mask=combined_mask,
            assessment=assessment,
            filtered_seams=filtered_seams,
            dpi=plot_dpi,
        )
        annotated_png = visualizer.render_annotated_image_png(
            image_bgr=image_bgr,
            assessment=assessment,
            filtered_seams=filtered_seams,
            dpi=plot_dpi,
        )

    return {
        "image_name": image_name,
        "orig_bgr": image_bgr,
        "prep_bgr": prep_bgr,
        "prep_stats": prep_stats,
        "filtered_seams": filtered_seams,
        "combined_mask": combined_mask,
        "assessment": assessment,
        "df": df,
        "stage_panels": stage_panels,
        "comparison_png": comparison_png,
        "annotated_png": annotated_png,
        "eng_info": eng_info,
        "prep_cfg": prep_cfg,
        "det_cfg": det_cfg,
        "quant_cfg": quant_cfg,
    }


def render_sidebar() -> Tuple[PreprocessConfig, DetectionConfig, QuantConfig]:
    """渲染极简、低门槛侧边栏。"""
    with st.sidebar:
        st.markdown('<div class="sidebar-brand">地铁隧道裂缝检测</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-sub">YOLO-seg · 量化分类 · 状态评定</div>', unsafe_allow_html=True)

        st.markdown('<div class="sidebar-label">工作模式</div>', unsafe_allow_html=True)
        mode = st.radio(
            "工作模式",
            options=["单图检测", "批量检测"],
            index=0 if st.session_state.mode == "单图检测" else 1,
            horizontal=True,
            label_visibility="collapsed",
        )
        st.session_state.mode = mode

        st.markdown('<div class="sidebar-label">检测参数</div>', unsafe_allow_html=True)
        enable_preprocess = st.toggle(
            "图像增强",
            key="enable_preprocess",
            help="自动校正隧道暗角并增强低对比度裂缝",
        )
        conf_threshold = st.slider(
            "置信度阈值",
            min_value=0.10,
            max_value=0.80,
            step=0.05,
            key="conf_threshold",
        )
        mm_per_pixel = st.number_input(
            "像素比例尺 (mm/px)",
            min_value=0.010,
            max_value=5.000,
            step=0.010,
            format="%.3f",
            key="mm_per_pixel",
        )
        axis_label = st.radio(
            "隧道纵轴方向",
            options=["horizontal", "vertical"],
            format_func=lambda x: "水平" if x == "horizontal" else "竖直",
            horizontal=True,
            key="tunnel_axis",
        )

        st.button("重置参数", on_click=reset_parameters, width="stretch")

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        with st.expander("使用说明"):
            st.markdown(
                "1. 上传隧道图像或选用内置样例\n"
                "2. 点击 **开始检测** 自动识别与评定\n"
                "3. 导出标注图、明细表或 Word 报告"
            )
        with st.expander("评定规范"):
            rows = [
                {"等级": GRADE_DEFINITIONS[g]["code"], "判定条件": GRADE_DEFINITIONS[g]["criteria"]}
                for g in (1, 2, 3, 4)
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        try:
            load_detector()
        except Exception as exc:
            st.error(f"模型加载失败：{exc}")

    return (
        PreprocessConfig(
            enable_illum_correction=bool(enable_preprocess),
            enable_clahe=bool(enable_preprocess),
            enable_denoise=bool(enable_preprocess),
        ),
        DetectionConfig(conf_threshold=float(conf_threshold)),
        QuantConfig(mm_per_pixel=float(mm_per_pixel), tunnel_axis=str(axis_label)),
    )


def render_engineering_form(prefix: str = "single") -> EngineeringInfo:
    """默认折叠的工程信息录入栏，保持主界面清爽。"""
    with st.expander("工程信息（选填，自动写入 Word 报告）", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        project_name = c1.text_input("线路 / 工程名称", value="地铁1号线区间隧道巡检", key=f"{prefix}_proj")
        section_name = c2.text_input("区间名称", value="XX站—YY站上行区间", key=f"{prefix}_sec")
        structure_type = c3.selectbox(
            "衬砌结构形式",
            options=["盾构管片衬砌", "矿山法二次衬砌", "明挖矩形衬砌"],
            key=f"{prefix}_struct",
        )
        ring_or_mileage = c4.text_input("里程 / 环号", value="K12+350 / 第428环", key=f"{prefix}_ring")

        c5, c6, c7, c8 = st.columns(4)
        location_part = c5.selectbox(
            "检测部位",
            options=["拱腰", "拱顶", "左边墙", "右边墙", "拱脚", "仰拱"],
            key=f"{prefix}_part",
        )
        inspector = c6.text_input("检测人员", value="巡检工程师", key=f"{prefix}_insp")
        inspection_date = c7.date_input("检测日期", value=date.today(), key=f"{prefix}_date")
        remarks = c8.text_input("备注", value="", key=f"{prefix}_rem")

    return EngineeringInfo(
        project_name=project_name,
        section_name=section_name,
        structure_type=structure_type,
        ring_or_mileage=ring_or_mileage,
        location_part=location_part,
        inspector=inspector,
        inspection_date=inspection_date.isoformat(),
        remarks=remarks,
    )


def render_single_mode(
    prep_cfg: PreprocessConfig,
    det_cfg: DetectionConfig,
    quant_cfg: QuantConfig,
) -> None:
    """单图精细检测视图。"""
    eng_info = render_engineering_form(prefix="single")

    # 图像导入卡片
    with st.container(border=True):
        col_up, col_sample = st.columns([2.2, 1.2])
        uploaded = col_up.file_uploader(
            "上传隧道衬砌图像",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
            key=f"single_uploader_{st.session_state.uploader_key}",
            label_visibility="collapsed",
        )

        sample_files = list_sample_files()
        sample_options = ["手动上传"] + [p.name for p in sample_files]
        sample_choice = col_sample.selectbox(
            "内置样例",
            options=sample_options,
            format_func=lambda x: SAMPLE_LABELS.get(x, x),
            key="selected_sample",
            label_visibility="collapsed",
        )

        image_bgr: Optional[np.ndarray] = None
        image_name = ""
        raw_size_kb = 0.0

        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            image_bgr = decode_image_bytes(raw_bytes)
            image_name = uploaded.name
            raw_size_kb = len(raw_bytes) / 1024.0
        elif sample_choice != "手动上传":
            sample_path = SAMPLE_DIR / sample_choice
            if sample_path.exists():
                raw_bytes = sample_path.read_bytes()
                image_bgr = decode_image_bytes(raw_bytes)
                image_name = sample_path.name
                raw_size_kb = len(raw_bytes) / 1024.0

        if image_bgr is not None:
            # 切换了新图像时自动清除上一张图的旧检测结果，防止图与结果错配
            prev_res = st.session_state.single_result
            if prev_res is not None and prev_res.get("image_name") != image_name:
                st.session_state.single_result = None

            h, w = image_bgr.shape[:2]
            prev_l, prev_r = st.columns([0.75, 1.75], vertical_alignment="center")
            with prev_l:
                st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), width=230)
            with prev_r:
                st.markdown(f"**{image_name}**")
                st.markdown(
                    f'<div class="meta-row">'
                    f'<span class="meta-chip">{w} × {h} px</span>'
                    f'<span class="meta-chip">{raw_size_kb:.1f} KB</span>'
                    f'<span class="meta-chip">视场 {w * quant_cfg.mm_per_pixel:.0f} × {h * quant_cfg.mm_per_pixel:.0f} mm</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                b1, b2 = st.columns([1.6, 1.0])
                run_clicked = b1.button("开始检测", type="primary", width="stretch")
                b2.button("清空", on_click=clear_single_data, width="stretch")

                if run_clicked:
                    with st.spinner("检测与评定中..."):
                        st.session_state.single_result = run_single_pipeline(
                            image_bgr=image_bgr,
                            image_name=image_name,
                            eng_info=eng_info,
                            prep_cfg=prep_cfg,
                            det_cfg=det_cfg,
                            quant_cfg=quant_cfg,
                            include_plots=True,
                        )

    # 检测结果区
    res = st.session_state.single_result
    if res is None:
        return

    assessment = res["assessment"]
    df: pd.DataFrame = res["df"]
    grade_color = GRADE_COLORS_HEX.get(assessment.overall_grade, "#1D4E89")

    # 综合评定卡片
    st.markdown(
        f"""
        <div class="status-card notranslate" translate="no" style="--grade-color: {grade_color};">
            <div class="status-top">
                <span class="grade-pill">{assessment.overall_grade_code} · {assessment.overall_grade_name}</span>
                <span class="score-text">健康指数 <strong>{assessment.health_score:.1f}</strong> / 100</span>
            </div>
            <p class="status-advice">{assessment.maintenance_advice}</p>
        </div>
        <div class="kpi-grid notranslate" translate="no">
            <div class="kpi-card">
                <div class="kpi-label">裂缝条数</div>
                <div class="kpi-value">{assessment.crack_count}<span class="kpi-unit">条</span></div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">最大宽度</div>
                <div class="kpi-value">{assessment.max_width_mm:.3f}<span class="kpi-unit">mm</span></div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">最大长度</div>
                <div class="kpi-value">{assessment.max_length_mm:.1f}<span class="kpi-unit">mm</span></div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">累计总长</div>
                <div class="kpi-value">{assessment.total_length_mm:.1f}<span class="kpi-unit">mm</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 可视化与明细区
    st.markdown('<div class="sec-title">检测结果</div>', unsafe_allow_html=True)
    tab_comp, tab_annot, tab_table, tab_stat = st.tabs(["阶段对比图", "裂缝标注图", "量化明细表", "分布统计"])

    with tab_comp:
        panels = res.get("stage_panels")
        if panels:
            orig_rgb, prep_rgb, seg_rgb, quant_rgb = panels
            cards = [
                ("(a) 原始隧道衬砌图像", rgb_to_data_uri(orig_rgb)),
                ("(b) 图像增强预处理", rgb_to_data_uri(prep_rgb)),
                (f"(c) YOLO-seg 实例分割（{assessment.crack_count} 条）", rgb_to_data_uri(seg_rgb)),
                (f"(d) 骨架量化与分级（{assessment.overall_grade_code}）", rgb_to_data_uri(quant_rgb)),
            ]
            cards_html = "".join(
                f'<div class="stage-card"><div class="stage-title">{title}</div><img src="{uri}" alt="{title}" /></div>'
                for title, uri in cards
            )
            legend_html = "".join(
                f'<span class="legend-item"><span class="legend-dot" style="background:{GRADE_COLORS_HEX[g]}"></span>{GRADE_DEFINITIONS[g]["short"]}</span>'
                for g in (1, 2, 3, 4)
            )
            st.markdown(
                f'<div class="stage-grid notranslate" translate="no">{cards_html}</div>'
                f'<div class="legend-bar notranslate" translate="no">{legend_html}</div>',
                unsafe_allow_html=True,
            )
        else:
            uri = png_bytes_to_data_uri(res["comparison_png"])
            st.markdown(f'<div class="annot-card"><img src="{uri}" alt="四阶段对比图" /></div>', unsafe_allow_html=True)
    with tab_annot:
        annot_uri = png_bytes_to_data_uri(res["annotated_png"])
        st.markdown(f'<div class="annot-card"><img src="{annot_uri}" alt="高清标注图" /></div>', unsafe_allow_html=True)
    with tab_table:
        if df.empty:
            st.success("未检出有效混凝土裂缝。")
        else:
            display_cols = ["裂缝编号", "裂缝类型", "与纵轴夹角(°)", "实际长度(mm)", "最大宽度(mm)", "平均宽度(mm)", "状态等级", "评定依据"]
            st.dataframe(df[display_cols], width="stretch", hide_index=True)
    with tab_stat:
        c_l, c_r = st.columns(2)
        with c_l:
            st.caption("裂缝类型分布")
            cat_df = pd.DataFrame(
                {"类型": list(assessment.category_counts.keys()), "条数": list(assessment.category_counts.values())}
            ).set_index("类型")
            st.bar_chart(cat_df, color="#1D4E89")
        with c_r:
            st.caption("状态等级分布")
            grd_df = pd.DataFrame(
                {"等级": list(assessment.grade_counts.keys()), "条数": list(assessment.grade_counts.values())}
            ).set_index("等级")
            st.bar_chart(grd_df, color="#2B6CB0")

    # 导出栏
    st.markdown('<div class="sec-title">导出成果</div>', unsafe_allow_html=True)
    stem = Path(res["image_name"]).stem
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    reporter = ReportGenerator()
    csv_bytes = reporter.dataframe_to_csv_bytes(df)
    word_bytes = reporter.generate_single_word_report(
        image_name=res["image_name"],
        eng_info=res["eng_info"],
        prep_cfg=res["prep_cfg"],
        det_cfg=res["det_cfg"],
        quant_cfg=res["quant_cfg"],
        assessment=assessment,
        comparison_png=res["comparison_png"],
        annotated_png=res["annotated_png"],
    )

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        "Word 检测报告",
        data=word_bytes,
        file_name=f"隧道裂缝检测报告_{stem}_{ts}.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        width="stretch",
    )
    d2.download_button(
        "裂缝量化明细 CSV",
        data=csv_bytes,
        file_name=f"裂缝量化明细_{stem}_{ts}.csv",
        mime="text/csv",
        width="stretch",
    )
    d3.download_button(
        "阶段对比图",
        data=res["comparison_png"],
        file_name=f"阶段对比图_{stem}_{ts}.png",
        mime="image/png",
        width="stretch",
    )
    d4.download_button(
        "裂缝标注图",
        data=res["annotated_png"],
        file_name=f"裂缝标注图_{stem}_{ts}.png",
        mime="image/png",
        width="stretch",
    )


def render_batch_mode(
    prep_cfg: PreprocessConfig,
    det_cfg: DetectionConfig,
    quant_cfg: QuantConfig,
) -> None:
    """批量巡检处理视图。"""
    eng_info = render_engineering_form(prefix="batch")

    with st.container(border=True):
        upload_method = st.radio(
            "导入方式",
            options=["多图上传", "ZIP 压缩包", "内置样例集 (6 张)"],
            horizontal=True,
            label_visibility="collapsed",
        )

        batch_items: List[Tuple[str, bytes]] = []
        if upload_method == "多图上传":
            files = st.file_uploader(
                "选择多张图像",
                type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
                accept_multiple_files=True,
                key="batch_multi_files",
                label_visibility="collapsed",
            )
            if files:
                batch_items = [(f.name, f.getvalue()) for f in files]
        elif upload_method == "ZIP 压缩包":
            zip_file = st.file_uploader(
                "选择 ZIP 压缩包",
                type=["zip"],
                key="batch_zip_file",
                label_visibility="collapsed",
            )
            if zip_file is not None:
                with zipfile.ZipFile(io.BytesIO(zip_file.getvalue())) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        fname = Path(info.filename).name
                        if fname.startswith((".", "__")):
                            continue
                        if Path(fname).suffix.lower() in SUPPORTED_EXTS:
                            batch_items.append((fname, zf.read(info)))
        else:
            batch_items = [(p.name, p.read_bytes()) for p in list_sample_files()]

        oc1, oc2, oc3, oc4 = st.columns(4)
        opt_csv = oc1.checkbox("裂缝量化明细 CSV", value=True)
        opt_word = oc2.checkbox("汇总 Word 报告", value=True)
        opt_annot = oc3.checkbox("裂缝标注图", value=True)
        opt_comp = oc4.checkbox("阶段对比图", value=False)

        b1, b2 = st.columns([2.2, 1.0])
        btn_label = f"开始批量检测（{len(batch_items)} 张）" if batch_items else "开始批量检测"
        start_batch = b1.button(btn_label, type="primary", width="stretch", disabled=not batch_items)
        if b2.button("清空结果", width="stretch"):
            st.session_state.batch_result = None

    if start_batch and batch_items:
        progress = st.progress(0, text="准备检测...")
        summary_rows = []
        detail_frames = []
        zip_buf = io.BytesIO()
        reporter = ReportGenerator()

        with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zout:
            for idx, (fname, fbytes) in enumerate(batch_items, start=1):
                progress.progress(idx / len(batch_items), text=f"处理中 ({idx}/{len(batch_items)}) · {fname}")
                img_bgr = decode_image_bytes(fbytes)
                if img_bgr is None:
                    continue

                res = run_single_pipeline(
                    image_bgr=img_bgr,
                    image_name=fname,
                    eng_info=eng_info,
                    prep_cfg=prep_cfg,
                    det_cfg=det_cfg,
                    quant_cfg=quant_cfg,
                    include_plots=(opt_annot or opt_comp),
                    plot_dpi=300,
                )
                ass = res["assessment"]
                summary_rows.append(
                    {
                        "图像文件名": fname,
                        "检出裂缝数": ass.crack_count,
                        "最大宽度(mm)": ass.max_width_mm,
                        "最大长度(mm)": ass.max_length_mm,
                        "累计长度(mm)": ass.total_length_mm,
                        "综合状态等级": ass.overall_grade_code,
                        "表观健康指数": ass.health_score,
                    }
                )
                if not res["df"].empty:
                    detail_frames.append(res["df"])

                stem = Path(fname).stem
                if opt_annot and res["annotated_png"]:
                    zout.writestr(f"annotated_images/{stem}_annotated.png", res["annotated_png"])
                if opt_comp and res["comparison_png"]:
                    zout.writestr(f"comparison_charts/{stem}_four_stage.png", res["comparison_png"])

            summary_df = pd.DataFrame(summary_rows)
            detail_df = (
                pd.concat(detail_frames, ignore_index=True)
                if detail_frames
                else ReportGenerator.build_crack_dataframe(TunnelCrackEvaluator().evaluate_image([]), "")
            )

            if opt_csv:
                zout.writestr("01_批量图像评定汇总表.csv", reporter.dataframe_to_csv_bytes(summary_df))
                zout.writestr("02_全部裂缝逐条量化明细表.csv", reporter.dataframe_to_csv_bytes(detail_df))
            if opt_word:
                zout.writestr(
                    "00_地铁隧道批量巡检汇总报告.docx",
                    reporter.generate_batch_summary_word_report(eng_info, summary_df, detail_df),
                )

        progress.empty()
        st.session_state.batch_result = {
            "summary_df": summary_df,
            "detail_df": detail_df,
            "zip_bytes": zip_buf.getvalue(),
        }

    bres = st.session_state.batch_result
    if bres is None:
        return

    sdf: pd.DataFrame = bres["summary_df"]
    ddf: pd.DataFrame = bres["detail_df"]

    total_imgs = len(sdf)
    total_cracks = int(sdf["检出裂缝数"].sum()) if not sdf.empty else 0
    max_w = float(sdf["最大宽度(mm)"].max()) if not sdf.empty else 0.0
    avg_score = float(sdf["表观健康指数"].mean()) if not sdf.empty else 100.0

    st.markdown(
        f"""
        <div class="kpi-grid notranslate" translate="no">
            <div class="kpi-card">
                <div class="kpi-label">图像总数</div>
                <div class="kpi-value">{total_imgs}<span class="kpi-unit">张</span></div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">检出裂缝</div>
                <div class="kpi-value">{total_cracks}<span class="kpi-unit">条</span></div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">最大宽度</div>
                <div class="kpi-value">{max_w:.3f}<span class="kpi-unit">mm</span></div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">平均健康分</div>
                <div class="kpi-value">{avg_score:.1f}<span class="kpi-unit">分</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sec-title">批量结果汇总</div>', unsafe_allow_html=True)
    t_sum, t_det = st.tabs(["逐图汇总", f"裂缝明细 ({len(ddf)})"])
    with t_sum:
        st.dataframe(sdf, width="stretch", hide_index=True)
    with t_det:
        if ddf.empty:
            st.success("本批次未检出有效混凝土裂缝。")
        else:
            st.dataframe(ddf, width="stretch", hide_index=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.download_button(
        "下载批量检测结果 (ZIP)",
        data=bres["zip_bytes"],
        file_name=f"地铁隧道裂缝批量检测结果_{ts}.zip",
        mime="application/zip",
        type="primary",
        width="stretch",
    )


def main() -> None:
    inject_custom_css()
    init_session_state()

    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">地铁隧道混凝土裂缝识别与量化检测系统</h1>
            <span class="page-badge">CJJ/T 289-2018</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    prep_cfg, det_cfg, quant_cfg = render_sidebar()

    if st.session_state.mode == "单图检测":
        render_single_mode(prep_cfg, det_cfg, quant_cfg)
    else:
        render_batch_mode(prep_cfg, det_cfg, quant_cfg)


if __name__ == "__main__":
    main()

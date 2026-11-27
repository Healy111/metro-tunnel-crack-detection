"""系统配置、工程信息结构与规范分级标准常量。

评定依据：
1. 《城市轨道交通隧道结构养护技术标准》（CJJ/T 289-2018）
2. 《盾构法隧道施工及验收规范》（GB 50446）
3. 《地下工程防水技术规范》（GB 50108）
4. 《城市轨道交通技术规范》（GB 50490-2009）
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, Tuple


@dataclass
class PreprocessConfig:
    """图像预处理参数配置（针对隧道混凝土表面暗角、光照不均与杂乱纹理优化）。"""

    enable_illum_correction: bool = True
    enable_clahe: bool = True
    clahe_clip_limit: float = 2.5
    clahe_grid_size: int = 8
    enable_denoise: bool = True
    denoise_strength: int = 5  # 双边滤波直径/强度


@dataclass
class DetectionConfig:
    """YOLO-seg 裂缝实例分割与管片接缝抑制参数配置。"""

    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    imgsz: int = 384
    min_crack_area_px: int = 40
    enable_seam_suppression: bool = True
    seam_linearity_threshold: float = 0.994  # PCA 第一主成分方差占比极高且近乎笔直


@dataclass
class QuantConfig:
    """几何量化与裂缝走向分类配置。"""

    mm_per_pixel: float = 0.15  # 像素比例尺 (mm/px)
    tunnel_axis: str = "horizontal"  # "horizontal" 或 "vertical"
    branch_min_length_px: int = 12  # 认定为有效分支的最小骨架长度，过滤毛刺


@dataclass
class EngineeringInfo:
    """地铁隧道工程巡检基本信息。"""

    project_name: str = "地铁1号线区间隧道定期巡检"
    section_name: str = "XX站—YY站上行区间"
    structure_type: str = "盾构管片衬砌"
    ring_or_mileage: str = "K12+350 / 第428环"
    location_part: str = "拱腰"
    inspector: str = "巡检工程师"
    inspection_date: str = field(default_factory=lambda: date.today().isoformat())
    remarks: str = "夜间停运天窗期图像采集检测"


# 状态等级编码（1~4 级）及规范描述
GRADE_DEFINITIONS: Dict[int, Dict[str, str]] = {
    1: {
        "code": "Ⅰ级",
        "name": "良好（轻微）",
        "short": "Ⅰ级-轻微",
        "criteria": "最大宽度 < 0.2 mm 且长度 < 300 mm（非高危受力形态）",
        "advice": (
            "属于《城市轨道交通隧道结构养护技术标准》（CJJ/T 289-2018）允许范围内的表观微裂缝。"
            "建议建立病害电子台账，在后续例行巡检中跟踪其宽度与长度变化趋势，暂无需工程处治。"
        ),
    },
    2: {
        "code": "Ⅱ级",
        "name": "较好（注意）",
        "short": "Ⅱ级-注意",
        "criteria": "0.2 mm ≤ 最大宽度 < 0.5 mm，或宽度 < 0.2 mm 但 300 mm ≤ 长度 < 1000 mm（或Ⅰ级尺寸斜向/网状裂缝从严上调）",
        "advice": (
            "裂缝已接近或超过 0.2 mm 常规控制限值。建议缩短巡检复测周期，排查是否存在潮湿、渗水及白华现象；"
            "若处于扩展趋势或位于迎水面，宜择机实施表面封闭防护。"
        ),
    },
    3: {
        "code": "Ⅲ级",
        "name": "较重（预警）",
        "short": "Ⅲ级-预警",
        "criteria": "0.5 mm ≤ 最大宽度 < 1.0 mm，或长度 ≥ 1000 mm（或Ⅱ级尺寸斜向/网状裂缝从严上调）",
        "advice": (
            "裂缝较宽或延伸较长，存在地下水渗漏及内部钢筋锈蚀风险。建议尽快开展专项加密监测（结合裂缝深度超声检测与周边收敛监测），"
            "并安排化学灌浆封闭与局部修补处治。"
        ),
    },
    4: {
        "code": "Ⅳ级",
        "name": "严重（危险）",
        "short": "Ⅳ级-严重",
        "criteria": "最大宽度 ≥ 1.0 mm，或Ⅲ级尺寸网状/分支压碎裂缝从严上调",
        "advice": (
            "属于严重结构病害，可能伴随混凝土保护层开裂剥落、管片错台或承载力退化，危及隧道运营安全。"
            "建议立即上报运维主管部门，启动专项结构安全评估，必要时采取临时支撑、粘贴碳纤维布、钢内衬加固及综合整治措施。"
        ),
    },
}

# 等级对应可视化颜色（兼顾出版级辨识度与警示语义）
GRADE_COLORS_HEX: Dict[int, str] = {
    1: "#2E8B57",  # 绿色 - 良好/轻微
    2: "#D99B00",  # 琥珀黄 - 注意
    3: "#E66101",  # 橙红 - 较重/预警
    4: "#C92A2A",  # 深红 - 严重/危险
}

GRADE_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    1: (87, 139, 46),
    2: (0, 155, 217),
    3: (1, 97, 230),
    4: (42, 42, 201),
}

CRACK_CATEGORY_DESC: Dict[str, str] = {
    "纵向裂缝": "主方向与隧道纵轴夹角 0°~30°，多与环向受弯、偏压或管片不均匀受力相关。",
    "横向（环向）裂缝": "主方向与隧道纵轴夹角 60°~90°，多由纵向不均匀沉降、温度应力或混凝土干缩引起。",
    "斜向裂缝": "主方向与隧道纵轴夹角 30°~60°，常与剪切应力集中或地层突变有关，结构风险偏高。",
    "网状/分支裂缝": "存在多处有效分叉或交织网络，常见于局部压溃、保护层剥落前兆或混凝土严重风化。",
}

DEFAULT_MODEL_RELATIVE_PATHS = (
    "models/tunnel_crack_yolov8n_seg.pt",
    "models/pretrained_base/yolov8n/weights/best.pt",
)

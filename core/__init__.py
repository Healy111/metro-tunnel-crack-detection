"""地铁隧道混凝土裂缝识别与量化检测系统核心引擎。"""

from .config import (
    DetectionConfig,
    EngineeringInfo,
    GRADE_COLORS_BGR,
    GRADE_COLORS_HEX,
    GRADE_DEFINITIONS,
    PreprocessConfig,
    QuantConfig,
)
from .preprocessor import TunnelImagePreprocessor
from .detector import DetectedCrackRaw, TunnelCrackDetector
from .quantifier import CrackMetrics, CrackQuantifier
from .evaluator import CrackAssessment, ImageAssessment, TunnelCrackEvaluator
from .visualizer import CrackVisualizer
from .report_generator import ReportGenerator

__all__ = [
    "PreprocessConfig",
    "DetectionConfig",
    "QuantConfig",
    "EngineeringInfo",
    "GRADE_DEFINITIONS",
    "GRADE_COLORS_HEX",
    "GRADE_COLORS_BGR",
    "TunnelImagePreprocessor",
    "DetectedCrackRaw",
    "TunnelCrackDetector",
    "CrackMetrics",
    "CrackQuantifier",
    "CrackAssessment",
    "ImageAssessment",
    "TunnelCrackEvaluator",
    "CrackVisualizer",
    "ReportGenerator",
]

"""地铁隧道衬砌裂缝状态等级自动评定模块。

严格参照以下国家与行业标准构建评定体系：
- 《城市轨道交通隧道结构养护技术标准》（CJJ/T 289-2018）
- 《盾构法隧道施工及验收规范》（GB 50446）
- 《地下工程防水技术规范》（GB 50108）

采用“宽度 + 长度基础定级 + 高危形态（斜向/网状）规范从严修正”的综合评定机制。
"""

from dataclasses import dataclass
from typing import Dict, List

from .config import GRADE_DEFINITIONS
from .quantifier import CrackMetrics


@dataclass
class CrackAssessment:
    """单条裂缝的状态等级评定结果。"""

    metrics: CrackMetrics
    base_grade: int  # 1~4
    final_grade: int  # 1~4（考虑类型修正后）
    grade_code: str  # Ⅰ级 / Ⅱ级 / Ⅲ级 / Ⅳ级
    grade_name: str  # 良好（轻微）等
    reason: str  # 评定依据说明
    advice: str  # 对应养护建议


@dataclass
class ImageAssessment:
    """单张隧道衬砌图像的综合状态评估结果。"""

    crack_assessments: List[CrackAssessment]
    crack_count: int
    filtered_seam_count: int
    overall_grade: int  # 1~4（无裂缝时为 1 级完好）
    overall_grade_code: str
    overall_grade_name: str
    health_score: float  # 0~100 表观健康指数
    max_width_mm: float
    total_length_mm: float
    max_length_mm: float
    category_counts: Dict[str, int]
    grade_counts: Dict[str, int]
    summary_conclusion: str
    maintenance_advice: str
    standard_references: List[str]


class TunnelCrackEvaluator:
    """符合 CJJ/T 289-2018 与 GB 50446 的地铁隧道衬砌裂缝评估器。"""

    STANDARD_REFS = [
        "《城市轨道交通隧道结构养护技术标准》（CJJ/T 289-2018）",
        "《盾构法隧道施工及验收规范》（GB 50446）",
        "《地下工程防水技术规范》（GB 50108）",
    ]

    def __init__(self, structure_type: str = "盾构管片衬砌"):
        self.structure_type = structure_type

    def evaluate_single(self, metrics: CrackMetrics) -> CrackAssessment:
        """评定单条裂缝状态等级（Ⅰ~Ⅳ 级）。"""
        w = metrics.max_width_mm
        l = metrics.length_mm
        cat = metrics.category
        reasons: List[str] = []

        # 1. 基于最大宽度与长度的基础定级（CJJ/T 289-2018 核心宽度阈值：0.2 / 0.5 / 1.0 mm）
        if w >= 1.0:
            base_grade = 4
            reasons.append(f"最大宽度 {w:.3f} mm ≥ 1.0 mm（严重超限）")
        elif w >= 0.5:
            base_grade = 3
            reasons.append(f"最大宽度 {w:.3f} mm 处于 [0.5, 1.0) mm 较重区间")
        elif w >= 0.2:
            base_grade = 2
            reasons.append(f"最大宽度 {w:.3f} mm 处于 [0.2, 0.5) mm 区间（超出 0.2 mm 常规控制限值）")
        else:
            base_grade = 1
            reasons.append(f"最大宽度 {w:.3f} mm < 0.2 mm（微细裂缝区间）")

        # 长度维度校验与联动升档
        if l >= 1000.0 and base_grade < 3:
            base_grade = 3
            reasons.append(f"延伸长度 {l:.1f} mm ≥ 1000 mm，按长裂缝计为 Ⅲ 级")
        elif l >= 300.0 and base_grade < 2:
            base_grade = 2
            reasons.append(f"延伸长度 {l:.1f} mm 处于 [300, 1000) mm 区间，提升至 Ⅱ 级")

        # 2. 结合裂缝走向/形态类别的工程从严修正
        final_grade = base_grade
        if cat == "网状/分支裂缝":
            if final_grade < 4 and (w >= 0.15 or l >= 200.0):
                final_grade += 1
                reasons.append("属网状/分支裂缝（存在局部压溃或剥落风险），按规范从严上调 1 级")
        elif cat == "斜向裂缝":
            if final_grade == 1 and (w >= 0.15 or l >= 200.0):
                final_grade = 2
                reasons.append("属斜向剪切受力形态裂缝，按规范从严上调至 Ⅱ 级")
            elif final_grade == 2 and w >= 0.30:
                final_grade = 3
                reasons.append("属斜向裂缝且宽度 ≥ 0.30 mm，按规范从严上调至 Ⅲ 级")
        elif cat == "纵向裂缝" and self.structure_type == "盾构管片衬砌":
            # 盾构管片环向受弯引起的宽长纵向裂缝需重点预警
            if final_grade == 2 and w >= 0.35 and l >= 500.0:
                final_grade = 3
                reasons.append("盾构管片长宽纵向裂缝（受弯风险较高），从严上调至 Ⅲ 级")

        g_info = GRADE_DEFINITIONS[final_grade]
        return CrackAssessment(
            metrics=metrics,
            base_grade=base_grade,
            final_grade=final_grade,
            grade_code=g_info["code"],
            grade_name=g_info["name"],
            reason="；".join(reasons) + "。",
            advice=g_info["advice"],
        )

    def evaluate_image(
        self,
        metrics_list: List[CrackMetrics],
        filtered_seam_count: int = 0,
    ) -> ImageAssessment:
        """汇总单张图像中所有裂缝的评估结果，给出衬砌综合状态等级与健康评分。"""
        assessments = [self.evaluate_single(m) for m in metrics_list]
        category_counts: Dict[str, int] = {
            "纵向裂缝": 0,
            "横向（环向）裂缝": 0,
            "斜向裂缝": 0,
            "网状/分支裂缝": 0,
        }
        grade_counts: Dict[str, int] = {
            "Ⅰ级": 0,
            "Ⅱ级": 0,
            "Ⅲ级": 0,
            "Ⅳ级": 0,
        }

        if not assessments:
            return ImageAssessment(
                crack_assessments=[],
                crack_count=0,
                filtered_seam_count=filtered_seam_count,
                overall_grade=1,
                overall_grade_code="Ⅰ级",
                overall_grade_name="完好（无明显裂缝）",
                health_score=100.0,
                max_width_mm=0.0,
                total_length_mm=0.0,
                max_length_mm=0.0,
                category_counts=category_counts,
                grade_counts=grade_counts,
                summary_conclusion=(
                    f"本次检测未发现明显混凝土结构裂缝"
                    f"（已自动过滤疑似管片拼装缝 {filtered_seam_count} 处），衬砌表观状态评定为 Ⅰ级（完好）。"
                    if filtered_seam_count > 0
                    else "本次检测未发现明显混凝土结构裂缝，衬砌表观状态评定为 Ⅰ级（完好）。"
                ),
                maintenance_advice="衬砌表面状态良好，保持正常周期巡检即可。",
                standard_references=list(self.STANDARD_REFS),
            )

        for a in assessments:
            category_counts[a.metrics.category] = category_counts.get(a.metrics.category, 0) + 1
            grade_counts[a.grade_code] = grade_counts.get(a.grade_code, 0) + 1

        # 最不利原则确定整图综合等级
        overall_grade = max(a.final_grade for a in assessments)
        g_info = GRADE_DEFINITIONS[overall_grade]

        max_w = max(a.metrics.max_width_mm for a in assessments)
        total_l = sum(a.metrics.length_mm for a in assessments)
        max_l = max(a.metrics.length_mm for a in assessments)

        # 表观健康指数（0~100）：按病害等级与数量进行扣分
        deduction_map = {1: 4.0, 2: 14.0, 3: 30.0, 4: 50.0}
        # 最严重一条全额扣分，其余裂缝按 0.45 权重叠加扣分，避免多条微裂扣至 0 分
        sorted_grades = sorted((a.final_grade for a in assessments), reverse=True)
        deduction = deduction_map[sorted_grades[0]] + sum(
            deduction_map[g] * 0.45 for g in sorted_grades[1:]
        )
        # 总长度附加扣分（每 1000 mm 额外扣 3 分，上限 12 分）
        deduction += min(12.0, (total_l / 1000.0) * 3.0)
        health_score = round(max(10.0, 100.0 - deduction), 1)

        # 生成规范化综合结论
        cat_summary = "、".join(
            f"{k} {v} 条" for k, v in category_counts.items() if v > 0
        )
        seam_note = (
            f"（同步抑制疑似管片拼装缝干扰 {filtered_seam_count} 处）"
            if filtered_seam_count > 0
            else ""
        )
        summary_conclusion = (
            f"共检出混凝土裂缝 {len(assessments)} 条{seam_note}，类型分布为：{cat_summary}。"
            f"最大裂缝宽度 {max_w:.3f} mm，单条最大长度 {max_l:.1f} mm，累计裂缝总长 {total_l:.1f} mm。"
            f"依据 CJJ/T 289-2018 综合评定为 {g_info['code']}（{g_info['name']}），表观健康指数 {health_score:.1f} 分。"
        )

        return ImageAssessment(
            crack_assessments=assessments,
            crack_count=len(assessments),
            filtered_seam_count=filtered_seam_count,
            overall_grade=overall_grade,
            overall_grade_code=g_info["code"],
            overall_grade_name=g_info["name"],
            health_score=health_score,
            max_width_mm=round(max_w, 3),
            total_length_mm=round(total_l, 2),
            max_length_mm=round(max_l, 2),
            category_counts=category_counts,
            grade_counts=grade_counts,
            summary_conclusion=summary_conclusion,
            maintenance_advice=g_info["advice"],
            standard_references=list(self.STANDARD_REFS),
        )

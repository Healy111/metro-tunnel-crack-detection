"""量化明细数据（CSV）与 Word 专业检测报告（.docx）导出模块。"""

import io
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

from .config import (
    DetectionConfig,
    EngineeringInfo,
    GRADE_DEFINITIONS,
    PreprocessConfig,
    QuantConfig,
)
from .evaluator import ImageAssessment


class ReportGenerator:
    """地铁隧道混凝土裂缝检测量化数据与 Word 报告生成器。"""

    @staticmethod
    def build_crack_dataframe(assessment: ImageAssessment, image_name: str = "") -> pd.DataFrame:
        """构建单张图像的裂缝逐条量化与分级明细 DataFrame。"""
        rows: List[Dict[str, Any]] = []
        for item in assessment.crack_assessments:
            m = item.metrics
            rows.append(
                {
                    "图像文件名": image_name,
                    "裂缝编号": f"C-{m.crack_id:02d}",
                    "裂缝类型": m.category,
                    "与纵轴夹角(°)": m.angle_deg,
                    "置信度": m.confidence,
                    "实际长度(mm)": m.length_mm,
                    "最大宽度(mm)": m.max_width_mm,
                    "平均宽度(mm)": m.avg_width_mm,
                    "像素长度(px)": m.length_px,
                    "最大像素宽(px)": m.max_width_px,
                    "裂缝面积(mm²)": m.area_mm2,
                    "曲折度": m.tortuosity,
                    "有效分叉数": m.branch_count,
                    "状态等级": item.grade_code,
                    "等级说明": item.grade_name,
                    "评定依据": item.reason,
                }
            )
        if not rows:
            return pd.DataFrame(
                columns=[
                    "图像文件名",
                    "裂缝编号",
                    "裂缝类型",
                    "与纵轴夹角(°)",
                    "置信度",
                    "实际长度(mm)",
                    "最大宽度(mm)",
                    "平均宽度(mm)",
                    "像素长度(px)",
                    "最大像素宽(px)",
                    "裂缝面积(mm²)",
                    "曲折度",
                    "有效分叉数",
                    "状态等级",
                    "等级说明",
                    "评定依据",
                ]
            )
        return pd.DataFrame(rows)

    @staticmethod
    def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
        """导出带 UTF-8 BOM 的 CSV 字节流，确保 Excel 直接打开无中文乱码。"""
        return df.to_csv(index=False).encode("utf-8-sig")

    @staticmethod
    def _configure_doc_styles(doc: Document) -> None:
        """配置 Word 文档中文字体与页边距。"""
        for section in doc.sections:
            section.top_margin = Cm(2.0)
            section.bottom_margin = Cm(2.0)
            section.left_margin = Cm(2.2)
            section.right_margin = Cm(2.2)

        normal = doc.styles["Normal"]
        normal.font.name = "宋体"
        normal.font.size = Pt(10.5)
        rpr = normal._element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.insert(0, rfonts)
        rfonts.set(qn("w:eastAsia"), "宋体")
        rfonts.set(qn("w:ascii"), "Times New Roman")
        rfonts.set(qn("w:hAnsi"), "Times New Roman")

    @staticmethod
    def _style_table(table, header_bg: str = "1E3A5F") -> None:
        """美化 Word 表格边框、表头底色与单元格内边距。"""
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl_pr = table._tbl.tblPr
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>'
            '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
            "</w:tblBorders>"
        )
        tbl_pr.append(borders)

        if table.rows:
            for cell in table.rows[0].cells:
                shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{header_bg}"/>')
                cell._tc.get_or_add_tcPr().append(shading)
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in p.runs:
                        run.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)
                        run.font.size = Pt(9.5)

    @staticmethod
    def _add_heading_cn(doc: Document, text: str, level: int = 1) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10 if level == 1 else 6)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(13 if level == 1 else 11)
        run.font.color.rgb = RGBColor(30, 58, 95)

    def generate_single_word_report(
        self,
        image_name: str,
        eng_info: EngineeringInfo,
        prep_cfg: PreprocessConfig,
        det_cfg: DetectionConfig,
        quant_cfg: QuantConfig,
        assessment: ImageAssessment,
        comparison_png: Optional[bytes] = None,
        annotated_png: Optional[bytes] = None,
    ) -> bytes:
        """生成单张图像的标准 Word 检测报告（.docx 字节流）。"""
        doc = Document()
        self._configure_doc_styles(doc)

        # 标题
        title_p = doc.add_paragraph()
        title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        title_run = title_p.add_run("地铁隧道混凝土衬砌裂缝识别与量化检测报告")
        title_run.bold = True
        title_run.font.size = Pt(16)
        title_run.font.color.rgb = RGBColor(15, 23, 42)

        sub_p = doc.add_paragraph()
        sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sub_run = sub_p.add_run(
            f"报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  "
            f"检测依据：CJJ/T 289-2018、GB 50446、GB 50108"
        )
        sub_run.font.size = Pt(9)
        sub_run.font.color.rgb = RGBColor(100, 116, 139)

        # 一、工程基本信息与检测参数
        self._add_heading_cn(doc, "一、工程基本信息与检测参数")
        info_rows = [
            ("工程/线路名称", eng_info.project_name, "区间名称", eng_info.section_name),
            ("衬砌结构形式", eng_info.structure_type, "里程/环号", eng_info.ring_or_mileage),
            ("检测部位", eng_info.location_part, "检测日期", eng_info.inspection_date),
            ("检测人员", eng_info.inspector, "检测图像文件", image_name),
            (
                "像素比例尺",
                f"{quant_cfg.mm_per_pixel:.3f} mm/px",
                "隧道纵轴方向",
                "图像水平方向" if quant_cfg.tunnel_axis == "horizontal" else "图像竖直方向",
            ),
            (
                "模型置信度阈值",
                f"{det_cfg.conf_threshold:.2f}",
                "管片接缝抑制",
                "已开启" if det_cfg.enable_seam_suppression else "已关闭",
            ),
            (
                "图像预处理配置",
                f"光照校正:{'开' if prep_cfg.enable_illum_correction else '关'} / "
                f"CLAHE:{'开' if prep_cfg.enable_clahe else '关'} / "
                f"去噪:{'开' if prep_cfg.enable_denoise else '关'}",
                "工程备注",
                eng_info.remarks or "-",
            ),
        ]
        tbl1 = doc.add_table(rows=len(info_rows) + 1, cols=4)
        headers1 = ["项目", "内容", "项目", "内容"]
        for c_idx, h_txt in enumerate(headers1):
            tbl1.rows[0].cells[c_idx].text = h_txt
        for r_idx, row_vals in enumerate(info_rows, start=1):
            for c_idx, val in enumerate(row_vals):
                cell = tbl1.rows[r_idx].cells[c_idx]
                cell.text = str(val)
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(9.5)
                        if c_idx in (0, 2):
                            r.bold = True
        self._style_table(tbl1)

        # 二、综合检测与状态等级评定结论
        self._add_heading_cn(doc, "二、衬砌裂缝检测综合评定结论")
        p_sum = doc.add_paragraph()
        p_sum.add_run("【综合评定结论】").bold = True
        p_sum.add_run(assessment.summary_conclusion)

        p_adv = doc.add_paragraph()
        p_adv.add_run("【养护处治建议】").bold = True
        p_adv.add_run(assessment.maintenance_advice)

        # 汇总指标表
        summary_tbl = doc.add_table(rows=2, cols=6)
        s_headers = ["检出裂缝(条)", "抑制接缝(处)", "最大宽度(mm)", "最大长度(mm)", "综合状态等级", "表观健康指数"]
        s_values = [
            str(assessment.crack_count),
            str(assessment.filtered_seam_count),
            f"{assessment.max_width_mm:.3f}",
            f"{assessment.max_length_mm:.1f}",
            f"{assessment.overall_grade_code}（{assessment.overall_grade_name}）",
            f"{assessment.health_score:.1f} / 100",
        ]
        for idx, h_txt in enumerate(s_headers):
            summary_tbl.rows[0].cells[idx].text = h_txt
        for idx, val in enumerate(s_values):
            cell = summary_tbl.rows[1].cells[idx]
            cell.text = val
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    r.font.size = Pt(9.5)
                    r.bold = True
        self._style_table(summary_tbl, header_bg="0F4C81")

        # 三、多阶段检测可视化对比图
        self._add_heading_cn(doc, "三、多阶段检测结果可视化对比")
        if comparison_png:
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.add_run().add_picture(io.BytesIO(comparison_png), width=Inches(6.2))
            cap = doc.add_paragraph("图 1  地铁隧道衬砌裂缝四阶段处理与量化分级对比图")
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.runs[0].font.size = Pt(9)

        if annotated_png:
            p_img2 = doc.add_paragraph()
            p_img2.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img2.add_run().add_picture(io.BytesIO(annotated_png), width=Inches(5.6))
            cap2 = doc.add_paragraph("图 2  高清裂缝分割、骨架中心线与分类等级标注图")
            cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap2.runs[0].font.size = Pt(9)

        # 四、逐条裂缝量化与分类分级明细表
        self._add_heading_cn(doc, "四、逐条裂缝几何量化与分级明细表")
        if not assessment.crack_assessments:
            doc.add_paragraph("本次检测未发现需要记录的混凝土裂缝病害。")
        else:
            headers4 = ["编号", "裂缝类型", "倾角(°)", "长度(mm)", "最大宽(mm)", "平均宽(mm)", "等级", "评定依据"]
            tbl4 = doc.add_table(rows=len(assessment.crack_assessments) + 1, cols=len(headers4))
            for idx, h_txt in enumerate(headers4):
                tbl4.rows[0].cells[idx].text = h_txt
            for r_idx, item in enumerate(assessment.crack_assessments, start=1):
                m = item.metrics
                vals = [
                    f"C-{m.crack_id:02d}",
                    m.category,
                    f"{m.angle_deg:.1f}",
                    f"{m.length_mm:.1f}",
                    f"{m.max_width_mm:.3f}",
                    f"{m.avg_width_mm:.3f}",
                    item.grade_code,
                    item.reason,
                ]
                for c_idx, v in enumerate(vals):
                    cell = tbl4.rows[r_idx].cells[c_idx]
                    cell.text = v
                    for p in cell.paragraphs:
                        if c_idx < 7:
                            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        for r in p.runs:
                            r.font.size = Pt(8.5)
            self._style_table(tbl4)

        # 五、评定标准参考说明
        self._add_heading_cn(doc, "五、状态等级评定规范依据（CJJ/T 289-2018 / GB 50446）")
        tbl5 = doc.add_table(rows=5, cols=3)
        for idx, h_txt in enumerate(["等级", "状态定义", "判定阈值与分类联动标准"]):
            tbl5.rows[0].cells[idx].text = h_txt
        for g in (1, 2, 3, 4):
            info = GRADE_DEFINITIONS[g]
            tbl5.rows[g].cells[0].text = info["code"]
            tbl5.rows[g].cells[1].text = info["name"]
            tbl5.rows[g].cells[2].text = info["criteria"]
            for c_idx in range(3):
                for p in tbl5.rows[g].cells[c_idx].paragraphs:
                    if c_idx < 2:
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for r in p.runs:
                        r.font.size = Pt(8.8)
        self._style_table(tbl5, header_bg="334155")

        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()

    def generate_batch_summary_word_report(
        self,
        eng_info: EngineeringInfo,
        summary_df: pd.DataFrame,
        detail_df: pd.DataFrame,
    ) -> bytes:
        """生成批量检测模式的隧道区段巡检汇总 Word 报告。"""
        doc = Document()
        self._configure_doc_styles(doc)

        title_p = doc.add_paragraph()
        title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        t_run = title_p.add_run("地铁隧道混凝土衬砌裂缝批量巡检汇总报告")
        t_run.bold = True
        t_run.font.size = Pt(16)

        sub_p = doc.add_paragraph()
        sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sub_run = sub_p.add_run(
            f"工程：{eng_info.project_name}（{eng_info.section_name}） | "
            f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        sub_run.font.size = Pt(9.5)

        self._add_heading_cn(doc, "一、批量检测总体概况")
        total_imgs = len(summary_df)
        total_cracks = int(summary_df["检出裂缝数"].sum()) if not summary_df.empty else 0
        max_w = float(summary_df["最大宽度(mm)"].max()) if not summary_df.empty else 0.0
        avg_score = float(summary_df["表观健康指数"].mean()) if not summary_df.empty else 100.0
        doc.add_paragraph(
            f"本次批量巡检共处理隧道衬砌图像 {total_imgs} 张，累计检出混凝土裂缝 {total_cracks} 条，"
            f"全区段实测最大裂缝宽度 {max_w:.3f} mm，平均表观健康指数 {avg_score:.1f} 分。"
        )

        self._add_heading_cn(doc, "二、逐图状态评定汇总表")
        if not summary_df.empty:
            cols = list(summary_df.columns)
            tbl = doc.add_table(rows=len(summary_df) + 1, cols=len(cols))
            for i, col in enumerate(cols):
                tbl.rows[0].cells[i].text = str(col)
            for r_i, (_, row) in enumerate(summary_df.iterrows(), start=1):
                for c_i, col in enumerate(cols):
                    cell = tbl.rows[r_i].cells[c_i]
                    cell.text = str(row[col])
                    for p in cell.paragraphs:
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        for r in p.runs:
                            r.font.size = Pt(8.5)
            self._style_table(tbl)

        self._add_heading_cn(doc, "三、高危裂缝重点复核清单（Ⅲ级及以上）")
        if not detail_df.empty and "状态等级" in detail_df.columns:
            high_risk = detail_df[detail_df["状态等级"].isin(["Ⅲ级", "Ⅳ级"])]
        else:
            high_risk = pd.DataFrame()

        if high_risk.empty:
            doc.add_paragraph("本批次图像中未发现 Ⅲ级 及以上严重裂缝，整体风险可控。")
        else:
            keep_cols = ["图像文件名", "裂缝编号", "裂缝类型", "最大宽度(mm)", "实际长度(mm)", "状态等级"]
            tbl_hr = doc.add_table(rows=len(high_risk) + 1, cols=len(keep_cols))
            for i, col in enumerate(keep_cols):
                tbl_hr.rows[0].cells[i].text = col
            for r_i, (_, row) in enumerate(high_risk.iterrows(), start=1):
                for c_i, col in enumerate(keep_cols):
                    cell = tbl_hr.rows[r_i].cells[c_i]
                    cell.text = str(row[col])
                    for p in cell.paragraphs:
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        for r in p.runs:
                            r.font.size = Pt(8.5)
            self._style_table(tbl_hr, header_bg="991B1B")

        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()

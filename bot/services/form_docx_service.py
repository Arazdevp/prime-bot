"""RTL Persian Word (.docx) report generator for the Hills Hive 7-question questionnaire."""

import asyncio
from datetime import datetime, timezone
from io import BytesIO
import logging
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape
import zipfile
from zoneinfo import ZoneInfo
from bot.config import get_settings
from bot.texts.form_texts import (
    FORM_INTRO_TEXT,
    FORM_QUESTIONS,
    FORM_TITLE,
    QUESTION_BY_NUMBER,
    build_interview_template_lines,
    get_answer_display,
)
from bot.utils.dates import format_persian_date, format_persian_short_date
from bot.utils.timer_parser import to_persian_digits

logger = logging.getLogger(__name__)

_FONT_NAME = "Tahoma"
_HEADER_BG = "1E293B"
_SUBHEADER_BG = "334155"
_ALT_ROW_BG = "F8FAFC"
_CALLOUT_BG = "F1F5F9"
_BORDER_COLOR = "CBD5E1"


def _format_tehran_jalali(iso_str: str | None, tz_name: str) -> str:
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        tehran_dt = dt.astimezone(ZoneInfo(tz_name))
        return (
            f"{format_persian_date(tehran_dt)} ({format_persian_short_date(tehran_dt)})"
            f" — ساعت {to_persian_digits(tehran_dt.strftime('%H:%M'))}"
        )
    except Exception:
        return str(iso_str)


def _compute_choice_stats(
    submissions: list[dict[str, Any]],
) -> tuple[dict[str, int], list[str], dict[str, int], list[str]]:
    """Compute counts for Q4 and Q6 options plus custom 'other' text lists."""
    q4 = QUESTION_BY_NUMBER[4]
    q6 = QUESTION_BY_NUMBER[6]

    q4_counts: dict[str, int] = {str(i): 0 for i in range(len(q4.options))}
    q4_counts["other"] = 0
    q4_others: list[str] = []

    q6_counts: dict[str, int] = {str(i): 0 for i in range(len(q6.options))}
    q6_counts["other"] = 0
    q6_others: list[str] = []

    for sub in submissions:
        ans = sub.get("answers") or {}
        c4 = str(ans.get("q4_choice", "")).strip()
        if c4 in q4_counts:
            q4_counts[c4] += 1
        if c4 == "other":
            ot = str(ans.get("q4_other", "") or "").strip()
            if ot:
                q4_others.append(ot)

        c6_list = ans.get("q6_choices") or []
        seen_c6: set[str] = set()
        for raw_c in c6_list:
            sc = str(raw_c).strip()
            if sc in q6_counts and sc not in seen_c6:
                q6_counts[sc] += 1
                seen_c6.add(sc)
        ot6 = str(ans.get("q6_other", "") or "").strip()
        if ot6:
            q6_counts["other"] += 1
            q6_others.append(ot6)

    return q4_counts, q4_others, q6_counts, q6_others


def _build_with_python_docx(
    campaign: dict[str, Any],
    submissions: list[dict[str, Any]],
    *,
    tz_name: str = "Asia/Tehran",
) -> bytes:
    """Build a richly styled RTL Persian .docx using python-docx (lazy-imported)."""
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import nsdecls, qn
    from docx.shared import Inches, Pt, RGBColor

    def _set_paragraph_rtl(
        paragraph: Any,
        *,
        align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.RIGHT,
    ) -> None:
        paragraph.alignment = align
        pPr = paragraph._p.get_or_add_pPr()
        bidi = pPr.find(qn("w:bidi"))
        if bidi is None:
            bidi = OxmlElement("w:bidi")
            pPr.append(bidi)
        bidi.set(qn("w:val"), "1")

    def _style_run_rtl(
        run: Any,
        *,
        size_pt: float = 10.5,
        bold: bool = False,
        italic: bool = False,
        color: RGBColor | None = None,
    ) -> None:
        run.font.name = _FONT_NAME
        run.font.size = Pt(size_pt)
        run.bold = bold
        run.italic = italic
        if color is not None:
            run.font.color.rgb = color

        rPr = run._r.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.insert(0, rFonts)
        rFonts.set(qn("w:ascii"), _FONT_NAME)
        rFonts.set(qn("w:hAnsi"), _FONT_NAME)
        rFonts.set(qn("w:cs"), _FONT_NAME)

        rtl = rPr.find(qn("w:rtl"))
        if rtl is None:
            rtl = OxmlElement("w:rtl")
            rPr.append(rtl)
        rtl.set(qn("w:val"), "1")

    def _add_rtl_paragraph(
        doc_obj: Any,
        text: str = "",
        *,
        size_pt: float = 10.5,
        bold: bool = False,
        italic: bool = False,
        color: RGBColor | None = None,
        align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.RIGHT,
        space_before: float = 2.0,
        space_after: float = 4.0,
    ) -> Any:
        p = doc_obj.add_paragraph()
        _set_paragraph_rtl(p, align=align)
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.35
        if text:
            r = p.add_run(text)
            _style_run_rtl(r, size_pt=size_pt, bold=bold, italic=italic, color=color)
        return p

    def _set_table_rtl_and_borders(table: Any) -> None:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        tblPr = table._tbl.tblPr
        if tblPr.find(qn("w:bidiVisual")) is None:
            tblPr.append(OxmlElement("w:bidiVisual"))

        borders_xml = (
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{_BORDER_COLOR}"/>'
            f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{_BORDER_COLOR}"/>'
            f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{_BORDER_COLOR}"/>'
            f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{_BORDER_COLOR}"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{_BORDER_COLOR}"/>'
            f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{_BORDER_COLOR}"/>'
            "</w:tblBorders>"
        )
        existing = tblPr.find(qn("w:tblBorders"))
        if existing is not None:
            tblPr.remove(existing)
        tblPr.append(parse_xml(borders_xml))

    def _set_cell_shading(cell: Any, hex_color: str) -> None:
        tcPr = cell._tc.get_or_add_tcPr()
        existing = tcPr.find(qn("w:shd"))
        if existing is not None:
            tcPr.remove(existing)
        shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
        tcPr.append(shd)

    def _set_cell_margins(
        cell: Any,
        *,
        top: int = 100,
        bottom: int = 100,
        left: int = 140,
        right: int = 140,
    ) -> None:
        tcPr = cell._tc.get_or_add_tcPr()
        existing = tcPr.find(qn("w:tcMar"))
        if existing is not None:
            tcPr.remove(existing)
        mar_xml = (
            f'<w:tcMar {nsdecls("w")}>'
            f'<w:top w:w="{top}" w:type="dxa"/>'
            f'<w:left w:w="{left}" w:type="dxa"/>'
            f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
            f'<w:right w:w="{right}" w:type="dxa"/>'
            "</w:tcMar>"
        )
        tcPr.append(parse_xml(mar_xml))

    def _fill_cell_rtl(
        cell: Any,
        text: str,
        *,
        bold: bool = False,
        size_pt: float = 9.5,
        color: RGBColor | None = None,
        bg_hex: str | None = None,
        align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.RIGHT,
    ) -> None:
        if bg_hex:
            _set_cell_shading(cell, bg_hex)
        _set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.text = ""
        _set_paragraph_rtl(p, align=align)
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.3
        r = p.add_run(text)
        _style_run_rtl(r, size_pt=size_pt, bold=bold, color=color)

    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.7)
        section.right_margin = Inches(0.7)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = _FONT_NAME
    normal_style.font.size = Pt(10.5)

    campaign_id = int(campaign["id"])
    is_closed = campaign.get("status") == "closed"
    total_count = len(submissions)

    # Title
    _add_rtl_paragraph(
        doc,
        f"گزارش پاسخ‌های {FORM_TITLE}",
        size_pt=16,
        bold=True,
        color=RGBColor(0x0F, 0x17, 0x2A),
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=0,
        space_after=4,
    )
    _add_rtl_paragraph(
        doc,
        FORM_INTRO_TEXT,
        size_pt=9.5,
        italic=True,
        color=RGBColor(0x47, 0x55, 0x69),
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=0,
        space_after=10,
    )

    # Metadata Table
    meta_rows = [
        ("شماره دوره / فرم", f"#{to_persian_digits(campaign_id)}"),
        ("وضعیت پرسشنامه", "پایان‌یافته (بسته)" if is_closed else "در حال اجرا (پیش‌نمایش)"),
        ("زمان شروع", _format_tehran_jalali(campaign.get("created_at"), tz_name)),
        (
            "زمان پایان",
            _format_tehran_jalali(campaign.get("closed_at"), tz_name)
            if is_closed
            else "هنوز در حال جمع‌آوری پاسخ",
        ),
        ("تعداد کل پاسخ‌های بی‌نام", f"{to_persian_digits(total_count)} نفر"),
    ]
    meta_table = doc.add_table(rows=len(meta_rows), cols=2)
    _set_table_rtl_and_borders(meta_table)
    for idx, (label, value) in enumerate(meta_rows):
        row = meta_table.rows[idx]
        _fill_cell_rtl(
            row.cells[0],
            label,
            bold=True,
            size_pt=9.5,
            color=RGBColor(0xFF, 0xFF, 0xFF),
            bg_hex=_SUBHEADER_BG,
        )
        _fill_cell_rtl(
            row.cells[1],
            value,
            bold=False,
            size_pt=9.5,
            color=RGBColor(0x0F, 0x17, 0x2A),
            bg_hex=_ALT_ROW_BG if idx % 2 == 1 else None,
        )
        row.cells[0].width = Inches(2.2)
        row.cells[1].width = Inches(4.8)

    _add_rtl_paragraph(doc, "", space_before=4, space_after=4)

    if total_count == 0:
        _add_rtl_paragraph(
            doc,
            "هیچ پاسخی برای این پرسشنامه ثبت نشده است.",
            size_pt=11,
            bold=True,
            color=RGBColor(0xB9, 0x1C, 0x1C),
            space_before=6,
            space_after=8,
        )
    else:
        # Section 1: Choice Statistics (Q4 & Q6)
        _add_rtl_paragraph(
            doc,
            "۱. جمع‌بندی آماری سؤالات چندگزینه‌ای (سؤال ۴ و سؤال ۶)",
            size_pt=13,
            bold=True,
            color=RGBColor(0x1E, 0x29, 0x3B),
            space_before=8,
            space_after=6,
        )
        q4_counts, q4_others, q6_counts, q6_others = _compute_choice_stats(submissions)

        # Q4 stats table
        q4 = QUESTION_BY_NUMBER[4]
        _add_rtl_paragraph(
            doc,
            f"سؤال ۴: {q4.prompt}",
            size_pt=10.5,
            bold=True,
            color=RGBColor(0x33, 0x41, 0x55),
            space_before=4,
            space_after=4,
        )
        q4_items: list[tuple[str, int]] = [
            (opt, q4_counts[str(i)]) for i, opt in enumerate(q4.options)
        ] + [("سایر", q4_counts["other"])]
        t_q4 = doc.add_table(rows=len(q4_items) + 1, cols=3)
        _set_table_rtl_and_borders(t_q4)
        for col_i, title in enumerate(("گزینه", "تعداد", "درصد")):
            _fill_cell_rtl(
                t_q4.rows[0].cells[col_i],
                title,
                bold=True,
                size_pt=9.5,
                color=RGBColor(0xFF, 0xFF, 0xFF),
                bg_hex=_HEADER_BG,
                align=WD_ALIGN_PARAGRAPH.CENTER if col_i > 0 else WD_ALIGN_PARAGRAPH.RIGHT,
            )
        for r_idx, (opt_label, cnt) in enumerate(q4_items, start=1):
            pct = round((cnt / total_count) * 100) if total_count else 0
            bg = _ALT_ROW_BG if r_idx % 2 == 0 else None
            _fill_cell_rtl(t_q4.rows[r_idx].cells[0], opt_label, size_pt=9.5, bg_hex=bg)
            _fill_cell_rtl(
                t_q4.rows[r_idx].cells[1],
                to_persian_digits(cnt),
                size_pt=9.5,
                bg_hex=bg,
                align=WD_ALIGN_PARAGRAPH.CENTER,
            )
            _fill_cell_rtl(
                t_q4.rows[r_idx].cells[2],
                f"{to_persian_digits(pct)}٪",
                size_pt=9.5,
                bg_hex=bg,
                align=WD_ALIGN_PARAGRAPH.CENTER,
            )
            t_q4.rows[r_idx].cells[0].width = Inches(4.8)
            t_q4.rows[r_idx].cells[1].width = Inches(1.1)
            t_q4.rows[r_idx].cells[2].width = Inches(1.1)

        if q4_others:
            _add_rtl_paragraph(
                doc,
                "موارد نوشته‌شده در «سایر» سؤال ۴: " + " | ".join(q4_others),
                size_pt=9.5,
                italic=True,
                color=RGBColor(0x47, 0x55, 0x69),
                space_before=3,
                space_after=6,
            )

        # Q6 stats table
        q6 = QUESTION_BY_NUMBER[6]
        _add_rtl_paragraph(
            doc,
            f"سؤال ۶: {q6.prompt}",
            size_pt=10.5,
            bold=True,
            color=RGBColor(0x33, 0x41, 0x55),
            space_before=8,
            space_after=4,
        )
        q6_items: list[tuple[str, int]] = [
            (opt, q6_counts[str(i)]) for i, opt in enumerate(q6.options)
        ] + [("سایر", q6_counts["other"])]
        t_q6 = doc.add_table(rows=len(q6_items) + 1, cols=3)
        _set_table_rtl_and_borders(t_q6)
        for col_i, title in enumerate(("گزینه", "تعداد انتخاب", "درصد از کل شرکت‌کنندگان")):
            _fill_cell_rtl(
                t_q6.rows[0].cells[col_i],
                title,
                bold=True,
                size_pt=9.5,
                color=RGBColor(0xFF, 0xFF, 0xFF),
                bg_hex=_HEADER_BG,
                align=WD_ALIGN_PARAGRAPH.CENTER if col_i > 0 else WD_ALIGN_PARAGRAPH.RIGHT,
            )
        for r_idx, (opt_label, cnt) in enumerate(q6_items, start=1):
            pct = round((cnt / total_count) * 100) if total_count else 0
            bg = _ALT_ROW_BG if r_idx % 2 == 0 else None
            _fill_cell_rtl(t_q6.rows[r_idx].cells[0], opt_label, size_pt=9.5, bg_hex=bg)
            _fill_cell_rtl(
                t_q6.rows[r_idx].cells[1],
                to_persian_digits(cnt),
                size_pt=9.5,
                bg_hex=bg,
                align=WD_ALIGN_PARAGRAPH.CENTER,
            )
            _fill_cell_rtl(
                t_q6.rows[r_idx].cells[2],
                f"{to_persian_digits(pct)}٪",
                size_pt=9.5,
                bg_hex=bg,
                align=WD_ALIGN_PARAGRAPH.CENTER,
            )
            t_q6.rows[r_idx].cells[0].width = Inches(4.5)
            t_q6.rows[r_idx].cells[1].width = Inches(1.1)
            t_q6.rows[r_idx].cells[2].width = Inches(1.4)

        if q6_others:
            _add_rtl_paragraph(
                doc,
                "موارد نوشته‌شده در «سایر» سؤال ۶: " + " | ".join(q6_others),
                size_pt=9.5,
                italic=True,
                color=RGBColor(0x47, 0x55, 0x69),
                space_before=3,
                space_after=6,
            )

        # Section 2: Full Individual Anonymous Responses
        _add_rtl_paragraph(
            doc,
            "۲. پاسخ‌های کامل شرکت‌کنندگان (کاملاً بی‌نام)",
            size_pt=13,
            bold=True,
            color=RGBColor(0x1E, 0x29, 0x3B),
            space_before=12,
            space_after=6,
        )

        for sub in submissions:
            resp_num = int(sub["response_number"])
            ans = sub.get("answers") or {}
            submitted_str = _format_tehran_jalali(sub.get("submitted_at"), tz_name)

            _add_rtl_paragraph(
                doc,
                f"پاسخ‌دهنده شماره {to_persian_digits(resp_num)} (بی‌نام) — {submitted_str}",
                size_pt=11,
                bold=True,
                color=RGBColor(0x0F, 0x17, 0x2A),
                space_before=8,
                space_after=4,
            )

            resp_table = doc.add_table(rows=len(FORM_QUESTIONS) + 1, cols=2)
            _set_table_rtl_and_borders(resp_table)
            _fill_cell_rtl(
                resp_table.rows[0].cells[0],
                "سؤال",
                bold=True,
                size_pt=9.5,
                color=RGBColor(0xFF, 0xFF, 0xFF),
                bg_hex=_HEADER_BG,
            )
            _fill_cell_rtl(
                resp_table.rows[0].cells[1],
                "پاسخ ثبت‌شده",
                bold=True,
                size_pt=9.5,
                color=RGBColor(0xFF, 0xFF, 0xFF),
                bg_hex=_HEADER_BG,
            )
            for q_idx, q in enumerate(FORM_QUESTIONS, start=1):
                bg = _ALT_ROW_BG if q_idx % 2 == 0 else None
                _fill_cell_rtl(
                    resp_table.rows[q_idx].cells[0],
                    f"{to_persian_digits(q.number)}. {q.prompt}",
                    bold=True,
                    size_pt=9.0,
                    bg_hex=bg,
                )
                _fill_cell_rtl(
                    resp_table.rows[q_idx].cells[1],
                    get_answer_display(q.number, ans),
                    bold=False,
                    size_pt=9.5,
                    bg_hex=bg,
                )
                resp_table.rows[q_idx].cells[0].width = Inches(2.8)
                resp_table.rows[q_idx].cells[1].width = Inches(4.2)

        # Section 3: Ready-to-Paste Section 2 Interview Note Format
        _add_rtl_paragraph(
            doc,
            "۳. خروجی آماده در قالب یادداشت مصاحبه (قابل استفاده مستقیم در پرامپت گام ۱)",
            size_pt=13,
            bold=True,
            color=RGBColor(0x1E, 0x29, 0x3B),
            space_before=14,
            space_after=6,
        )

        for sub in submissions:
            resp_num = int(sub["response_number"])
            ans = sub.get("answers") or {}
            block_lines = build_interview_template_lines(resp_num, ans)

            box_table = doc.add_table(rows=1, cols=1)
            _set_table_rtl_and_borders(box_table)
            cell = box_table.rows[0].cells[0]
            _set_cell_shading(cell, _CALLOUT_BG)
            _set_cell_margins(cell, top=120, bottom=120, left=160, right=160)
            p = cell.paragraphs[0]
            p.text = ""
            _set_paragraph_rtl(p)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.35
            for line_idx, line in enumerate(block_lines):
                if line_idx > 0:
                    p = cell.add_paragraph()
                    _set_paragraph_rtl(p)
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(2)
                    p.paragraph_format.line_spacing = 1.35
                run = p.add_run(line)
                _style_run_rtl(
                    run,
                    size_pt=9.5,
                    bold=(line_idx == 0),
                    color=RGBColor(0x0F, 0x17, 0x2A),
                )
            _add_rtl_paragraph(doc, "", space_before=2, space_after=2)

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _ooxml_paragraph(text: str, *, bold: bool = False, size_half_pts: int = 21, center: bool = False) -> str:
    """Build a single RTL WordprocessingML <w:p> element."""
    jc = '<w:jc w:val="center"/>' if center else '<w:jc w:val="right"/>'
    b_tag = "<w:b/>" if bold else ""
    safe = xml_escape(text)
    return (
        "<w:p>"
        f'<w:pPr><w:bidi w:val="1"/>{jc}</w:pPr>'
        "<w:r>"
        "<w:rPr>"
        f'<w:rFonts w:ascii="{_FONT_NAME}" w:hAnsi="{_FONT_NAME}" w:cs="{_FONT_NAME}"/>'
        f'<w:sz w:val="{size_half_pts}"/><w:szCs w:val="{size_half_pts}"/>'
        f'{b_tag}<w:rtl w:val="1"/>'
        "</w:rPr>"
        f'<w:t xml:space="preserve">{safe}</w:t>'
        "</w:r>"
        "</w:p>"
    )


def build_fallback_ooxml_docx_bytes(
    campaign: dict[str, Any],
    submissions: list[dict[str, Any]],
    *,
    tz_name: str = "Asia/Tehran",
) -> bytes:
    """Pure-stdlib OOXML .docx builder used when python-docx is not installed."""
    campaign_id = int(campaign["id"])
    is_closed = campaign.get("status") == "closed"
    total_count = len(submissions)

    paragraphs: list[str] = [
        _ooxml_paragraph(f"گزارش پاسخ‌های {FORM_TITLE}", bold=True, size_half_pts=30, center=True),
        _ooxml_paragraph(FORM_INTRO_TEXT, size_half_pts=19, center=True),
        _ooxml_paragraph(
            f"دوره #{to_persian_digits(campaign_id)} | وضعیت: "
            + ("پایان‌یافته" if is_closed else "در حال اجرا")
            + f" | تعداد پاسخ‌ها: {to_persian_digits(total_count)} نفر",
            bold=True,
        ),
        _ooxml_paragraph(f"زمان شروع: {_format_tehran_jalali(campaign.get('created_at'), tz_name)}"),
    ]
    if is_closed:
        paragraphs.append(
            _ooxml_paragraph(f"زمان پایان: {_format_tehran_jalali(campaign.get('closed_at'), tz_name)}")
        )

    if total_count == 0:
        paragraphs.append(_ooxml_paragraph("هیچ پاسخی برای این پرسشنامه ثبت نشده است.", bold=True))
    else:
        q4_counts, q4_others, q6_counts, q6_others = _compute_choice_stats(submissions)
        paragraphs.append(_ooxml_paragraph("۱. جمع‌بندی آماری سؤالات ۴ و ۶", bold=True, size_half_pts=24))
        q4 = QUESTION_BY_NUMBER[4]
        paragraphs.append(_ooxml_paragraph(f"سؤال ۴: {q4.prompt}", bold=True))
        for i, opt in enumerate(q4.options):
            paragraphs.append(_ooxml_paragraph(f"• {opt}: {to_persian_digits(q4_counts[str(i)])}"))
        paragraphs.append(_ooxml_paragraph(f"• سایر: {to_persian_digits(q4_counts['other'])}"))
        if q4_others:
            paragraphs.append(_ooxml_paragraph("موارد «سایر» سؤال ۴: " + " | ".join(q4_others)))

        q6 = QUESTION_BY_NUMBER[6]
        paragraphs.append(_ooxml_paragraph(f"سؤال ۶: {q6.prompt}", bold=True))
        for i, opt in enumerate(q6.options):
            paragraphs.append(_ooxml_paragraph(f"• {opt}: {to_persian_digits(q6_counts[str(i)])}"))
        paragraphs.append(_ooxml_paragraph(f"• سایر: {to_persian_digits(q6_counts['other'])}"))
        if q6_others:
            paragraphs.append(_ooxml_paragraph("موارد «سایر» سؤال ۶: " + " | ".join(q6_others)))

        paragraphs.append(_ooxml_paragraph("۲. پاسخ‌های کامل شرکت‌کنندگان (بی‌نام)", bold=True, size_half_pts=24))
        for sub in submissions:
            resp_num = int(sub["response_number"])
            ans = sub.get("answers") or {}
            submitted_str = _format_tehran_jalali(sub.get("submitted_at"), tz_name)
            paragraphs.append(
                _ooxml_paragraph(
                    f"پاسخ‌دهنده شماره {to_persian_digits(resp_num)} (بی‌نام) — {submitted_str}",
                    bold=True,
                )
            )
            for q in FORM_QUESTIONS:
                paragraphs.append(
                    _ooxml_paragraph(f"{to_persian_digits(q.number)}. {q.prompt}: {get_answer_display(q.number, ans)}")
                )

        paragraphs.append(
            _ooxml_paragraph(
                "۳. خروجی آماده در قالب یادداشت مصاحبه (گام ۱)",
                bold=True,
                size_half_pts=24,
            )
        )
        for sub in submissions:
            resp_num = int(sub["response_number"])
            ans = sub.get("answers") or {}
            for idx, line in enumerate(build_interview_template_lines(resp_num, ans)):
                paragraphs.append(_ooxml_paragraph(line, bold=(idx == 0)))

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(paragraphs)}<w:sectPr/></w:body>"
        "</w:document>"
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"/>'
    )

    buf = BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
        zf.writestr("_rels/.rels", rels_xml.encode("utf-8"))
        zf.writestr("word/_rels/document.xml.rels", doc_rels_xml.encode("utf-8"))
        zf.writestr("word/document.xml", document_xml.encode("utf-8"))
    return buf.getvalue()


def build_form_docx_bytes_sync(
    campaign: dict[str, Any],
    submissions: list[dict[str, Any]],
    *,
    tz_name: str = "Asia/Tehran",
) -> tuple[bytes, str]:
    """Synchronously build an RTL Persian .docx report and return (bytes, filename)."""
    campaign_id = int(campaign["id"])
    filename = f"hills_hive_form_{campaign_id}.docx"
    try:
        docx_bytes = _build_with_python_docx(campaign, submissions, tz_name=tz_name)
        return docx_bytes, filename
    except ImportError:
        logger.warning(
            "python-docx is not installed; using built-in OOXML fallback for %s.",
            filename,
        )
        docx_bytes = build_fallback_ooxml_docx_bytes(campaign, submissions, tz_name=tz_name)
        return docx_bytes, filename


async def generate_form_docx(
    campaign: dict[str, Any],
    submissions: list[dict[str, Any]],
    *,
    save_to_disk: bool = True,
) -> tuple[bytes, str]:
    """Generate the .docx report in a worker thread and optionally persist a copy under data/forms/."""
    settings = get_settings()
    docx_bytes, filename = await asyncio.to_thread(
        build_form_docx_bytes_sync,
        campaign,
        submissions,
        tz_name=settings.TIMEZONE,
    )
    if save_to_disk:
        try:
            out_dir = Path(settings.DB_PATH).parent / "forms"
            await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
            out_path = out_dir / filename
            await asyncio.to_thread(out_path.write_bytes, docx_bytes)
        except Exception as exc:
            logger.warning("Failed persisting form docx copy to disk: %s", exc)
    return docx_bytes, filename

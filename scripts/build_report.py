import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "MecaIntelligence_Project_Report.md"
OUTPUT = ROOT / "outputs" / "MecaIntelligence_Project_Report.pdf"
FONT_CANDIDATES = [
    (
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"),
    ),
    (
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Italic.ttf"),
        Path("/System/Library/Fonts/Supplemental/Courier New.ttf"),
    ),
]


FONT_SANS = "Helvetica"
FONT_SANS_BOLD = "Helvetica-Bold"
FONT_SANS_ITALIC = "Helvetica-Oblique"
FONT_MONO = "Courier"


def register_fonts() -> None:
    global FONT_SANS, FONT_SANS_BOLD, FONT_SANS_ITALIC, FONT_MONO
    for regular, bold, italic, mono in FONT_CANDIDATES:
        if all(path.is_file() for path in (regular, bold, italic, mono)):
            pdfmetrics.registerFont(TTFont("ReportSans", str(regular)))
            pdfmetrics.registerFont(TTFont("ReportSans-Bold", str(bold)))
            pdfmetrics.registerFont(TTFont("ReportSans-Italic", str(italic)))
            pdfmetrics.registerFont(TTFont("ReportMono", str(mono)))
            pdfmetrics.registerFontFamily(
                "ReportSans",
                normal="ReportSans",
                bold="ReportSans-Bold",
                italic="ReportSans-Italic",
                boldItalic="ReportSans-Bold",
            )
            FONT_SANS = "ReportSans"
            FONT_SANS_BOLD = "ReportSans-Bold"
            FONT_SANS_ITALIC = "ReportSans-Italic"
            FONT_MONO = "ReportMono"
            return


def make_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName=FONT_SANS_BOLD,
            fontSize=26,
            leading=32,
            textColor=colors.HexColor("#15324b"),
            alignment=TA_CENTER,
            spaceAfter=12,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontName=FONT_SANS,
            fontSize=15,
            leading=21,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#28627f"),
            spaceAfter=16,
        ),
        "h1": ParagraphStyle(
            "ReportH1",
            parent=base["Heading1"],
            fontName=FONT_SANS_BOLD,
            fontSize=17,
            leading=21,
            textColor=colors.HexColor("#15324b"),
            spaceBefore=11,
            spaceAfter=7,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "ReportH2",
            parent=base["Heading2"],
            fontName=FONT_SANS_BOLD,
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#28627f"),
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "ReportBody",
            parent=base["BodyText"],
            fontName=FONT_SANS,
            fontSize=9.2,
            leading=13,
            alignment=TA_LEFT,
            spaceAfter=6,
            allowWidows=0,
            allowOrphans=0,
        ),
        "bullet": ParagraphStyle(
            "ReportBullet",
            parent=base["BodyText"],
            fontName=FONT_SANS,
            fontSize=9.2,
            leading=13,
            leftIndent=13,
            firstLineIndent=-9,
            spaceAfter=3,
        ),
        "code": ParagraphStyle(
            "ReportCode",
            fontName=FONT_MONO,
            fontSize=7.6,
            leading=10,
            leftIndent=4,
            rightIndent=4,
        ),
        "table": ParagraphStyle(
            "ReportTable",
            fontName=FONT_SANS,
            fontSize=7.4,
            leading=9.5,
            spaceAfter=0,
        ),
        "table_header": ParagraphStyle(
            "ReportTableHeader",
            fontName=FONT_SANS_BOLD,
            fontSize=7.5,
            leading=9.5,
            textColor=colors.white,
            spaceAfter=0,
        ),
        "quote": ParagraphStyle(
            "ReportQuote",
            parent=base["BodyText"],
            fontName=FONT_SANS_ITALIC,
            fontSize=8.5,
            leading=12,
            leftIndent=10,
            rightIndent=8,
            borderColor=colors.HexColor("#a8c4d2"),
            borderWidth=1,
            borderPadding=6,
            backColor=colors.HexColor("#f2f7f9"),
            spaceBefore=4,
            spaceAfter=8,
        ),
        "meta": ParagraphStyle(
            "ReportMeta",
            parent=base["Normal"],
            fontName=FONT_SANS,
            fontSize=10,
            leading=17,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#394b59"),
            spaceAfter=4,
        ),
    }


def inline_markup(text: str) -> str:
    text = escape(text)
    text = re.sub(r"`([^`]+)`", rf'<font name="{FONT_MONO}">\1</font>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    return text


def split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def is_table_separator(line: str) -> bool:
    return bool(re.fullmatch(r"\s*\|?[\s:|-]+\|?\s*", line)) and "-" in line


def markdown_to_story(markdown: str, styles) -> list:
    lines = markdown.splitlines()
    story = []
    paragraph_lines = []
    in_code = False
    code_lines = []
    first_heading_seen = False

    def flush_paragraph():
        if paragraph_lines:
            text = " ".join(part.strip() for part in paragraph_lines)
            story.append(Paragraph(inline_markup(text), styles["body"]))
            paragraph_lines.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            if in_code:
                code = "\n".join(code_lines)
                block = Table([[Preformatted(code, styles["code"])]], colWidths=[None])
                block.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f2f4f5")),
                            ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#d4dadd")),
                            ("LEFTPADDING", (0, 0), (-1, -1), 7),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                            ("TOPPADDING", (0, 0), (-1, -1), 6),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                        ]
                    )
                )
                story.extend([block, Spacer(1, 5)])
                code_lines.clear()
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            code_lines.append(line)
            i += 1
            continue

        if not stripped:
            flush_paragraph()
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and is_table_separator(lines[i + 1]):
            flush_paragraph()
            headers = split_table_row(line)
            rows = [[Paragraph(inline_markup(cell), styles["table_header"]) for cell in headers]]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = split_table_row(lines[i])
                cells += [""] * (len(headers) - len(cells))
                rows.append(
                    [Paragraph(inline_markup(cell), styles["table"]) for cell in cells[:len(headers)]]
                )
                i += 1
            table = Table(rows, colWidths=[None] * len(headers), repeatRows=1, hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#28627f")),
                        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#c5d0d5")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8f9")]),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.extend([table, Spacer(1, 7)])
            continue

        if stripped == "---":
            flush_paragraph()
            story.append(Spacer(1, 4))
            i += 1
            continue

        heading = re.match(r"^(#{1,3})\s+(.+)$", stripped)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            text = heading.group(2)
            if level == 1:
                story.append(Paragraph(inline_markup(text), styles["title"]))
            elif level == 2:
                if text == "Executive summary" and first_heading_seen:
                    story.append(PageBreak())
                story.append(Paragraph(inline_markup(text), styles["h1"]))
                first_heading_seen = True
            else:
                story.append(Paragraph(inline_markup(text), styles["h2"]))
            i += 1
            continue

        if stripped.startswith(">"):
            flush_paragraph()
            quote = stripped.lstrip("> ").strip()
            story.append(Paragraph(inline_markup(quote), styles["quote"]))
            i += 1
            continue

        if stripped.startswith("- "):
            flush_paragraph()
            story.append(
                Paragraph(
                    "&#8226; " + inline_markup(stripped[2:]),
                    styles["bullet"],
                )
            )
            i += 1
            continue

        if re.match(r"^\d+\.\s", stripped):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped), styles["bullet"]))
            i += 1
            continue

        if stripped.startswith("**") and stripped.endswith("**") and len(stripped) < 120:
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped), styles["meta"]))
            i += 1
            continue

        if stripped.startswith("**") and ":" in stripped and len(stripped) < 160:
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped), styles["meta"]))
            i += 1
            continue

        paragraph_lines.append(stripped)
        i += 1

    flush_paragraph()
    return story


def draw_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT_SANS, 7.5)
    canvas.setFillColor(colors.HexColor("#647783"))
    canvas.drawString(18 * mm, 12 * mm, "MecaIntelligence · Project report · 1 December 2026")
    canvas.drawRightString(A4[0] - 18 * mm, 12 * mm, f"Page {doc.page}")
    canvas.restoreState()


def main() -> None:
    register_fonts()
    styles = make_styles()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=20 * mm,
        title="MecaIntelligence Project Report",
        author="Blue Forge",
        subject="Industrial safety monitoring proof of concept",
    )
    story = markdown_to_story(SOURCE.read_text(encoding="utf-8"), styles)
    document.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
    print(f"Generated {OUTPUT}")


if __name__ == "__main__":
    main()

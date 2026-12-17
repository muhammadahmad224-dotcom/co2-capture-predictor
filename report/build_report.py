#!/usr/bin/env python3
"""Build the Stage 2 technical report PDF.

The report is generated from the figures and metric files written by
``co2_capture_ml_pipeline.py``.  Run this script with a Python environment that
has ReportLab installed (it is a build-time dependency only; the predictor app
does not need it).

    python report/build_report.py
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parent.parent
PLOTS = ROOT / "outputs" / "plots"
OUTPUT = Path(__file__).resolve().parent / "Stage2_ML_Pipeline_Report.pdf"

PAGE_W, PAGE_H = A4
LM = RM = 56
CONTENT = PAGE_W - LM - RM

# ---------------------------------------------------------------------------
# Palette and type
# ---------------------------------------------------------------------------
INK = colors.HexColor("#1F2B29")
MUTED = colors.HexColor("#5C6D69")
TEAL = colors.HexColor("#0E5149")
TEAL_MID = colors.HexColor("#2F7D70")
TEAL_PALE = colors.HexColor("#EAF3F0")
TEAL_LINE = colors.HexColor("#CFE0DB")
GOLD = colors.HexColor("#B8863B")
RULE = colors.HexColor("#D9E2DF")
WHITE = colors.white
ROW_ALT = colors.HexColor("#F6FAF8")

FONT_DIR = Path("/System/Library/Fonts/Supplemental")
FONT_FILES = {
    "Georgia": "Georgia.ttf",
    "Georgia-Bold": "Georgia Bold.ttf",
    "Georgia-Italic": "Georgia Italic.ttf",
    "Georgia-BoldItalic": "Georgia Bold Italic.ttf",
    "Arial": "Arial.ttf",
    "Arial-Bold": "Arial Bold.ttf",
    "Arial-Italic": "Arial Italic.ttf",
    "Arial-BoldItalic": "Arial Bold Italic.ttf",
}
for name, filename in FONT_FILES.items():
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / filename)))

pdfmetrics.registerFontFamily("Georgia", normal="Georgia", bold="Georgia-Bold",
                              italic="Georgia-Italic", boldItalic="Georgia-BoldItalic")
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold",
                              italic="Arial-Italic", boldItalic="Arial-BoldItalic")

# ---------------------------------------------------------------------------
# Paragraph styles
# ---------------------------------------------------------------------------
BODY = ParagraphStyle(
    "Body", fontName="Georgia", fontSize=9.7, leading=15.0,
    textColor=INK, alignment=TA_JUSTIFY, spaceAfter=7,
)
LEAD = ParagraphStyle(
    "Lead", parent=BODY, fontSize=10.5, leading=16.2,
    textColor=colors.HexColor("#2B3A36"), spaceAfter=9,
)
BULLET = ParagraphStyle(
    "Bullet", parent=BODY, leftIndent=15, bulletIndent=3,
    spaceAfter=3.5, alignment=TA_LEFT,
)
H1 = ParagraphStyle(
    "H1", fontName="Arial-Bold", fontSize=15.5, leading=19,
    textColor=TEAL, spaceBefore=4, spaceAfter=2, keepWithNext=1,
)
H2 = ParagraphStyle(
    "H2", fontName="Arial-Bold", fontSize=10.4, leading=13,
    textColor=INK, spaceBefore=11, spaceAfter=3, keepWithNext=1,
)
CAP_C = ParagraphStyle(
    "CapC", fontName="Arial", fontSize=7.9, leading=10.4,
    textColor=MUTED, alignment=TA_CENTER, spaceBefore=4, spaceAfter=12,
)
CAP_L = ParagraphStyle(
    "CapL", fontName="Arial", fontSize=8.0, leading=10.6,
    textColor=MUTED, alignment=TA_LEFT, spaceBefore=4, spaceAfter=10,
)
SMALL = ParagraphStyle(
    "Small", fontName="Arial", fontSize=7.6, leading=10.2,
    textColor=MUTED, alignment=TA_LEFT,
)
EYEBROW = ParagraphStyle(
    "Eyebrow", fontName="Arial-Bold", fontSize=7.6, leading=10,
    textColor=GOLD, spaceAfter=2,
)
CELL = ParagraphStyle(
    "Cell", fontName="Arial", fontSize=8.2, leading=10.7, textColor=INK,
)
CELL_R = ParagraphStyle("CellR", parent=CELL, alignment=TA_RIGHT)
CELL_C = ParagraphStyle("CellC", parent=CELL, alignment=TA_CENTER)
CELL_H = ParagraphStyle(
    "CellH", parent=CELL, fontName="Arial-Bold", fontSize=7.7,
    textColor=WHITE,
)
CELL_H_R = ParagraphStyle("CellHR", parent=CELL_H, alignment=TA_RIGHT)
CELL_H_C = ParagraphStyle("CellHC", parent=CELL_H, alignment=TA_CENTER)
BOX_TEXT = ParagraphStyle(
    "BoxText", fontName="Georgia", fontSize=9.4, leading=14.4,
    textColor=INK, alignment=TA_LEFT,
)
META_L = ParagraphStyle(
    "MetaL", fontName="Arial-Bold", fontSize=7.8, leading=10,
    textColor=TEAL,
)
META_V = ParagraphStyle(
    "MetaV", fontName="Arial", fontSize=8.4, leading=11.2,
    textColor=INK,
)
STAT_N = ParagraphStyle(
    "StatN", fontName="Georgia-Bold", fontSize=20, leading=22,
    textColor=TEAL, alignment=TA_CENTER,
)
STAT_L = ParagraphStyle(
    "StatL", fontName="Arial", fontSize=7.4, leading=9.4,
    textColor=MUTED, alignment=TA_CENTER,
)

# ---------------------------------------------------------------------------
# Content helpers
# ---------------------------------------------------------------------------
def h1(text):
    return [
        CondPageBreak(95),
        Paragraph(text, H1),
        HRFlowable(width="100%", thickness=0.7, color=RULE,
                   spaceBefore=4, spaceAfter=9),
    ]


def p(text, style=BODY):
    return Paragraph(text, style)


def bullet(text):
    return Paragraph(text, BULLET, bulletText="\u2022")


def callout(text):
    box = Table([[Paragraph(text, BOX_TEXT)]], colWidths=[CONTENT])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), TEAL_PALE),
        ("BOX", (0, 0), (-1, -1), 0.5, TEAL_LINE),
        ("LINEBEFORE", (0, 0), (0, -1), 3, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    return KeepTogether([Spacer(1, 4), box, Spacer(1, 10)])


def fig(filename, width, caption):
    path = PLOTS / filename
    iw, ih = ImageReader(str(path)).getSize()
    image = Image(str(path), width=width, height=width * ih / iw)
    image.hAlign = "CENTER"
    return KeepTogether([Spacer(1, 2), image, Paragraph(caption, CAP_C)])


def table(caption, rows, widths, header=True, align=None, highlight=None,
          font_size=None):
    """rows: list of lists of strings. align: per-column 'L'/'C'/'R'."""
    align = align or ["L"] + ["R"] * (len(widths) - 1)
    data = []
    for r_index, row in enumerate(rows):
        rendered = []
        for c_index, value in enumerate(row):
            if r_index == 0 and header:
                style = CELL_H
                if align[c_index] == "R":
                    style = CELL_H_R
                elif align[c_index] == "C":
                    style = CELL_H_C
            else:
                style = CELL
                if align[c_index] == "R":
                    style = CELL_R
                elif align[c_index] == "C":
                    style = CELL_C
            rendered.append(Paragraph(str(value), style))
        data.append(rendered)

    tbl = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.6),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, RULE),
    ]
    if header:
        commands += [
            ("BACKGROUND", (0, 0), (-1, 0), TEAL),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, TEAL),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, ROW_ALT]),
        ]
    if highlight:
        for row_index in highlight:
            commands.append(("BACKGROUND", (0, row_index), (-1, row_index),
                             colors.HexColor("#E5F1ED")))
    tbl.setStyle(TableStyle(commands))
    tbl.hAlign = "LEFT"
    return KeepTogether([tbl, Paragraph(caption, CAP_L)])


def stat_band():
    cell = lambda number, label: [
        Paragraph(number, STAT_N), Paragraph(label, STAT_L)
    ]
    data = [[
        cell("0.896", "R\u00b2 on held-out test data"),
        cell("0.442", "RMSE, mmol/g"),
        cell("0.287", "MAE, mmol/g"),
    ]]
    tbl = Table(data, colWidths=[CONTENT / 3.0] * 3)
    tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, TEAL_LINE),
        ("LINEBELOW", (0, 0), (-1, -1), 0.8, TEAL_LINE),
        ("LINEAFTER", (0, 0), (-2, -1), 0.5, TEAL_LINE),
    ]))
    return tbl


# ---------------------------------------------------------------------------
# Document template
# ---------------------------------------------------------------------------
class ReportDoc(BaseDocTemplate):
    def __init__(self, filename, **kwargs):
        BaseDocTemplate.__init__(self, filename, pagesize=A4,
                                 leftMargin=LM, rightMargin=RM,
                                 topMargin=64, bottomMargin=62, **kwargs)
        self.toc = TableOfContents()
        self.toc.dotsMinLevel = 0
        self.toc.levelStyles = [
            ParagraphStyle(
                "TOC0", fontName="Arial", fontSize=9.4, leading=18,
                textColor=INK, leftIndent=0, rightIndent=22,
                firstLineIndent=0, spaceBefore=0,
            )
        ]
        cover_frame = Frame(LM, 64, CONTENT, PAGE_H - 360 - 64,
                            id="cover", showBoundary=0)
        body_frame = Frame(LM, 62, CONTENT, PAGE_H - 64 - 62,
                           id="body", showBoundary=0)
        self.addPageTemplates([
            PageTemplate(id="cover", frames=[cover_frame], onPage=self.draw_cover),
            PageTemplate(id="body", frames=[body_frame], onPage=self.draw_header),
        ])
        self._heading_no = 0

    def beforeDocument(self):
        self._heading_no = 0

    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        if flowable.style.name != "H1":
            return
        text = flowable.getPlainText()
        if text == "Contents":
            return
        self._heading_no += 1
        key = "heading-%d" % self._heading_no
        # NumberedCanvas defers page output, so a bookmark cannot be bound while
        # the story is being laid out (it would always point at page 1). Queue
        # the key and bind it when the page is actually written in save().
        self.canv.queue_bookmark(key)
        self.canv.addOutlineEntry(text, key, level=0, closed=False)
        self.toc.addEntry(0, text, self.page, key)

    def draw_header(self, canv, doc):
        if doc.page == 1:
            return
        canv.saveState()
        canv.setFont("Arial", 7.2)
        canv.setFillColor(MUTED)
        canv.drawString(LM, PAGE_H - 38,
                        "CO2 Capture Predictor  \u00b7  Stage 2 Technical Report")
        right = "9 December 2026"
        canv.drawRightString(PAGE_W - RM, PAGE_H - 38, right)
        canv.setStrokeColor(RULE)
        canv.setLineWidth(0.6)
        canv.line(LM, PAGE_H - 46, PAGE_W - RM, PAGE_H - 46)
        canv.restoreState()

    def draw_cover(self, canv, doc):
        canv.saveState()
        # Top colour block
        block_h = 340
        canv.setFillColor(TEAL)
        canv.rect(0, PAGE_H - block_h, PAGE_W, block_h, fill=1, stroke=0)
        canv.setFillColor(GOLD)
        canv.rect(0, PAGE_H - block_h, PAGE_W, 2.6, fill=1, stroke=0)

        # Eyebrow
        canv.setFillColor(colors.HexColor("#BFD8D1"))
        canv.setFont("Arial", 7.8)
        canv.drawString(LM, PAGE_H - 82,
                        "ChE442  \u00b7  MACHINE LEARNING FOR CHEMICAL ENGINEERING")
        canv.setFillColor(GOLD)
        canv.setFont("Arial-Bold", 7.8)
        canv.drawString(LM, PAGE_H - 100, "STAGE 2 TECHNICAL REPORT")

        # Title, with a properly set subscript 2 in CO2
        title_style = ("Georgia-Bold", 26)
        y = PAGE_H - 146
        for line in ["Predicting CO", "on Amine-Functionalised", "Solid Sorbents"]:
            text_obj = canv.beginText(LM, y)
            text_obj.setFont(*title_style)
            text_obj.setFillColor(WHITE)
            if line.startswith("Predicting CO"):
                text_obj.textOut("Predicting CO")
                text_obj.setFont("Georgia-Bold", 15)
                text_obj.setRise(-5)
                text_obj.textOut("2")
                text_obj.setRise(0)
                text_obj.setFont(*title_style)
                text_obj.textOut(" Capacity")
            else:
                text_obj.textOut(line)
            canv.drawText(text_obj)
            y -= 36

        # Gold rule and subtitle
        canv.setFillColor(GOLD)
        canv.rect(LM, y + 12, 58, 2, fill=1, stroke=0)
        canv.setFillColor(colors.HexColor("#D3E5DF"))
        canv.setFont("Georgia-Italic", 12.6)
        canv.drawString(LM, y - 14,
                        "Stage 2: a working Python machine-learning pipeline")

        # Bottom rule
        canv.setStrokeColor(RULE)
        canv.setLineWidth(0.6)
        canv.line(LM, 46, PAGE_W - RM, 46)
        canv.setFillColor(MUTED)
        canv.setFont("Arial", 7.2)
        canv.drawString(LM, 34, "Department of Chemical Engineering")
        canv.drawRightString(PAGE_W - RM, 34, "ChE442  \u00b7  2026")
        canv.restoreState()


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        canvas.Canvas.__init__(self, *args, **kwargs)
        self._saved_page_states = []
        self._pending_bookmarks = []

    def queue_bookmark(self, key):
        """Remember a heading key until its page is written to the PDF."""
        self._pending_bookmarks.append(key)

    def showPage(self):
        self._saved_page_states.append(
            (dict(self.__dict__), list(self._pending_bookmarks))
        )
        self._pending_bookmarks = []
        self._startPage()

    def save(self):
        total = len(self._saved_page_states)
        for state, bookmarks in self._saved_page_states:
            self.__dict__.update(state)
            self._pending_bookmarks = []
            self.draw_footer(total)
            for key in bookmarks:
                self.bookmarkPage(key)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_footer(self, total):
        if self._pageNumber == 1:
            return
        self.saveState()
        self.setStrokeColor(RULE)
        self.setLineWidth(0.6)
        self.line(LM, 45, PAGE_W - RM, 45)
        self.setFont("Arial", 7.2)
        self.setFillColor(MUTED)
        self.drawString(LM, 33,
                        "ChE442  \u00b7  Machine Learning for Chemical Engineering")
        self.drawRightString(PAGE_W - RM, 33,
                             "Page %d of %d" % (self._pageNumber, total))
        self.restoreState()


# ---------------------------------------------------------------------------
# Story
# ---------------------------------------------------------------------------
doc = ReportDoc(
    str(OUTPUT),
    title="Predicting CO2 Capacity on Amine-Functionalised Solid Sorbents",
    author="Muhammad Ahmad",
    subject="ChE442 Stage 2: Working Python Machine-Learning Pipeline",
    creator="co2_capture_ml_pipeline.py / build_report.py",
)
story = []

# ----- Cover ----------------------------------------------------------------
story.append(Spacer(1, 2))
story.append(Paragraph("Abstract", ParagraphStyle(
    "CoverLabel", fontName="Arial-Bold", fontSize=7.8, leading=10,
    textColor=TEAL, spaceAfter=4)))
story.append(Paragraph(
    "This report documents a reproducible Python pipeline that predicts "
    "equilibrium CO<sub>2</sub> capacity on amine-functionalised solid "
    "sorbents from composition, support-texture and process descriptors. "
    "Using 1,333 curated records drawn from 52 published studies, it compares "
    "a regularised linear baseline with a tuned Random Forest on a held-out "
    "test set. The final model reaches R\u00b2 = 0.896, RMSE = 0.442 mmol/g "
    "and MAE = 0.287 mmol/g, cutting test RMSE by 29.8% relative to the "
    "baseline. The report explains each preprocessing decision, the tuning "
    "strategy, and what the errors mean for sorbent screening.",
    ParagraphStyle("CoverBody", parent=BODY, fontSize=9.6, leading=14.6,
                   spaceAfter=10)))
story.append(stat_band())
story.append(Spacer(1, 12))

meta_rows = [
    ("Course", "ChE442 \u2014 Machine Learning for Chemical Engineering"),
    ("Assessment", "Stage 2: Working Python ML Pipeline"),
    ("Date", "9 December 2026"),
    ("Author", "Muhammad Ahmad"),
    ("Data", "1,333 records from 52 published studies"),
    ("Environment", "Python 3.9.6 \u00b7 scikit-learn 1.5.2 \u00b7 Streamlit 1.50.0"),
]
meta_data = [[Paragraph(k, META_L), Paragraph(v, META_V)] for k, v in meta_rows]
meta = Table(meta_data, colWidths=[86, CONTENT - 86])
meta.setStyle(TableStyle([
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ("TOPPADDING", (0, 0), (-1, -1), 5.4),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 5.4),
    ("LINEBELOW", (0, 0), (-1, -1), 0.35, RULE),
]))
story.append(meta)
story.append(Spacer(1, 10))
story.append(Paragraph(
    "Every metric and figure in this report is produced by "
    "<i>co2_capture_ml_pipeline.py</i> and stored in <i>outputs/</i>. "
    "No values are illustrative. The model is a screening aid for "
    "interpolation inside the measured ranges, not a substitute for "
    "experimental measurement.", SMALL))

story.append(NextPageTemplate("body"))
story.append(PageBreak())

# ----- Contents -------------------------------------------------------------
story.append(Paragraph("Contents", H1))
story.append(HRFlowable(width="100%", thickness=0.7, color=RULE,
                        spaceBefore=4, spaceAfter=8))
story.append(Paragraph(
    "The report follows the four Stage 2 requirements in order: preprocessing, "
    "baseline development, optimisation, and evaluation. Supporting material "
    "on interpretation, limitations and reproducibility follows the results.",
    ParagraphStyle("TOCIntro", parent=BODY, fontSize=9.3, leading=14,
                   textColor=MUTED, spaceAfter=10)))
story.append(doc.toc)
story.append(PageBreak())

# ----- 1. Introduction ------------------------------------------------------
story += h1("1. Introduction and objective")
story.append(p(
    "Amine-functionalised solid sorbents are one of the more promising routes "
    "to post-combustion CO<sub>2</sub> capture. They combine the selectivity "
    "of amine chemistry with the lower regeneration energy of a solid process, "
    "and they can be shaped into contactors that avoid the corrosion and "
    "volatility problems of aqueous amines. The design space, however, is "
    "unusually wide. Support texture, amine type and loading, additive blends, "
    "humidity, CO<sub>2</sub> concentration and temperature all interact, and "
    "each new formulation can take days to characterise. A model that ranks "
    "candidates before an experiment is useful not because it replaces "
    "measurement, but because it decides which measurements are worth making.",
    LEAD))
story.append(p(
    "This report documents the Stage 2 deliverable: a working Python pipeline "
    "that predicts equilibrium CO<sub>2</sub> capacity (mmol/g) from 21 "
    "material and process descriptors. The script is self-contained and "
    "reproducible. It cleans the data and audits for leakage, engineers three "
    "composition features, fits an interpretable Ridge baseline, tunes a "
    "Random Forest by randomised cross-validation, and evaluates both models "
    "on a held-out test set of 267 records. Every number quoted here is "
    "printed by that script and saved in <i>outputs/</i>, so the report can be "
    "checked line by line during the live demonstration."))
story.append(p(
    "Two points frame the interpretation. First, the dataset is compiled from "
    "published studies rather than generated in a single laboratory. The model "
    "is therefore a screening tool for interpolation within the observed "
    "ranges, not a design guarantee. Second, the target is measured capacity "
    "under different test protocols, so some residual error is irreducible "
    "with the variables available. The evaluation is written with those "
    "constraints in mind rather than treating a high R\u00b2 as an end in "
    "itself."))
story.append(callout(
    "<b>What this stage demonstrates.</b>  A leak-free preprocessing chain "
    "(median/mode imputation, scaling and one-hot encoding fitted on training "
    "data only); a statistical baseline (Ridge) and a non-linear candidate "
    "(Random Forest) compared on identical splits; hyperparameter optimisation "
    "by randomised 3-fold cross-validation, checked with a separate 5-fold "
    "run; and held-out metrics translated into sorbent-engineering meaning, "
    "including where the model should not be trusted."))

# ----- 2. Dataset -----------------------------------------------------------
story += h1("2. The dataset")
story.append(table(
    "Table 1. Dataset and split summary.",
    [
        ["Item", "Value"],
        ["Records", "1,336 raw to 1,333 curated (2 duplicates, 1 missing target)"],
        ["Training / test", "1,066 / 267"],
        ["Input features", "21 (17 numeric, 4 categorical)"],
        ["Source studies", "52 DOIs"],
        ["Target", "1.899 \u00b1 1.417 mmol/g; range 0.00 \u2013 6.93 mmol/g"],
    ],
    [120, CONTENT - 120], align=["L", "L"]))
story.append(p(
    "The starting file contains 1,336 rows and 29 columns. Removing two exact "
    "duplicates and one row with no capacity value leaves 1,333 records, which "
    "come from 52 distinct DOIs. The target is measured CO<sub>2</sub> capacity "
    "in mmol/g, with a mean of 1.899, a median of 1.611, a standard deviation "
    "of 1.417 and a range from 0.00 to 6.93 mmol/g. The gap between mean and "
    "median is the first clue that the distribution is right-skewed."))
story.append(p(
    "The descriptors fall into three engineering groups. Composition variables "
    "describe how much amine is present and what kind: organic content, "
    "nitrogen content, amine identity, molecular weight, and the normalised "
    "primary/secondary/tertiary amine fractions. Support-texture variables "
    "describe how easily gas reaches those amine sites: BET surface area, pore "
    "volume and average pore diameter. Process variables set the driving force "
    "and contact time: CO<sub>2</sub> concentration, temperature, flow rate, "
    "adsorption time and relative humidity. This grouping is not merely "
    "descriptive; it guided the leakage audit and the interpretation of "
    "feature importance."))
story.append(fig(
    "01_target_distribution.png", 430,
    "Figure 1. Distribution of measured CO<sub>2</sub> capacity across the "
    "1,333 curated records. The right skew (mean 1.90 versus median 1.61 "
    "mmol/g) motivated median rather than mean imputation, and it explains why "
    "a small number of high-capacity sorbents dominate squared-error metrics."))
story.append(p(
    "Missingness is uneven and, in places, structural. Five columns are more "
    "than 80% empty: heat of adsorption (96.9%), weight-loss stability (96.0%), "
    "desorption temperature, capacity-loss stability and cycle number (83.8% "
    "each). These are not random gaps; they are properties that most studies "
    "did not report, or that belong to a regeneration experiment rather than "
    "an adsorption experiment. Flow rate is missing in 13.3% of rows and pore "
    "diameter in 3.5%; both carry useful physical information and were kept. "
    "Relative humidity is zero for nearly every record \u2014 its 5th and 95th "
    "percentiles are both 0% \u2014 so the model has very little to learn about "
    "humid flue gas. That limitation is revisited in Section 9."))
story.append(fig(
    "02_missing_values.png", 365,
    "Figure 2. Missing values in the raw data (top twelve columns). The five "
    "columns above 80% missing were removed during the leakage and coverage "
    "audit; flow rate and pore diameter were retained and imputed inside the "
    "training pipeline."))
story.append(p(
    "Figure 3 shows the correlation structure. Organic content is the strongest "
    "single correlate of capacity (r = 0.62), followed by average pore diameter "
    "(0.47), nitrogen content (0.45), CO<sub>2</sub> concentration (0.40) and "
    "pore volume (0.39). No single descriptor explains the target, which is "
    "encouraging: the problem is multivariate rather than a disguised "
    "one-variable fit. Collinearity is present, however. Pore volume and pore "
    "diameter correlate at r = 0.74, and organic and nitrogen content at "
    "r = 0.55. A linear model needs regularisation to share credit between "
    "such variables; a tree ensemble does so implicitly by choosing between "
    "them at each split."))
story.append(fig(
    "03_correlation_heatmap.png", 360,
    "Figure 3. Correlation matrix for the numeric descriptors and the target. "
    "The moderate correlations among composition and texture variables are the "
    "reason the baseline is regularised and the reason individual feature "
    "importances are interpreted as shared, not unique, effects."))

# ----- 3. Preprocessing -----------------------------------------------------
story += h1("3. Data preprocessing")
story.append(p(
    "Preprocessing is where a pipeline can quietly cheat. The guiding rule "
    "here was simple: every decision that learns something from data must be "
    "fitted on the training set only, and every column that could not be known "
    "before an adsorption experiment must be removed. The order of operations "
    "reflects that rule."))
story.append(Paragraph("3.1 Cleaning and the leakage audit", H2))
story.append(p(
    "Cleaning itself was deliberately conservative. Hyphens and empty strings "
    "were converted to missing values, numeric columns stored as text were "
    "coerced to numbers, the two exact duplicates were dropped, and the single "
    "row without a capacity value was removed because it cannot supervise "
    "learning. No record was discarded for being unusual at this stage; that "
    "decision is discussed separately below."))
story.append(p(
    "The more consequential step was deciding what <i>not</i> to model. Nine "
    "columns were removed because they are identifiers, algebraic derivations "
    "of the target, or outcomes measured after adsorption. Table 2 lists them "
    "with the reason. Amine efficiency is the clearest case: it is capacity "
    "divided by nitrogen content, so including it would hand the model a "
    "rearranged version of the answer. Saturation times, heat of adsorption and "
    "stability metrics are post-adsorption outcomes. Desorption temperature "
    "and cycle number describe regeneration rather than the adsorption step, "
    "and are 83.8% missing in any case. DOI is a literature identifier that "
    "would encourage memorisation rather than generalisation."))
story.append(table(
    "Table 2. Columns removed before modelling and the engineering reason.",
    [
        ["Column", "Reason for removal"],
        ["DOI", "Literature identifier; encourages memorisation"],
        ["Amine efficiency", "Algebraically derived from capacity and N content"],
        ["Time to half saturation", "Post-adsorption kinetic outcome"],
        ["Time to 90% saturation", "Post-adsorption kinetic outcome"],
        ["Heat of adsorption", "96.9% missing and a measured outcome"],
        ["Weight-loss stability", "96.0% missing and a post-cycling outcome"],
        ["Desorption temperature", "83.8% missing; regeneration, not adsorption"],
        ["Capacity-loss stability", "83.8% missing and a post-cycling outcome"],
        ["Cycle number", "83.8% missing; post-cycling condition"],
    ],
    [138, CONTENT - 138], align=["L", "L"]))
story.append(p(
    "After these removals, and after dropping any remaining column that was "
    "still more than 50% missing, 21 features remained: 17 numeric and 4 "
    "categorical. The threshold is a judgement call, not a law. A column that "
    "is half empty can still be useful if its missingness is unrelated to the "
    "target, but imputing most of a feature tends to encode the imputer rather "
    "than the chemistry."))
story.append(Paragraph("3.2 Feature engineering", H2))
story.append(p(
    "Two small transformations made the raw table usable. The amine blend was "
    "stored as a string such as <i>1.81:1.52:1</i>. This was parsed into three "
    "fractions that sum to one (approximately 0.42, 0.35 and 0.23 for that "
    "example), and the original string was dropped. Fractions preserve the "
    "blend chemistry while removing the arbitrary total, which is a better "
    "representation for both a linear model and a tree. Second, a value of "
    "\u201c0\u201d in the second-amine or third-additive column was mapped to "
    "the explicit category \u201cNone\u201d. Without that step, a genuine "
    "additive labelled zero and the absence of an additive would be conflated, "
    "and a tree could split on a meaningless numeric value. The result is the "
    "21-feature matrix used throughout the report."))
story.append(Paragraph("3.3 Missing values and outliers", H2))
story.append(p(
    "Numeric gaps were filled with the training-set median and categorical "
    "gaps with the training-set mode. The median is preferred here because the "
    "target and several descriptors are right-skewed; a mean would be pulled "
    "upward by the high-capacity tail and would overstate what a typical "
    "missing sorbent looks like. The mode is the natural choice for a label "
    "such as support type when no better information is available. Crucially, "
    "both statistics are computed inside the scikit-learn pipeline after the "
    "split, so the test set never influences the fill values. Computing a "
    "median on the full table before splitting is a subtle but real leak, and "
    "it is a common mistake in student projects."))
story.append(p(
    "Outliers were audited with the 1.5\u00d7 interquartile-range rule but "
    "deliberately retained. The audit flags 168 values for pore volume, 103 for "
    "pore diameter, 57 for relative humidity, 36 for BET area, 23 for organic "
    "content and 20 for nitrogen content. These are not sensor glitches. A "
    "support with 3,492 m\u00b2/g or a sorbent with 135% organic content is "
    "unusual, but it is a real material, and those are precisely the records a "
    "screening model should learn from. Deleting them would make the model look "
    "cleaner while making it worse on the candidates that matter. Tree "
    "ensembles are robust to such values; the linear baseline relies on "
    "scaling and regularisation rather than trimming. No missing value was "
    "imputed with a learned sub-model, because missingness here is largely a "
    "reporting artefact \u2014 a property not measured or not reported \u2014 "
    "rather than a random process that a model could recover."))
story.append(Paragraph("3.4 Scaling and encoding", H2))
story.append(p(
    "Numeric features were standardised to zero mean and unit variance. This "
    "matters most for Ridge: its penalty is applied to the coefficients, so a "
    "feature measured in percent (organic content, range 0\u2013135) and a "
    "feature measured as a fraction (an amine ratio, range 0\u20131) would "
    "otherwise be penalised on completely different scales. For the Random "
    "Forest, scaling is not required because split thresholds are invariant to "
    "monotone transformations. The same preprocessor is nevertheless used for "
    "both models so that the comparison isolates the model class rather than "
    "the preprocessing."))
story.append(p(
    "Categorical features were one-hot encoded with the first level dropped. "
    "Dropping one level keeps the encoded block full rank, which matters for "
    "Ridge; for the forest the choice is neutral. The encoder also uses "
    "<i>handle_unknown=\u201cignore\u201d</i>, so a support or amine label that "
    "was not present in training is encoded as all zeros instead of raising an "
    "error. This is a deployment decision as much as a statistical one: the "
    "interactive app should give a less certain prediction, not crash, when a "
    "user selects an unfamiliar material. All imputation, scaling and encoding "
    "live inside the same pipeline object that is fitted and saved, which "
    "guarantees that training, evaluation and the app apply identical "
    "transformations."))
story.append(Paragraph("3.5 Train/test split", H2))
story.append(p(
    "The cleaned data were split 80/20 into 1,066 training and 267 test "
    "records, with a fixed random seed of 42. The split was made before any "
    "imputation, scaling, encoding or model fitting. That ordering is what "
    "makes the holdout genuinely held out. No stratification was used because "
    "the target is continuous; with 1,333 records, a random split already "
    "produces a test set that covers almost the whole observed range (0.00 to "
    "6.72 mmol/g in this split), which is what stratification would have tried "
    "to enforce."))
story.append(p(
    "A 20% holdout is a reasonable compromise at this size. It leaves enough "
    "data to fit a flexible model while giving 267 independent evaluations. As "
    "a rough guide, the standard error of an RMSE estimated from 267 records is "
    "about RMSE/\u221a(2n) \u2248 0.02 mmol/g, so differences smaller than "
    "roughly 0.04 mmol/g should not be treated as meaningful. That matters when "
    "the tuned and default Random Forests are compared later."))
story.append(callout(
    "<b>One caveat worth stating early.</b> The split is random at row level. "
    "Because several rows can come from the same published study, closely "
    "related materials may appear in both training and test. Exact duplicates "
    "were removed, but study-level similarity remains. A group split by DOI "
    "would be a stricter test and is the first change we would make in a "
    "follow-up; the current metrics should therefore be read as a mild "
    "best case, not a worst case."))

# ----- 4. Baseline ----------------------------------------------------------
story += h1("4. Baseline model")
story.append(p(
    "Ridge regression was chosen as the baseline. It is a linear model with an "
    "L2 penalty: it minimises the usual sum of squared errors plus a penalty "
    "proportional to the squared size of the coefficients. With "
    "<i>alpha = 1.0</i>, the penalty is moderate. The choice is justified on "
    "three grounds. It is interpretable, so a poor result cannot be blamed on "
    "opaque machinery. It is stable when descriptors are correlated, which "
    "Figure 3 shows they are. And it establishes how much of the signal is "
    "linear before a model is given the freedom to fit interactions. A mean "
    "predictor would have an R\u00b2 of zero by construction; it is a "
    "formality, not an engineering baseline."))
story.append(p(
    "A default Random Forest with 300 trees was also trained, without tuning. "
    "This is not the formal baseline; it is a reference point that separates "
    "two effects that are often conflated. Moving from Ridge to a default "
    "forest measures the value of non-linearity and interactions. Moving from "
    "the default forest to the tuned forest measures the value of "
    "hyperparameter optimisation. Reporting both makes the optimisation claim "
    "honest."))
story.append(p(
    "On the test set, Ridge reaches R\u00b2 = 0.788, RMSE = 0.630 mmol/g and "
    "MAE = 0.491 mmol/g. Its training scores are almost identical "
    "(R\u00b2 = 0.818, RMSE = 0.608), so the linear model is not overfitting; "
    "it is underfitting. The train\u2013test gap of about 0.03 in R\u00b2 says "
    "that the model has learned a stable but incomplete relationship. In "
    "practical terms, the capacity surface is not a plane: the effect of "
    "organic content depends on pore accessibility, and the effect of "
    "temperature depends on the sorbent family. A linear model can only "
    "average those interactions away."))
story.append(p(
    "Five-fold cross-validation on the training set gives an RMSE of 0.678 "
    "mmol/g, close to the 0.630 observed on the holdout. The test split is "
    "slightly easier than average, but the two estimates agree well enough to "
    "trust the evaluation. The baseline is therefore a fair yardstick rather "
    "than a deliberately weakened straw man."))

# ----- 5. Optimisation ------------------------------------------------------
story += h1("5. Model optimisation")
story.append(p(
    "The non-linear candidate is a Random Forest regressor. It fits many "
    "decision trees on bootstrapped samples and averages their predictions. "
    "That structure suits this problem for four reasons: capacity responds "
    "non-linearly to amine loading and texture; interactions are likely; the "
    "descriptors are on different scales and include a heavy-tailed target; "
    "and a forest makes no distributional assumption about the residuals. The "
    "cost is that a forest cannot extrapolate beyond the training range, a "
    "limitation that matters for a screening tool and is discussed in "
    "Section 9."))
story.append(p(
    "The default forest already reaches R\u00b2 = 0.893 on the test set. Most "
    "of the gain over Ridge therefore comes from allowing non-linearity and "
    "interactions, not from tuning. The optimisation question is narrower: can "
    "hyperparameters recover a further, reproducible improvement? The search "
    "space is summarised in Table 3."))
story.append(table(
    "Table 3. Random Forest search space and the configuration selected by "
    "cross-validation.",
    [
        ["Hyperparameter", "Values considered", "Selected"],
        ["Number of trees (n_estimators)", "300, 500", "500"],
        ["Maximum depth (max_depth)", "None, 20, 30, 40", "30"],
        ["Minimum samples to split", "2, 5, 10", "2"],
        ["Minimum samples per leaf", "1, 2, 4", "1"],
        ["Features per split (max_features)", "0.3, 0.5, 0.7, 1.0", "0.7"],
    ],
    [205, 190, CONTENT - 395], align=["L", "L", "C"]))
story.append(p(
    "The full grid contains 288 combinations. Exhaustive search would require "
    "864 fits at three folds, which is disproportionate for a gain likely to "
    "sit inside cross-validation noise. Randomised search with 12 draws and "
    "three folds \u2014 36 fits \u2014 was used instead. It covers the "
    "important axes (tree count, depth, leaf size, split size and feature "
    "subsampling) without pretending to certify a global optimum. The scoring "
    "rule was negative root-mean-squared error, so the search optimised the "
    "same quantity, in the same units, that the final evaluation reports. "
    "Three folds kept the inner loop affordable; the selected configuration was "
    "then re-checked with a separate five-fold cross-validation on the training "
    "set, which gave an RMSE of 0.471 mmol/g."))
story.append(p(
    "The selected settings are interpretable. <i>max_features = 0.7</i> means "
    "each split considers 70% of the encoded feature columns, which decorrelates the trees "
    "and usually helps an ensemble. <i>max_depth = 30</i> and "
    "<i>min_samples_leaf = 1</i> allow expressive trees, while 500 trees "
    "average away some of the variance that any single deep tree would carry. "
    "It is worth noting that unlimited depth was offered and not chosen: on "
    "1,066 training rows the difference between unlimited and 30 is small, and "
    "the cross-validation score, not intuition, made the choice."))

# ----- 6. Results -----------------------------------------------------------
story += h1("6. Results")
story.append(p(
    "Table 4 reports all three models on both splits. The train columns are "
    "shown for diagnosis, not for claiming performance; the test columns are "
    "the evidence. Table 5 converts the comparison into the changes that "
    "matter."))
story.append(table(
    "Table 4. Predictive performance on the training and held-out test sets.",
    [
        ["Model", "Split", "R\u00b2", "RMSE (mmol/g)", "MAE (mmol/g)"],
        ["Ridge Regression (baseline)", "Train", "0.8184", "0.6083", "0.4658"],
        ["Ridge Regression (baseline)", "Test", "0.7884", "0.6303", "0.4912"],
        ["Random Forest (default)", "Train", "0.9854", "0.1727", "0.1107"],
        ["Random Forest (default)", "Test", "0.8935", "0.4473", "0.2878"],
        ["Random Forest (optimised)", "Train", "0.9861", "0.1681", "0.1080"],
        ["Random Forest (optimised)", "Test", "0.8959", "0.4422", "0.2868"],
    ],
    [184, 52, 58, 95, CONTENT - 389],
    align=["L", "C", "R", "R", "R"],
    highlight=[6]))
story.append(table(
    "Table 5. Held-out comparison against the linear baseline.",
    [
        ["Metric", "Ridge baseline", "RF default", "RF optimised", "Change vs Ridge"],
        ["R\u00b2", "0.7884", "0.8935", "0.8959", "+0.1074 (+13.6%)"],
        ["RMSE (mmol/g)", "0.6303", "0.4473", "0.4422", "-0.1881 (-29.8%)"],
        ["MAE (mmol/g)", "0.4912", "0.2878", "0.2868", "-0.2045 (-41.6%)"],
        ["5-fold CV RMSE", "0.6784", "\u2014", "0.4706", "-0.2078 (-30.6%)"],
    ],
    [104, 92, 82, 90, CONTENT - 368],
    align=["L", "R", "R", "R", "R"]))
story.append(callout(
    "<b>Key result.</b>  The tuned Random Forest explains 89.6% of the variance "
    "in held-out capacity, with a typical error of 0.44 mmol/g \u2014 about 23% "
    "of the mean capacity \u2014 and an average absolute error of 0.29 mmol/g. "
    "Test RMSE falls by 29.8% relative to Ridge, and the improvement survives "
    "five-fold cross-validation (0.678 to 0.471 mmol/g)."))
story.append(p(
    "The comparison between the default and tuned forests deserves a candid "
    "reading. Tuning improves R\u00b2 from 0.8935 to 0.8959 (+0.0024) and RMSE "
    "from 0.4473 to 0.4422 mmol/g (-1.1%). That is a real but modest gain, and "
    "it is close to the noise floor of a 267-record test set discussed in "
    "Section 3.5. The honest conclusion is that hyperparameter tuning refined "
    "an already suitable model class; it did not rescue a poor one. For Stage "
    "2 this is a useful distinction: model selection (linear versus ensemble) "
    "produced the large gain, while model optimisation produced a small, "
    "CV-consistent refinement."))
story.append(p(
    "Generalisation deserves a separate comment. The tuned forest scores "
    "R\u00b2 = 0.986 on the training data but 0.896 on the test data, and its "
    "training RMSE is 0.168 against 0.442 on test. A gap of this size is normal "
    "for deep trees and should not be hidden. The learning curve in Figure 9 "
    "shows why: training error is low and nearly flat, while validation error "
    "is still falling at the largest training size (about 0.49 mmol/g at 720 "
    "samples, down from 0.70 at 140). This is a variance-limited regime. More "
    "independent studies would help more than another round of tuning, which is "
    "consistent with the small default-to-tuned gain."))
story.append(fig(
    "04_parity_plot.png", 300,
    "Figure 4. Predicted versus actual capacity for the tuned Random Forest on "
    "the test set. Points cluster around the diagonal across the common range; "
    "the largest misses are high-capacity sorbents above roughly 4.5 mmol/g, "
    "where the model tends to shrink predictions toward the mean."))
story.append(p(
    "The parity plot makes the error structure visible. Predictions are tight "
    "around the diagonal between about 0.5 and 3.5 mmol/g. Above 4.5 mmol/g the "
    "points fan out and several are under-predicted: a forest averages "
    "neighbouring training leaves, and there are few examples at the top of "
    "the range. This is not a bug to be tuned away with more trees; it is the "
    "consequence of limited data in the high-capacity region. The residual "
    "plot (Figure 5) shows the same pattern: errors are roughly centred on "
    "zero but their spread grows with predicted capacity."))
story.append(fig(
    "05_residuals.png", 365,
    "Figure 5. Residuals on the test set (actual minus predicted). The "
    "systematic centre near zero is reassuring; the widening spread at high "
    "predicted capacity indicates heteroscedastic error and explains why RMSE "
    "is noticeably larger than MAE."))
story.append(fig(
    "06_model_comparison.png", 470,
    "Figure 6. Test R\u00b2 and RMSE for the three models. The step from Ridge "
    "to either forest is large; the step from default to tuned forest is small. "
    "That pattern is the main story of the optimisation."))
story.append(fig(
    "09_learning_curve.png", 300,
    "Figure 9. Learning curve for the tuned Random Forest. The persistent gap "
    "between training and validation error, and the still-declining validation "
    "curve, indicate that data quantity and diversity \u2014 not model "
    "capacity \u2014 are the binding constraints."))

# ----- 7. Metrics -----------------------------------------------------------
story += h1("7. What the metrics mean physically")
story.append(p(
    "The three metrics answer different questions, and reading them together "
    "is more informative than quoting any one of them. R\u00b2 asks how much "
    "of the variation the model captures. RMSE asks how large a typical "
    "squared error is, with extra weight on large misses. MAE asks how far a "
    "typical prediction is from the measurement, without that extra weight. "
    "For a screening tool, all three matter: R\u00b2 for explanatory power, "
    "RMSE for the cost of a bad recommendation, and MAE for the everyday "
    "accuracy a user will experience. F1 is not used because the target is "
    "continuous and F1 is a classification score; R\u00b2, RMSE and MAE are "
    "the appropriate regression metrics."))
story.append(Paragraph("7.1 Coefficient of determination (R\u00b2)", H2))
story.append(p(
    "R\u00b2 is 0.896. In plain terms, the model explains 89.6% of the variance "
    "in held-out capacity, leaving 10.4% unexplained by the 21 descriptors. "
    "That remainder is not simply model error. It includes unmeasured "
    "differences in amine accessibility, support morphology, pretreatment, "
    "measurement protocol and study-to-study effects. R\u00b2 is unitless and "
    "relative to the spread of this particular test set: it would fall if the "
    "test set contained a wider range of capacities even if the absolute errors "
    "stayed the same. It should not be compared with R\u00b2 values from other "
    "datasets or other target definitions."))
story.append(p(
    "The baseline R\u00b2 of 0.788 is equally instructive. The linear model "
    "already captures most of the trend, which is what the correlation analysis "
    "suggested. The increase to 0.896 means non-linearity and interactions are "
    "worth about 10.7 percentage points of explained variance. That is a "
    "meaningful improvement, but it is not a transformation from an unusable "
    "model to a useful one."))
story.append(Paragraph("7.2 Root mean squared error (RMSE)", H2))
story.append(p(
    "RMSE is 0.442 mmol/g, in the same units as capacity. Because errors are "
    "squared before averaging, a few large misses dominate the number. The "
    "residual plot shows where they come from: high-capacity sorbents above "
    "about 4.5 mmol/g are under-predicted, and those misses carry substantial "
    "weight. RMSE is the right metric to quote when large errors are costly, "
    "which they are in screening: a sorbent predicted at 4.0 mmol/g that "
    "actually delivers 2.0 is a wasted experiment, even if the model is "
    "accurate for most of the dataset."))
story.append(p(
    "Relative to the mean capacity of 1.899 mmol/g, the RMSE is 23.3%. For a "
    "prediction near 2.0 mmol/g, one RMSE is roughly \u00b10.44 mmol/g. Under "
    "a normal-error assumption a 95% interval would be about \u00b10.87 "
    "mmol/g, but Figure 5 shows that the error is not constant across the "
    "range, so that interval is an indication rather than a guarantee. The "
    "practical reading is that differences of a few tenths of a mmol/g are "
    "within the model's uncertainty; differences of a full mmol/g are not."))
story.append(p(
    "The reduction from 0.630 to 0.442 mmol/g is a 29.8% fall in RMSE. In "
    "capacity terms, the average squared miss is nearly a third smaller than "
    "the linear baseline. This is the single clearest quantitative statement "
    "of what the optimisation bought."))
story.append(Paragraph("7.3 Mean absolute error (MAE)", H2))
story.append(p(
    "MAE is 0.287 mmol/g, or 15.1% of the mean capacity. It is the average of "
    "the absolute errors and, unlike RMSE, does not square them; it therefore "
    "describes the everyday accuracy of the model rather than the cost of its "
    "worst cases. The ratio MAE/RMSE is about 0.65. For well-behaved, "
    "constant-variance errors the ratio is closer to 0.8; a smaller ratio is a "
    "signature of a right-skewed error distribution with a subset of larger "
    "misses. That is exactly what the residual plot shows."))
story.append(p(
    "The MAE also has a direct operational meaning: half of the test sorbents "
    "are predicted within about 0.29 mmol/g, and the typical (median) absolute "
    "error is below the mean. For ranking a shortlist, that is useful. For "
    "certifying a capacity, it is not: a 0.29 mmol/g average miss is larger "
    "than many formulation differences that a lab might care about."))
table6 = table(
    "Table 6. The same performance in engineering terms.",
    [
        ["Metric", "Value", "Unit", "Practical reading"],
        ["R\u00b2", "0.896", "\u2014", "89.6% of held-out variance explained"],
        ["RMSE", "0.442", "mmol/g", "Large-error scale; 23.3% of the mean"],
        ["MAE", "0.287", "mmol/g", "Average miss; 15.1% of the mean"],
        ["CV RMSE", "0.471", "mmol/g", "Stable under 5-fold re-sampling"],
    ],
    [64, 55, 55, CONTENT - 174],
    align=["L", "R", "L", "L"])
story.append(CondPageBreak(200))
story.append(Paragraph("7.4 Reading the metrics together", H2))
story.append(table6)
story.append(p(
    "Put together, the numbers support a specific claim and no more: the model "
    "ranks amine-functionalised sorbents well enough to prioritise experiments, "
    "and it does so with an uncertainty of roughly 0.3\u20130.4 mmol/g for "
    "typical materials. A prediction of 1.8 versus 2.5 mmol/g is meaningful. A "
    "prediction of 1.80 versus 1.95 is not. Candidates above 4.5 mmol/g should "
    "be treated as \u201cpromising but unconfirmed\u201d until measured, because "
    "that is where both the data and the model are thinnest. This is the honest "
    "version of the result, and it is more useful to a design team than a "
    "single headline R\u00b2."))

# ----- 8. Interpretation ----------------------------------------------------
story += h1("8. What the model has learned")
story.append(p(
    "Feature importance is computed by aggregating the impurity-based "
    "importances of the tuned forest back to the original descriptors. It is a "
    "predictive measure, not a causal one, and correlated features share credit "
    "unpredictably. With that caveat, the ranking in Figure 7 is chemically "
    "sensible."))
story.append(fig(
    "07_feature_importance.png", 450,
    "Figure 7. Aggregated feature importance for the tuned Random Forest. "
    "Amine loading and nitrogen content dominate, followed by pore texture and "
    "CO<sub>2</sub> concentration; process variables such as flow rate and "
    "adsorption time matter much less."))
story.append(table(
    "Table 7. Leading descriptors and their physical role.",
    [
        ["Descriptor", "Share", "Physical role"],
        ["Organic content", "29.1%", "Amine loading on the adsorbent"],
        ["N content", "14.1%", "Density of CO<sub>2</sub>-reactive sites"],
        ["Pore volume", "9.3%", "Accessibility of internal amine sites"],
        ["CO<sub>2</sub> concentration", "9.1%", "Driving force for adsorption"],
        ["Average pore diameter", "8.3%", "Diffusion path into the support"],
        ["Adsorption temperature", "7.0%", "Kinetics and equilibrium (confounded)"],
        ["Molecular weight", "4.4%", "Amine size and viscosity effects"],
        ["Amine 1 identity", "4.4%", "Amine chemistry and reactivity"],
    ],
    [140, 48, CONTENT - 188],
    align=["L", "R", "L"]))
story.append(p(
    "Organic content and nitrogen content together account for 43% of the "
    "importance. This is the expected centre of gravity: capacity is limited "
    "by how much amine is present and how many reactive nitrogen sites those "
    "amines provide. The result is not a simple \u201cmore amine is better\u201d "
    "rule, though. The partial-dependence curve in Figure 8 rises in steps and "
    "shows a pronounced jump around 50% organic content, which suggests a "
    "regime change in the data rather than a smooth physical law. Tree models "
    "produce such steps because they partition the data; the shape should be "
    "read as evidence of a regime in the literature, not as a precise design "
    "threshold."))
story.append(fig(
    "08_sensitivity_partial_dependence.png", 470,
    "Figure 8. One-dimensional partial dependence for the four leading "
    "continuous descriptors. Organic and nitrogen content raise predicted "
    "capacity; pore volume has a broad optimum before declining; temperature "
    "shows a weak positive trend that is most likely a confounding artefact of "
    "which sorbents were tested hot."))
story.append(p(
    "Pore volume and pore diameter rank next. Their role is accessibility: a "
    "highly loaded sorbent is only useful if CO<sub>2</sub> can reach the "
    "amines inside the support. The pore-volume curve peaks around "
    "1.3\u20132.0 cm\u00b3/g and then declines. That is plausible \u2014 very "
    "high pore volume often comes with large macropores that add void space "
    "without adding accessible amine surface \u2014 but it may also reflect "
    "which materials in the literature happen to have high pore volume. The "
    "distinction between a physical optimum and a sampling artefact cannot be "
    "settled with this dataset alone."))
story.append(p(
    "The temperature result needs a careful sentence. The partial-dependence "
    "curve rises by roughly 0.25 mmol/g between 25 and 105 \u00b0C, which is the "
    "opposite of the exothermic equilibrium expectation. The most likely "
    "explanation is confounding: studies that tested at high temperature tended "
    "to use different, higher-capacity sorbents, and the model has learned that "
    "association. The pipeline's own interpretation file flags this explicitly. "
    "The model should not be used to claim a thermal optimum, and the "
    "temperature importance should not be read as a causal effect."))
story.append(p(
    "The low importance of flow rate and adsorption time is also informative. "
    "In a screening dataset dominated by equilibrium or near-equilibrium "
    "measurements, contact conditions matter less than the material itself. "
    "Relative humidity ranks near the bottom because it is almost always zero. "
    "These are not claims that flow and humidity are unimportant in operation; "
    "they are claims that this dataset contains little variation with which to "
    "learn their effects."))

# ----- 9. Limitations -------------------------------------------------------
story += h1("9. Limitations and responsible use")
story.append(p(
    "A model of this kind is only as good as the population it was trained on, "
    "and that population is deliberately heterogeneous. The most important "
    "limitations are listed below. They are not afterthoughts; they define the "
    "conditions under which the predictions mean anything."))
story.append(bullet(
    "<b>Literature heterogeneity.</b> The 1,333 records come from 52 studies "
    "with different supports, amine loadings, pretreatment histories, gas "
    "compositions and measurement protocols. Some of the unexplained 10.4% of "
    "variance is study-to-study variation that no descriptor in the table can "
    "capture."))
story.append(bullet(
    "<b>Row-level splitting.</b> Exact duplicates were removed, but several "
    "rows can share a study and a material family. A random split may therefore "
    "place closely related sorbents in both training and test, which can make "
    "the holdout slightly optimistic. A group split by DOI would be stricter."))
story.append(bullet(
    "<b>Interpolation only.</b> A Random Forest cannot extrapolate. A "
    "formulation outside the training ranges will be predicted as if it sat at "
    "the nearest boundary, often with misleading confidence. The observed 5th "
    "to 95th percentile ranges in Table 8 define the region where the model has "
    "real support."))
story.append(bullet(
    "<b>Temperature is confounded.</b> The positive temperature trend is "
    "inconsistent with exothermic equilibrium and is best explained by which "
    "materials were tested hot. It should not be used for thermal design."))
story.append(bullet(
    "<b>Humidity is effectively unobserved.</b> Relative humidity is zero for "
    "almost every record. The model has no useful information about humid flue "
    "gas, where amine sorbents can lose capacity through competitive "
    "adsorption."))
story.append(bullet(
    "<b>Outcomes are not inputs.</b> Saturation times, stability and heat of "
    "adsorption were removed as leakage. The model therefore says nothing about "
    "cycling stability or regeneration energy, which are central to a real "
    "capture process."))
story.append(bullet(
    "<b>Importance is not causation.</b> Feature importance and partial "
    "dependence describe associations in this dataset. They are useful for "
    "hypothesis generation, not for proving a mechanism."))
story.append(table(
    "Table 8. Approximate validity domain, based on the 5th to 95th percentile "
    "of the curated data.",
    [
        ["Descriptor", "Observed range (5th\u201395th percentile)"],
        ["Organic content", "18.3 \u2013 75.8%"],
        ["N content", "3.0 \u2013 19.3 mmol/g"],
        ["BET surface area", "255 \u2013 1,525 m\u00b2/g"],
        ["Pore volume", "0.69 \u2013 4.52 cm\u00b3/g"],
        ["Average pore diameter", "2.7 \u2013 40.5 nm"],
        ["CO<sub>2</sub> concentration", "0.04 \u2013 100 vol%"],
        ["Adsorption temperature", "25 \u2013 105 \u00b0C"],
        ["Relative humidity", "0% for the vast majority of records"],
    ],
    [190, CONTENT - 190], align=["L", "L"]))
story.append(p(
    "The intended use follows directly from these limits. The model is suitable "
    "for ranking formulations inside the ranges above, for exploring how "
    "capacity responds to organic content and pore texture, and for deciding "
    "which candidates deserve synthesis and testing. It is not suitable for "
    "reporting a capacity without measurement, for designing a contactor, for "
    "safety calculations, or for scale-up. Those are different problems with "
    "different data requirements."))
story.append(callout(
    "<b>Responsible framing.</b> The output is a screening estimate with a "
    "typical uncertainty of 0.3\u20130.4 mmol/g, not a measured capacity. The "
    "app labels simulation and prediction outputs accordingly, and the report "
    "does the same. A prediction is a reason to run an experiment, not a "
    "replacement for one."))

# ----- 10. Reproducibility --------------------------------------------------
story += h1("10. Reproducibility and live demonstration")
story.append(p(
    "The entire analysis is produced by a single script, "
    "<i>co2_capture_ml_pipeline.py</i>, run from the project folder:"))
story.append(callout(
    "<font name=\"Arial-Bold\" size=\"8.6\">python co2_capture_ml_pipeline.py</font><br/>"
    "The script prints each stage as it runs and writes the metrics, model, "
    "metadata, summary and figures to <i>outputs/</i>."))
story.append(p(
    "The printed sections follow the order of this report: loading and "
    "exploration, cleaning, leakage audit, feature engineering, missing-value "
    "and outlier audit, split, preprocessing, baselines, search, comparison, "
    "importance, figures, saved model, and engineering interpretation. During "
    "the live demonstration the terminal output can be followed section by "
    "section, and the same numbers appear in "
    "<i>outputs/model_comparison.csv</i> and "
    "<i>outputs/model_metadata.json</i>. The fitted pipeline is saved as "
    "<i>outputs/best_model.joblib</i>; the interactive app loads that file and "
    "applies the identical preprocessing, so a prediction in the interface and "
    "a prediction from the script cannot diverge."))
story.append(table(
    "Table 9. Reproducibility details.",
    [
        ["Item", "Value"],
        ["Random seed", "42 for split and search; 0 for the forest"],
        ["Split", "80/20, 1,066 train / 267 test"],
        ["Cross-validation", "3-fold inside search; 5-fold check"],
        ["Python", "3.9.6"],
        ["scikit-learn", "1.5.2"],
        ["pandas / NumPy", "2.3.3 / 2.0.2"],
        ["Plotting", "Matplotlib 3.9.4, Seaborn"],
        ["Model artefact", "outputs/best_model.joblib"],
        ["Network required at run time", "No"],
    ],
    [190, CONTENT - 190], align=["L", "L"]))
story.append(p(
    "The project is location-independent: paths are resolved relative to the "
    "script and the project folder, not to a particular machine. The handoff "
    "package includes one-click launchers that create the environment, run the "
    "pipeline once, and start the Streamlit interface. On the target Windows "
    "machine, an offline wheel cache can be supplied so that the first install "
    "does not need a network connection. None of that affects the modelling "
    "results reported here, but it does mean the demonstration can be "
    "reproduced on the assessment computer rather than only on the machine "
    "where the model was developed."))
# ----- Appendices -----------------------------------------------------------
story.append(PageBreak())
story += h1("Appendix A. Output artefacts")
story.append(p(
    "The pipeline writes a small, auditable set of files. Each one is either a "
    "reported result or an input to the app; nothing is generated only for "
    "display."))
story.append(table(
    "Table A1. Files produced by the pipeline.",
    [
        ["File", "Contents"],
        ["outputs/model_comparison.csv", "Train and test metrics for all three models"],
        ["outputs/model_metadata.json", "Features, best parameters, split sizes, test metrics"],
        ["outputs/feature_importance.csv", "Aggregated importance for all 21 descriptors"],
        ["outputs/best_model.joblib", "Fitted preprocessing and Random Forest pipeline"],
        ["outputs/engineering_summary.txt", "Human-readable performance and interpretation"],
        ["outputs/plots/01\u201309", "Figures reproduced in this report"],
    ],
    [205, CONTENT - 205], align=["L", "L"]))
story.append(Spacer(1, 4))
story += h1("Appendix B. Hyperparameter search in full")
story.append(p(
    "Randomised search evaluated 12 of the 288 possible combinations, each "
    "with three-fold cross-validation, for 36 fits. The scoring function was "
    "negative root-mean-squared error. The selected combination is shown in "
    "Table 3; the full candidate set is repeated here for completeness, "
    "together with the reason each axis matters."))
story.append(table(
    "Table B1. Search axes, range and effect on the model.",
    [
        ["Axis", "Range", "Effect"],
        ["n_estimators", "300, 500", "More trees reduce variance; diminishing returns"],
        ["max_depth", "None, 20, 30, 40", "Controls tree complexity and overfitting"],
        ["min_samples_split", "2, 5, 10", "Minimum data required to split a node"],
        ["min_samples_leaf", "1, 2, 4", "Smooths leaves; limits local noise fitting"],
        ["max_features", "0.3, 0.5, 0.7, 1.0", "Decorrelates trees by limiting candidate features"],
    ],
    [118, 150, CONTENT - 268], align=["L", "L", "L"]))
story.append(Spacer(1, 4))
story += h1("Appendix C. Metric definitions")
story.append(p(
    "For a test set of <i>n</i> observations with measured capacity <i>y</i> "
    "and predicted capacity <i>\u0177</i>:"))
story.append(bullet(
    "<b>R\u00b2</b> = 1 \u2212 (sum of squared residuals) / (total sum of "
    "squares). It is the fraction of the target's variance explained by the "
    "model, relative to predicting the test-set mean. A value of 1 is perfect; "
    "0 is equivalent to the mean predictor; negative values are worse than the "
    "mean."))
story.append(bullet(
    "<b>RMSE</b> = square root of the mean squared error. It has the same units "
    "as the target and penalises large errors more heavily than small ones, "
    "which is appropriate when a large miss is disproportionately costly."))
story.append(bullet(
    "<b>MAE</b> = mean of the absolute errors. It has the same units as the "
    "target and describes the average magnitude of a miss without extra weight "
    "on outliers. Comparing MAE with RMSE reveals whether errors are uniform or "
    "dominated by a few large cases."))
story.append(Spacer(1, 6))
story += h1("References")
refs = [
    "Breiman, L. (2001). Random forests. <i>Machine Learning</i>, 45(1), 5\u201332.",
    "Hoerl, A. E., and Kennard, R. W. (1970). Ridge regression: biased "
    "estimation for nonorthogonal problems. <i>Technometrics</i>, 12(1), "
    "55\u201367.",
    "Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. "
    "<i>Journal of Machine Learning Research</i>, 12, 2825\u20132830.",
    "Hastie, T., Tibshirani, R., and Friedman, J. (2009). <i>The Elements of "
    "Statistical Learning</i> (2nd ed.). Springer.",
]
for ref in refs:
    story.append(Paragraph(
        ref, ParagraphStyle("Ref", parent=BODY, fontSize=8.6, leading=12.4,
                            leftIndent=16, firstLineIndent=-16, spaceAfter=4)))
story.append(Spacer(1, 6))
story.append(Paragraph(
    "Dataset: the curated CO<sub>2</sub> capacity compilation supplied with the "
    "ChE442 project (52 source studies; DOI field retained in the raw data). "
    "All modelling results in this report were generated from that file by "
    "<i>co2_capture_ml_pipeline.py</i>.", SMALL))

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
doc.multiBuild(story, canvasmaker=NumberedCanvas)
print("Wrote", OUTPUT)

"""Build the FREUID 2026 technical report PDF with ReportLab.

The repository keeps a LaTeX source for organizer-facing review. This builder
is the deterministic local fallback used when a TeX toolchain is unavailable.
It intentionally writes only the requested PDF and never reads competition
images or labels.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "technical_report" / "freuid_technical_report.pdf"

NAVY = colors.HexColor("#14213D")
BLUE = colors.HexColor("#1F5E8C")
TEAL = colors.HexColor("#25877B")
INK = colors.HexColor("#18212B")
MUTED = colors.HexColor("#5D6875")
PALE = colors.HexColor("#EEF4F7")
PALE_BLUE = colors.HexColor("#E8F1F8")
PALE_GOLD = colors.HexColor("#FAF1D7")
RULE = colors.HexColor("#CFD8DE")


def _register_fonts() -> tuple[str, str, str, str]:
    """Prefer bundled/system DejaVu fonts while keeping a built-in fallback."""
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    bold_candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    mono_candidates = [
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    ]
    mono_bold_candidates = [
        Path("C:/Windows/Fonts/consolab.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    ]

    def first(paths: list[Path]) -> Path | None:
        return next((path for path in paths if path.is_file()), None)

    regular = first(candidates)
    bold = first(bold_candidates)
    mono = first(mono_candidates)
    mono_bold = first(mono_bold_candidates)
    if all((regular, bold, mono, mono_bold)):
        pdfmetrics.registerFont(TTFont("ReportSans", str(regular)))
        pdfmetrics.registerFont(TTFont("ReportSansBold", str(bold)))
        pdfmetrics.registerFont(TTFont("ReportMono", str(mono)))
        pdfmetrics.registerFont(TTFont("ReportMonoBold", str(mono_bold)))
        return "ReportSans", "ReportSansBold", "ReportMono", "ReportMonoBold"
    return "Helvetica", "Helvetica-Bold", "Courier", "Courier-Bold"


SANS, SANS_BOLD, MONO, MONO_BOLD = _register_fonts()


class ReportDocTemplate(BaseDocTemplate):
    """A restrained single-column technical-report page template."""

    def __init__(self, filename: str) -> None:
        super().__init__(
            filename,
            pagesize=A4,
            leftMargin=19 * mm,
            rightMargin=19 * mm,
            topMargin=20 * mm,
            bottomMargin=18 * mm,
            title="FREUID Challenge 2026: E024C Reproducibility Report",
            author="Davon Martono and collaborators",
            subject="Technical report for the FREUID Challenge 2026 selected method",
        )
        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="report-frame",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        self.addPageTemplates(PageTemplate(id="main", frames=[frame], onPageEnd=self._draw_page))

    def _draw_page(self, canvas, doc) -> None:  # noqa: ANN001
        canvas.saveState()
        width, height = A4
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.45)
        canvas.line(self.leftMargin, height - 13.5 * mm, width - self.rightMargin, height - 13.5 * mm)
        # A graphic running head stays stable even in Poppler installations
        # without Base-14 font substitutes.
        canvas.setStrokeColor(BLUE)
        canvas.setLineWidth(2.2)
        canvas.line(self.leftMargin, height - 13.5 * mm, self.leftMargin + 27 * mm, height - 13.5 * mm)
        canvas.setFillColor(TEAL)
        canvas.circle(width - self.rightMargin - 1.2 * mm, height - 13.5 * mm, 1.2 * mm, stroke=0, fill=1)
        canvas.line(self.leftMargin, 12.5 * mm, width - self.rightMargin, 12.5 * mm)
        canvas.setFont("Helvetica", 7.2)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(width - self.rightMargin, 8.8 * mm, f"Page {doc.page}")
        canvas.restoreState()


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName=SANS_BOLD,
            fontSize=25,
            leading=29,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=6 * mm,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontName=SANS,
            fontSize=11,
            leading=15,
            textColor=MUTED,
            spaceAfter=4 * mm,
        ),
        "eyebrow": ParagraphStyle(
            "Eyebrow",
            parent=base["Normal"],
            fontName=SANS_BOLD,
            fontSize=8,
            leading=10,
            tracking=1.2,
            textColor=TEAL,
            spaceAfter=2 * mm,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName=SANS_BOLD,
            fontSize=17,
            leading=21,
            textColor=NAVY,
            spaceBefore=4 * mm,
            spaceAfter=3 * mm,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName=SANS_BOLD,
            fontSize=11.5,
            leading=14,
            textColor=BLUE,
            spaceBefore=3.5 * mm,
            spaceAfter=1.5 * mm,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName=SANS,
            fontSize=9.15,
            leading=13.2,
            textColor=INK,
            alignment=TA_LEFT,
            spaceAfter=2.3 * mm,
            allowWidows=0,
            allowOrphans=0,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName=SANS,
            fontSize=7.8,
            leading=10.2,
            textColor=INK,
            spaceAfter=1.5 * mm,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["BodyText"],
            fontName=SANS,
            fontSize=7.5,
            leading=9.4,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceBefore=1 * mm,
            spaceAfter=2.5 * mm,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=base["BodyText"],
            fontName=SANS,
            fontSize=9,
            leading=12.8,
            textColor=INK,
            borderColor=TEAL,
            borderWidth=1,
            borderPadding=(8, 9, 8, 9),
            backColor=PALE,
            spaceBefore=2 * mm,
            spaceAfter=3 * mm,
        ),
        "formula": ParagraphStyle(
            "Formula",
            parent=base["BodyText"],
            fontName=MONO_BOLD,
            fontSize=8.2,
            leading=12,
            textColor=NAVY,
            alignment=TA_CENTER,
            borderColor=BLUE,
            borderWidth=0.7,
            borderPadding=(8, 8, 8, 8),
            backColor=PALE_BLUE,
            spaceBefore=2 * mm,
            spaceAfter=3 * mm,
        ),
        "code": ParagraphStyle(
            "Code",
            parent=base["Code"],
            fontName=MONO,
            fontSize=7.1,
            leading=9.4,
            textColor=INK,
            leftIndent=3 * mm,
            rightIndent=3 * mm,
            borderColor=RULE,
            borderWidth=0.5,
            borderPadding=(6, 7, 6, 7),
            backColor=colors.HexColor("#F7F9FA"),
            spaceBefore=1.5 * mm,
            spaceAfter=2.5 * mm,
        ),
        "table_head": ParagraphStyle(
            "TableHead",
            parent=base["BodyText"],
            fontName=SANS_BOLD,
            fontSize=7.5,
            leading=9,
            textColor=colors.white,
            alignment=TA_LEFT,
        ),
        "table": ParagraphStyle(
            "TableText",
            parent=base["BodyText"],
            fontName=SANS,
            fontSize=7.3,
            leading=9.2,
            textColor=INK,
            alignment=TA_LEFT,
        ),
        "table_num": ParagraphStyle(
            "TableNumber",
            parent=base["BodyText"],
            fontName=MONO,
            fontSize=6.8,
            leading=8.8,
            textColor=INK,
            alignment=TA_RIGHT,
        ),
        "hash": ParagraphStyle(
            "Hash",
            parent=base["BodyText"],
            fontName=MONO,
            fontSize=5.3,
            leading=7.2,
            textColor=INK,
            alignment=TA_LEFT,
        ),
        "ref": ParagraphStyle(
            "Reference",
            parent=base["BodyText"],
            fontName=SANS,
            fontSize=7.5,
            leading=10,
            textColor=INK,
            leftIndent=4 * mm,
            firstLineIndent=-4 * mm,
            spaceAfter=1.7 * mm,
        ),
    }


def P(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def section(title: str, s: dict[str, ParagraphStyle]) -> list:
    return [Spacer(1, 1.5 * mm), HRFlowable(width="100%", thickness=0.6, color=RULE), P(title, s["h1"])]


def subsection(title: str, s: dict[str, ParagraphStyle]) -> Paragraph:
    return P(title, s["h2"])


def report_table(
    rows: list[list[str]],
    widths: list[float],
    s: dict[str, ParagraphStyle],
    *,
    numeric_columns: set[int] | None = None,
    tiny_hash_column: int | None = None,
) -> Table:
    numeric_columns = numeric_columns or set()
    data: list[list[Paragraph]] = []
    for row_index, row in enumerate(rows):
        rendered: list[Paragraph] = []
        for col_index, value in enumerate(row):
            if row_index == 0:
                style = s["table_head"]
            elif tiny_hash_column == col_index:
                style = s["hash"]
            elif col_index in numeric_columns:
                style = s["table_num"]
            else:
                style = s["table"]
            rendered.append(P(value, style))
        data.append(rendered)
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, NAVY),
                ("LINEBELOW", (0, 1), (-1, -1), 0.35, RULE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8FA")]),
            ]
        )
    )
    return table


def build_story() -> list:
    s = _styles()
    story: list = []

    # Title page.
    story.extend(
        [
            Spacer(1, 18 * mm),
            P("TECHNICAL REPORT", s["eyebrow"]),
            P("FREUID Challenge 2026:<br/>Calibrated EfficientNetV2-S with Genuine Text/Code Patch Memories", s["title"]),
            P("Selected package: <b>E029_final_e024c_reproducibility_freeze</b><br/>Selected method: <b>E024C_text_code_patchcore</b>", s["subtitle"]),
            Spacer(1, 5 * mm),
            P("Davon Martono and collaborators<br/>July 13, 2026", s["body"]),
            Spacer(1, 9 * mm),
            P(
                "<b>Reproducibility status.</b> This report fixes the selected scoring behavior and records audited local evidence. "
                "It claims no private-test result. Public repository visibility, public distribution permission for derived assets, "
                "clean-clone verification, and full public Docker parity remain release gates tracked separately in the repository.",
                s["callout"],
            ),
            Spacer(1, 6 * mm),
            report_table(
                [
                    ["Item", "Frozen selection"],
                    ["Backbone", "Five-fold TorchVision EfficientNetV2-S"],
                    ["Anchor", "E017: calibrated E002 original + E005d original/crop95"],
                    ["Correction", "Genuine-only text/code PatchCore, cohort-ranked"],
                    ["Final blend", "0.95 anchor + 0.05 mean fold rank"],
                    ["Runtime contract", "Flat /data -> /submissions/submission.csv; CPU; no network"],
                ],
                [42 * mm, 126 * mm],
                s,
            ),
            PageBreak(),
        ]
    )

    # Abstract and compact contents.
    story.extend(section("Abstract", s))
    story.append(
        P(
            "We describe the selected FREUID Challenge 2026 system, <b>E024C_text_code_patchcore</b>. It combines a calibrated "
            "five-fold EfficientNetV2-S classification anchor with a small fold-local anomaly correction derived from genuine "
            "text-like and code-like document regions. The anchor combines E002 original-view predictions and E005d original/"
            "center-crop predictions through stored fold-specific Platt transforms. The correction scores E005d final-layer patches "
            "against genuine-only memories using nearest cosine distance, then applies average ranks across the complete inference "
            "cohort. Nested out-of-fold evaluation on 69,352 training examples produced FREUID error 0.03281090682004606, AuDET "
            "0.0070753891307253685, and APCER 0.057246055814904384 at approximately one percent BPCER. The 7,821-image public set "
            "is unlabeled, so only its score distribution and recorded Kaggle public score are reported. The complete no-network "
            "filesystem contract, immutable assets, cohort semantics, and known publication limitations are documented.",
            s["body"],
        )
    )
    story.append(subsection("Report map", s))
    story.append(
        report_table(
            [
                ["Section", "Scope"],
                ["1. Introduction", "Problem definition, metric orientation, selected contribution"],
                ["2. Method", "E005d, E017, patch memories, exact E024C formula"],
                ["3. Data", "Fixed folds, external sources, no-leakage statement"],
                ["4. Inference", "Two-pass cohort scoring and organizer filesystem contract"],
                ["5. Results", "Nested OOF evidence and unlabeled public diagnostics"],
                ["6. Reproducibility", "Assets, dependencies, Docker commands, hardware"],
                ["7. Limitations", "Cohort dependence, legal/publication gates, no private claims"],
            ],
            [41 * mm, 127 * mm],
            s,
        )
    )

    story.extend(section("1. Introduction", s))
    story.append(subsection("Problem definition", s))
    story.append(
        P(
            "FREUID is a document-image fraud-detection challenge. For each input image, a system emits one finite real-valued "
            "score; larger values mean stronger evidence of fraud. The organizer evaluates classification errors through the FREUID "
            "metric, AuDET, and APCER near a target BPCER operating point. Lower FREUID error, AuDET, and APCER are better. AUC is "
            "used here only as a secondary ranking diagnostic and is not substituted for the official objective [1].",
            s["body"],
        )
    )
    story.append(subsection("Selected contribution", s))
    story.append(
        P(
            "The selected method retains a strong calibrated classification ensemble at 95 percent weight and adds a deliberately "
            "small, localized anomaly component at 5 percent. The anomaly branch asks whether E005d feature patches from text-like "
            "or code-like regions are unusually far from fold-local genuine memories. This branch is rank-normalized over the entire "
            "inference cohort, making the population boundary part of the model definition. The design and its model assets predate "
            "this packaging audit; this report does not introduce a new architecture or change a learned parameter.",
            s["body"],
        )
    )
    story.append(
        P(
            "<b>Score direction:</b> higher is more fraud-like. <b>Post-blend clipping:</b> none. "
            "<b>Selected folds:</b> all five fixed folds, indexed 0 through 4.",
            s["callout"],
        )
    )

    story.extend(section("2. Method", s))
    story.append(subsection("2.1 E002 and E005d classifiers", s))
    story.append(
        P(
            "Both model families use the TorchVision EfficientNetV2-S architecture [2,3]. Each fold checkpoint contains a single "
            "fraud-logit head and is loaded strictly into an architecture instantiated without pretrained-weight downloads. Historical "
            "training initialized from TorchVision's ImageNet-1K EfficientNetV2-S weights [4]. E005d is the later E002-safe training "
            "variant; this release treats all saved best checkpoints as immutable inputs.",
            s["body"],
        )
    )
    story.append(
        report_table(
            [
                ["Stage", "Exact behavior"],
                ["Decode", "Pillow decode, then convert to RGB"],
                ["Original view", "Direct bilinear resize to 384 x 384"],
                ["E005d TTA view", "Centered 95% width/height crop, rounded dimensions, integer offsets"],
                ["Normalization", "mean = (0.485, 0.456, 0.406); std = (0.229, 0.224, 0.225)"],
                ["Output", "One fraud logit, transformed to probability before calibration"],
            ],
            [43 * mm, 125 * mm],
            s,
        )
    )
    story.append(subsection("2.2 E017 calibrated TTA anchor", s))
    story.append(
        P(
            "For fold <i>f</i>, E002 scores only the original image. E005d scores both the original view and the 0.95 center crop; "
            "those two E005d probabilities are averaged before calibration. Stored fold-specific Platt transforms [5] are applied "
            "to the E002 original score and to the E005d two-view average. The calibrated branches are then averaged. The test-time "
            "anchor is the mean of the five fold anchors. Letterbox and horizontal-flip probes are not selected dependencies.",
            s["body"],
        )
    )
    story.append(
        P(
            "A_f(i) = 0.5 * [ P_E002,f(s_E002,orig,f(i)) + P_E005d,f(0.5 * (s_E005d,orig,f(i) + s_E005d,crop95,f(i))) ]<br/>"
            "E017_anchor(i) = mean over f = 0..4 of A_f(i)",
            s["formula"],
        )
    )
    story.append(subsection("2.3 Genuine text/code patch memories", s))
    story.append(
        P(
            "A feature hook reads <font name='" + MONO + "'>model.features</font> from the fold-matched E005d network before global "
            "average pooling. At 384 pixels the native tensor is [B, 1280, 12, 12]. Adaptive average pooling produces an 8 x 8 grid, "
            "yielding 64 float32 patches of dimension 1,280 per image. The deterministic <font name='" + MONO + "'>position_grid_v1</font> "
            "mapping selects 12 text-like positions and 4 code-like positions.",
            s["body"],
        )
    )
    story.append(
        P(
            "For each fold and category, the frozen memory contains 16,666 float32 rows of dimension 1,280. Memories were built only "
            "from genuine images in that fold's training partition, using seed 42. Query patches and memory rows are L2-normalized "
            "with epsilon 1e-12. The nearest cosine distance is d(q) = 1 - max_m(q dot m).",
            s["body"],
        )
    )
    story.append(
        P(
            "The historical <b>top5</b> name means the mean of the largest five percent of patch distances, not five patches. "
            "For category c: k_c = max(1, ceil(0.05 * number_of_selected_patches_c)). Because E024C uses 12 text positions and "
            "4 code positions, k_c equals 1 in both branches. Each category therefore contributes its maximum nearest-memory "
            "distance; the fold component is max(text score, code score).",
            s["callout"],
        )
    )
    story.append(subsection("2.4 Cohort ranks and exact E024C score", s))
    story.append(
        P(
            "For a cohort of n images, each fold's patch component is ranked with pandas average tie handling [6]. Normalized rank "
            "is (average_rank - 1) / (n - 1). Ranks are computed only after every image has a component score; batch-local ranking "
            "would change the method. The five normalized fold ranks are averaged.",
            s["body"],
        )
    )
    story.append(
        P(
            "E024C(i) = 0.95 * E017_anchor(i) + 0.05 * mean_f(average_cohort_rank_f(max(text_f(i), code_f(i))))<br/>"
            "No post-blend clipping. Float32 patch scoring. Higher score = more fraudulent.",
            s["formula"],
        )
    )

    story.extend(section("3. Data and Validation", s))
    story.append(subsection("3.1 Competition data", s))
    story.append(
        P(
            "The audited training metadata contain 69,352 images: 29,347 fraudulent and 40,005 genuine. The available public-test "
            "directory contains 7,821 unlabeled images. Competition images and labels are not redistributed in the package. A "
            "historical leaderboard stub also contains 134,997 zero placeholders for rows that were not available at public-test "
            "time; those placeholders are not predictions and are not interpreted as private performance.",
            s["body"],
        )
    )
    story.append(subsection("3.2 Fixed nested OOF validation and leakage control", s))
    story.append(
        P(
            "Validation uses five fixed leave-one-type-out folds. Every out-of-fold row is scored only by the classifier checkpoints "
            "and genuine memories associated with its held-out fold. No held-out image enters that fold's memory, no fraud image is "
            "used to construct a genuine memory, and no public or private label is consumed by inference. This nested construction "
            "prevents a query image from serving as its own nearest-memory neighbor and keeps fold calibration out of the evaluation "
            "partition.",
            s["body"],
        )
    )
    story.append(subsection("3.3 External sources", s))
    story.append(
        P(
            "The only external training resource in the selected lineage is ImageNet-1K initialization distributed through "
            "TorchVision for EfficientNetV2-S [2-4]. E002 and E005d were subsequently trained on the competition training set. "
            "Sunlight/CueNet, SAM-family probes, broad E024B memory categories, and unrelated experimental caches are not selected "
            "runtime dependencies. The report source is based on the organizer's CC0 starter skeleton; included project code is "
            "Apache-2.0, while third-party software retains its own licenses.",
            s["body"],
        )
    )

    story.extend(section("4. Inference", s))
    story.append(subsection("4.1 Organizer filesystem contract", s))
    story.append(
        report_table(
            [
                ["Contract item", "Required behavior"],
                ["Interface", "Container default executable; no HTTP service and no arguments"],
                ["Input", "Read-only flat /data; direct regular files only; no CSV or manifest"],
                ["Extensions", ".jpeg, .jpg, .png, .webp, .bmp, .tif, .tiff; case-insensitive"],
                ["ID", "Filename stem; duplicate stems are rejected"],
                ["Output", "/submissions/submission.csv with exact header id,label"],
                ["Failure", "Nonzero exit; corrupt supported images and empty input fail closed"],
                ["Isolation", "No network; no writes outside /submissions; CPU must work"],
            ],
            [38 * mm, 130 * mm],
            s,
        )
    )
    story.append(subsection("4.2 Deterministic two-pass scoring", s))
    story.append(
        P(
            "Pass 1 discovers supported files non-recursively, rejects duplicate stems, sorts deterministically, verifies all assets, "
            "and computes compact E017 plus five fold text/code components. High-dimensional patch tensors are not retained across "
            "the cohort. Pass 2 applies average ranks to each complete fold component vector, averages folds, blends E024C, validates "
            "finite scores, and atomically renames a temporary CSV inside /submissions to the final path. Unsupported regular files "
            "and subdirectories are ignored; corrupt supported images are not silently skipped.",
            s["body"],
        )
    )
    story.append(subsection("4.3 Public/private cohort boundary", s))
    story.append(
        P(
            "E024C is cohort-dependent. The frozen public scores were ranked over exactly the 7,821 public images. Once the complete "
            "private cohort is released, the container must rank all and only private images together. A separate merge utility then "
            "preserves every frozen public value and replaces only private rows in official sample order. Public and private IDs must "
            "be disjoint. Combining the populations would change public scores and is not the declared frozen procedure.",
            s["callout"],
        )
    )

    story.extend(section("5. Results", s))
    story.append(subsection("5.1 Nested out-of-fold evaluation", s))
    story.append(
        report_table(
            [
                ["Metric (lower is better except AUC)", "E017 anchor", "E024C selected"],
                ["FREUID error", "0.03410138654934791", "0.03281090682004606"],
                ["AuDET", "not separately recorded", "0.0070753891307253685"],
                ["APCER near 1% BPCER", "0.05935870787474018", "0.057246055814904384"],
                ["Realized BPCER", "not separately recorded", "0.009998750156230472"],
                ["AUC (secondary)", "not separately recorded", "0.9929226296537447"],
                ["Recorded threshold", "not separately recorded", "0.4362310474500543"],
            ],
            [68 * mm, 50 * mm, 50 * mm],
            s,
            numeric_columns={1, 2},
        )
    )
    story.append(
        P(
            "Compared with E017, E024C improves the nested OOF FREUID error by 0.0012904797293018522 and reduces APCER by "
            "0.0021126520598357956 at the recorded operating point. The experiment also recovered 66 anchor false negatives while "
            "introducing 4 new false negatives. These are validation findings, not private leaderboard claims.",
            s["body"],
        )
    )
    story.append(subsection("5.2 Unlabeled public diagnostics", s))
    story.append(
        report_table(
            [
                ["Statistic", "E024C score"],
                ["Minimum", "0.0071071363864038005"],
                ["1st percentile", "0.009530296639680653"],
                ["5th percentile", "0.011664334352568046"],
                ["10th percentile", "0.013335277156463194"],
                ["Median", "0.26192547221630375"],
                ["Mean", "0.47304879149120704"],
                ["Standard deviation", "0.45753397908072013"],
                ["90th percentile", "0.9893717982544474"],
                ["95th percentile", "0.991387056817357"],
                ["99th percentile", "0.9925463790147965"],
                ["Maximum", "0.9965921245652748"],
            ],
            [83 * mm, 85 * mm],
            s,
            numeric_columns={1},
        )
    )
    story.append(
        P(
            "Pearson correlation with the E017 public anchor is 0.9998631819439937; Spearman correlation is 0.9140351680203177. "
            "The selected public stub was submitted on 2026-07-04 17:16:02.173000 under Kaggle reference 54337521 and recorded "
            "public score 0.16613. Because the public set is unlabeled, no public FREUID/AuDET/APCER value is inferred. No private "
            "score is claimed.",
            s["body"],
        )
    )
    story.append(subsection("5.3 Alternatives not selected", s))
    story.append(
        P(
            "The repository evaluated broader category memories, multi-scale text/code variants, fraud prototypes, selective gates, "
            "and additional fine-tuning. These methods are useful provenance but do not define E024C and are excluded from the "
            "organizer runtime. The selected blend remains the E017 anchor plus the genuine text/code correction described above.",
            s["body"],
        )
    )

    story.extend(section("6. Reproducibility", s))
    story.append(subsection("6.1 Frozen asset package", s))
    story.append(
        P(
            "The local package contains 16 runtime assets totaling 1,669,510,714 bytes: ten byte-copied checkpoints, five lossless "
            "text/code-only memories, and one trimmed calibration JSON. Deep schema validation and torch.equal round-trip checks "
            "passed for all reduced memory tensors. The table below is the human-readable summary; machine-readable manifests are "
            "authoritative.",
            s["body"],
        )
    )
    checkpoint_rows = [
        ["Asset", "Bytes", "SHA-256"],
        ["E002 fold 0", "81,617,218", "6d7bd7081d6dfd642ba15fa39bd07bc827ad207e4d96985a40bc3a2cc766097b"],
        ["E002 fold 1", "81,617,218", "5017351433cab146116b5fc82e4ad1b7409a8c824c21bfeaad0df3b482e01c2a"],
        ["E002 fold 2", "81,617,218", "b9ca09f0975cd17ccc39a9a51f7e8cae60d8b4b8f9c55f0e70e2fe2ea54d6687"],
        ["E002 fold 3", "81,617,218", "9a2470a2a6bb5d9c3e777657ce296e7b4035b828df06be057ccfb6e0d6651d9c"],
        ["E002 fold 4", "81,617,218", "142abc85729fcd3cb0ac069671abd96bed77c0f3409e8e7eeffd04b230dc4cf7"],
        ["E005d fold 0", "81,621,990", "00f5d24c11ee2a78afd4a965d45d7d13358d4279d260f037298bf31fc058cb77"],
        ["E005d fold 1", "81,621,990", "d0324aa32babeee6f5765f1e524a5b659a56479849ab3d193cc54fa03c9c63d0"],
        ["E005d fold 2", "81,621,990", "defa818149407591cb2f04a1aa8e1c3c6afc7f137f54e398767715f17478c682"],
        ["E005d fold 3", "81,621,990", "ece0fc4ab83df6143174785a2acdaeea7102dd80ed7d6ff3f403e359fc0a3256"],
        ["E005d fold 4", "81,621,990", "345277796f595aff4d4263c0b265fb222c34c00d1ee60e76072b168aa34952a0"],
    ]
    story.append(report_table(checkpoint_rows, [31 * mm, 23 * mm, 114 * mm], s, numeric_columns={1}, tiny_hash_column=2))
    memory_rows = [
        ["Asset", "Bytes", "SHA-256"],
        ["Memory fold 0", "170,662,605", "9857f4816fc98de5b05a07a84ec8c9a05f5e2f6a8c9031dbeccf1e13963225c2"],
        ["Memory fold 1", "170,662,605", "ac760cf247081240cc9d3fd11f71b6c0a656ab47694c7d8338f5174d28987ec6"],
        ["Memory fold 2", "170,662,605", "1769f12fcb249233c130493cc4a04218f253de192d7c744ddf203f4bf1e62698"],
        ["Memory fold 3", "170,662,605", "48aab9ef40ec58859d126504ea1523bd81802e4a7ad37d7a96b6a572f27a2f7b"],
        ["Memory fold 4", "170,662,605", "d1ee87eaede20e996ca1044523b2e8ce088da88c8c2c05dab10029180180eea5"],
        ["E017 calibration", "1,649", "ac403db4452cc6f3ad4569d78a7be793cf8deddbe4697d76e5ebb24567555763"],
    ]
    story.append(report_table(memory_rows, [31 * mm, 23 * mm, 114 * mm], s, numeric_columns={1}, tiny_hash_column=2))
    story.append(subsection("6.2 Environment and Docker image", s))
    story.append(
        report_table(
            [
                ["Layer", "Pinned definition"],
                ["Base", "python:3.10.18-slim-bookworm; linux/amd64 manifest sha256:b4d66d07136c546f1765eae2bfcce9a64fa95f37c717c02bedd06d0476d1dbbd"],
                ["Python stack", "Python 3.10.18; torch 2.5.1+cpu; torchvision 0.20.1+cpu"],
                ["Numerics/I/O", "NumPy 2.0.1; pandas 2.3.2; Pillow 10.4.0"],
                ["Runtime user", "Non-root; assets and source are read-only image layers"],
                ["Network", "No runtime download or network dependency"],
                ["Writable paths", "Only /submissions; HOME, TMP and framework caches redirected there"],
            ],
            [38 * mm, 130 * mm],
            s,
        )
    )
    story.append(
        P(
            "The dependency lock includes transitive hashes. Image ID, compressed image size, startup time, peak resident memory, "
            "and full-public Docker runtime are empirical build/run outputs and are recorded in reproducibility/DOCKER_VERIFICATION.md "
            "rather than estimated here. The official page states no time or memory limit, so this report invents none.",
            s["body"],
        )
    )
    story.append(subsection("6.3 Hardware evidence", s))
    story.append(
        P(
            "Historical training and public inference ran on an AMD Ryzen 9 6900HS (8 cores, 16 threads), 31.24 GiB RAM, and an "
            "NVIDIA GeForce RTX 3070 Ti Laptop GPU with 8,192 MiB. A historical E024C feature run recorded about 1.9201 GiB peak "
            "GPU allocation. The organizer command does not request a GPU, so the packaged image uses CPU wheels and must complete "
            "on CPU. Optional CUDA comparisons, when available outside this CPU image, are parity measurements only and do not alter "
            "the scoring definition.",
            s["body"],
        )
    )
    story.append(subsection("6.4 Reproduction commands", s))
    story.append(
        Preformatted(
            "python scripts/verify_assets.py\n"
            "python scripts/verify_frozen_manifest.py\n"
            "docker build --pull=false -t freuid-repro:local .\n\n"
            "docker run --rm --read-only --network none \\\n"
            "  -v /absolute/path/to/flat/images:/data:ro \\\n"
            "  -v /absolute/path/to/out:/submissions \\\n"
            "  freuid-repro:local\n\n"
            "python scripts/validate_submission.py \\\n"
            "  --images /absolute/path/to/flat/images \\\n"
            "  --submission /absolute/path/to/out/submission.csv",
            s["code"],
        )
    )
    story.append(
        P(
            "For public parity, mount exactly the complete 7,821-image public cohort, join the generated CSV to the frozen reference "
            "by ID, and require a maximum absolute score difference of at most 1e-6. The tolerance must not be silently relaxed. "
            "Two independent runs must also be byte-identical. The clean-clone and current live parity outcomes are reported in the "
            "repository verification records.",
            s["body"],
        )
    )

    story.extend(section("7. Limitations and Freeze Status", s))
    story.append(
        P(
            "The patch correction is cohort-dependent: adding or removing an image changes rank normalization. Public and private "
            "cohorts therefore require explicit separation, and a one-image smoke run cannot validate production ranks. The memory "
            "branch stores derived features of genuine competition images, so publication and redistribution permission must be "
            "resolved. The selected checkpoints also inherit TorchVision/ImageNet provenance that must remain disclosed.",
            s["body"],
        )
    )
    story.append(
        P(
            "At report generation, the configured Git remote is private and the audited baseline commit predates the complete E024C "
            "package. A public immutable commit and public immutable asset delivery are mandatory organizer requirements. Accordingly, "
            "local reproducibility evidence does not justify a reproducibility-ready claim. The release decision remains "
            "<b>blocked_git_publication_issue</b> unless a later verification record documents a different, more direct mandatory "
            "failure. No Git visibility change, Kaggle submission, or discussion post is performed by this package.",
            s["callout"],
        )
    )

    story.extend(section("8. Conclusion", s))
    story.append(
        P(
            "E024C improves nested OOF FREUID error over E017 while preserving the calibrated classifier anchor at 95 percent weight. "
            "Its additional signal is deliberately constrained to fold-local genuine text/code memories and deterministic full-cohort "
            "ranks. The score direction, preprocessing, calibration, feature hook, memory distance, tie handling, fold averaging, and "
            "final blend are fixed in this report. A compliant release additionally requires a public frozen commit, public asset "
            "availability with permission, and successful clean-clone offline Docker parity; no private-test performance is claimed.",
            s["body"],
        )
    )

    story.extend(section("References", s))
    refs = [
        "[1] Microblink. FREUID Challenge 2026 Reproducibility Requirements. https://freuid2026.microblink.com/reproducibility.html (accessed 2026-07-13 Asia/Taipei / 2026-07-12 UTC).",
        "[2] PyTorch Core Team. TorchVision. https://github.com/pytorch/vision (EfficientNetV2-S implementation and pretrained-weight definition).",
        "[3] M. Tan and Q. V. Le. EfficientNetV2: Smaller Models and Faster Training. ICML, 2021, pp. 10096-10106.",
        "[4] J. Deng et al. ImageNet: A Large-Scale Hierarchical Image Database. CVPR, 2009, pp. 248-255.",
        "[5] J. C. Platt. Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. Advances in Large Margin Classifiers, 1999, pp. 61-74.",
        "[6] W. McKinney. Data Structures for Statistical Computing in Python. Proceedings of the 9th Python in Science Conference, 2010, pp. 56-61.",
        "[7] K. Roth et al. Towards Total Recall in Industrial Anomaly Detection. CVPR, 2022, pp. 14318-14328.",
        "[8] A. Paszke et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32, 2019.",
    ]
    for reference in refs:
        story.append(P(reference, s["ref"]))
    story.append(Spacer(1, 4 * mm))
    story.append(P("End of report", ParagraphStyle("End", parent=s["caption"], textColor=TEAL)))
    return story


def build_pdf(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = ReportDocTemplate(str(output))
    doc.build(build_story())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build_pdf(args.output)
    print(f"wrote={args.output}")
    print(f"bytes={args.output.stat().st_size}")
    print(f"sha256={sha256(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

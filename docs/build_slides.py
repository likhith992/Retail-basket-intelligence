"""
Build the S9 presentation deck: docs/slides.pptx

Run from the repository root (requires python-pptx, in requirements.txt):

    python docs/build_slides.py

The deck is 12 slides (16:9) with speaker notes on every slide carrying
the narration cue, demo action and planned timing for the 10-minute live
presentation. All numbers are the measured full-UCI results recorded in
docs/report.md / .planning/STATE.md; synthetic-fixture numbers are
labelled synthetic on the slide.
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parent / "slides.pptx"

NAVY = RGBColor(0x1F, 0x35, 0x56)
TEAL = RGBColor(0x0E, 0x7C, 0x7B)
ORANGE = RGBColor(0xE6, 0x7E, 0x22)
LIGHT = RGBColor(0xF2, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x24, 0x2B, 0x33)
GREY = RGBColor(0x5A, 0x6B, 0x7B)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
prs.core_properties.title = "Retail Basket Intelligence — BCS586 Mini Project"
prs.core_properties.author = "S B Adhya (4JK24CS103), Likhith M Shetty, Pragathi M Prabhu, Khushi K Kantaria"
prs.core_properties.subject = "Time-aware, explainable market basket analysis"

SLIDE_NO = [0]


def _rect(slide, left, top, width, height, fill, shape=MSO_SHAPE.RECTANGLE):
    box = slide.shapes.add_shape(shape, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.fill.background()
    box.shadow.inherit = False
    return box


def _text(slide, left, top, width, height, text, size=18, bold=False,
          color=DARK, align=PP_ALIGN.LEFT, italic=False):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
        run.font.name = "Calibri"
    return box


def _bullets(slide, items, left, top, width, height, size=20, gap=10):
    """items: list of str, or (text, level) tuples. Level 1 indents + shrinks."""
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            text, level = item
        else:
            text, level = item, 0
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap if level == 0 else 4)
        p.level = 0
        indent = "      " if level else "•  "
        run = p.add_run()
        run.text = f"{indent}{text}"
        run.font.size = Pt(size if level == 0 else size - 3)
        run.font.bold = level == 0 and text.startswith(("DATA", "MINING", "REC", "EVAL"))
        run.font.color.rgb = DARK
        run.font.name = "Calibri"
    return box


def _table(slide, left, top, width, height, data, col_widths, font_size=15):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    for j, w in enumerate(col_widths):
        table.columns[j].width = Inches(w)
    for i, row in enumerate(data):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.09)
            cell.margin_right = Inches(0.09)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            if i == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
            elif i % 2 == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = LIGHT
            else:
                cell.fill.solid(); cell.fill.fore_color.rgb = WHITE
            tf = cell.text_frame
            tf.word_wrap = True
            tf.clear()
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = str(value)
            run.font.size = Pt(font_size)
            run.font.bold = i == 0
            run.font.color.rgb = WHITE if i == 0 else DARK
            run.font.name = "Calibri"
    return shape


def _notes(slide, text):
    slide.notes_slide.placeholders[1].text_frame.text = text


def new_slide(title, notes):
    SLIDE_NO[0] += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _rect(slide, 0, 0, 13.333, 7.5, LIGHT)
    _rect(slide, 0, 0, 13.333, 1.0, NAVY)
    _text(slide, 0.5, 0.22, 11.5, 0.6, title, size=27, bold=True, color=WHITE)
    _text(slide, 0.5, 7.08, 8.0, 0.3, "Retail Basket Intelligence  ·  BCS586 Mini Project",
          size=11, color=GREY)
    _text(slide, 12.3, 7.02, 0.6, 0.35, str(SLIDE_NO[0]), size=13, bold=True,
          color=GREY, align=PP_ALIGN.RIGHT)
    _notes(slide, notes)
    return slide


def stat_card(slide, left, top, value, label, color=TEAL):
    box = _rect(slide, left, top, 2.9, 1.45, WHITE, MSO_SHAPE.ROUNDED_RECTANGLE)
    box.line.color.rgb = color
    box.line.width = Pt(2.25)
    _text(slide, left + 0.15, top + 0.12, 2.6, 0.6, value, size=30, bold=True,
          color=color, align=PP_ALIGN.CENTER)
    _text(slide, left + 0.15, top + 0.8, 2.6, 0.5, label, size=13, color=GREY,
          align=PP_ALIGN.CENTER)


# ---------------------------------------------------------------------------
# 1 — Title
# ---------------------------------------------------------------------------
SLIDE_NO[0] += 1
s = prs.slides.add_slide(prs.slide_layouts[6])
_rect(s, 0, 0, 13.333, 7.5, NAVY)
_rect(s, 0, 5.55, 13.333, 0.12, ORANGE)
_text(s, 0.7, 0.9, 11.9, 1.6, "Retail Basket Intelligence", size=48, bold=True, color=WHITE)
_text(s, 0.7, 2.3, 11.9, 0.8, "Time-Aware and Explainable Market Basket Analysis",
      size=26, color=RGBColor(0xBF, 0xD9, 0xE8))
_text(s, 0.7, 3.35, 11.9, 1.2,
      "Discover what sells together  ·  Track whether patterns endure  ·  "
      "Explain every recommendation  ·  Prove it beats popularity",
      size=18, color=WHITE)
_text(s, 0.7, 5.9, 11.9, 1.3,
      "BCS586 Mini Project  ·  AJ Institute of Engineering & Technology, Mangaluru\n"
      "Likhith M Shetty (4JK24CS063)  ·  Pragathi M Prabhu (4JK24CS082)  ·  "
      "Khushi K Kantaria (4JK24CS056)  ·  S B Adhya (4JK24CS103)",
      size=15, color=RGBColor(0xBF, 0xD9, 0xE8))
_notes(s, "0:00 — Introduce the team and one-line promise: rules with evidence, "
          "lifecycles over time, explained recommendations, honest evaluation. "
          "Full script: docs/demo_rehearsal.md.")

# ---------------------------------------------------------------------------
# 2 — Problem
# ---------------------------------------------------------------------------
s = new_slide("Why this project? The four questions retailers can’t answer",
              "0:30 — Totals don’t answer these. Existing tools stop at rule lists, hard-code one dataset, and never validate recommendations. That gap is our scope.")
_bullets(s, [
    "Which products are bought together — and how strong is the evidence?",
    "Is a pattern a durable habit, a fading fad, or a seasonal spike?",
    "Given this cart, what should we suggest next — and why?",
    "Do suggestions actually predict future baskets better than pushing best-sellers?",
    ("Typical tools: list rules for one fixed file, no time context, no proof. "
     "We built all four answers into one dashboard.", 1),
], 0.6, 1.5, 12.1, 4.6, size=23, gap=16)

# ---------------------------------------------------------------------------
# 3 — Six capabilities
# ---------------------------------------------------------------------------
s = new_slide("What we built: six capabilities, one pipeline",
              "1:00 — Map each box to a requirement ID. Everything shipped in v1; out-of-scope items (personalisation, forecasting, real-time mining, significance screening) are NOT built — future scope only, never demoed (S10 honesty pass). DATA-01 'generic mapping' was verified on UCI headers + synthetic alias fixtures, not on arbitrary retailer files.")
caps = [
    ("DATA-01", "Generic column mapping\nretail CSV/Excel → standard fields"),
    ("DATA-02", "Cleaning pipeline\nwith before/after counts"),
    ("MINING-01", "Static Apriori rules\nsupport · confidence · lift"),
    ("MINING-02", "Time-aware labels\nstable/emerging/fading/seasonal"),
    ("REC-01", "Explainable recommender\nranked + reasons + fallback"),
    ("EVAL-01", "Time-split hit rate\nvs popularity baseline"),
]
for i, (code, desc) in enumerate(caps):
    left = 0.6 + (i % 3) * 4.18
    top = 1.45 + (i // 3) * 2.45
    box = _rect(s, left, top, 3.9, 2.1, WHITE, MSO_SHAPE.ROUNDED_RECTANGLE)
    box.line.color.rgb = TEAL if i % 2 == 0 else NAVY
    box.line.width = Pt(2.25)
    _text(s, left + 0.25, top + 0.22, 3.4, 0.5, code, size=21, bold=True,
          color=TEAL if i % 2 == 0 else NAVY)
    _text(s, left + 0.25, top + 0.85, 3.4, 1.1, desc, size=16, color=DARK)

# ---------------------------------------------------------------------------
# 4 — Dataset & cleaning
# ---------------------------------------------------------------------------
s = new_slide("Dataset & cleaning: 541,909 lines in, 524,878 trustworthy rows out",
              "1:30 → 2:00 live demo: tick bundled UCI, Apply mapping here if time is short; otherwise narrate these measured numbers. Caveat to say out loud: one basket has 80,995 units of item 23843 — quantity rankings need the baskets/revenue columns too.")
_table(s, 0.6, 1.45, 7.4, 3.4, [
    ["Cleaning step", "Removed", "Remaining"],
    ["Raw UCI file", "—", "541,909"],
    ["Missing required keys", "0", "541,909"],
    ["Cancelled invoices (C…)", "9,288", "532,621"],
    ["Non-positive qty / price", "2,517", "530,104"],
    ["Exact duplicates", "5,226", "524,878"],
], [3.1, 1.7, 2.6], font_size=17)
_bullets(s, [
    "UCI Online Retail (Dataset 352) — UK gift retailer, Dec 2010–Dec 2011",
    "StockCode is the product key; most-frequent Description is the display label",
    "Generic mapping: SKU/Qty/Date/Price headers auto-suggested — not UCI-locked",
    ("Caveat: bulk lines skew unit totals (item 23843: 80,995 units, 1 basket) — "
     "Explore also ranks by baskets & revenue", 1),
], 8.4, 1.5, 4.3, 4.2, size=17, gap=12)
stat_card(s, 0.6, 5.3, "3,922", "distinct products after cleaning")
stat_card(s, 3.75, 5.3, "3,476", "pass frequency filter (≥5 baskets)")
stat_card(s, 6.9, 5.3, "19,944", "baskets in the mining matrix")

# ---------------------------------------------------------------------------
# 5 — Architecture
# ---------------------------------------------------------------------------
s = new_slide("How it works: one cleaned dataset feeds every analysis",
              "Explain left→right once. Emphasise contracts between modules and that the dashboard cleans once, shares via session state, and only mines on button clicks (lazy + cached).")
steps = ["Upload\nCSV/Excel", "Map\ncolumns", "Clean", "Basket\nmatrix"]
for i, label in enumerate(steps):
    left = 0.6 + i * 3.15
    box = _rect(s, left, 1.6, 2.75, 1.25, NAVY, MSO_SHAPE.ROUNDED_RECTANGLE)
    _text(s, left + 0.1, 1.92, 2.55, 0.7, label, size=19, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    if i < 3:
        arr = _rect(s, left + 2.78, 2.0, 0.34, 0.4, ORANGE, MSO_SHAPE.RIGHT_ARROW)
        arr.line.fill.background()
outs = [
    ("Static Apriori\n+ FP-Growth option", "Rules tab"),
    ("Window mining +\nlifecycle labels", "Time Compare tab"),
    ("Recommend:\nmatch · rank · explain", "Recommend tab"),
    ("Time-split\nhit-rate evaluation", "Evaluation tab"),
]
for i, (label, tab) in enumerate(outs):
    left = 0.6 + i * 3.15
    box = _rect(s, left, 3.6, 2.75, 1.5, TEAL, MSO_SHAPE.ROUNDED_RECTANGLE)
    _text(s, left + 0.1, 3.78, 2.55, 0.9, label, size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    _text(s, left + 0.1, 4.72, 2.55, 0.35, tab, size=13, color=WHITE, align=PP_ALIGN.CENTER, italic=True)
_bullets(s, [
    "Contracts first: rule schema, recommender contract, UI contract — modules connect without rewrites",
    "Lazy + cached: nothing mines on load; Mine/buttons trigger cached pipelines (Streamlit reruns constantly)",
], 0.6, 5.5, 12.1, 1.4, size=17, gap=8)

# ---------------------------------------------------------------------------
# 6 — Static rules
# ---------------------------------------------------------------------------
s = new_slide("Static mining: 62 rules — the Regency teacups run the show",
              "2:00→4:00 live: bundled tick → Apply → sidebar Mine → this table is the top of the Rules tab. Say lift 18.39 = co-occurrence 18x chance; support 0.027 ≈ 540 of 19,944 baskets, so it is not a fluke. Association, not causation.")
_table(s, 0.6, 1.45, 9.2, 3.0, [
    ["Antecedent → Consequent", "Support", "Conf.", "Lift"],
    ["22698 PINK teacup → 22697 GREEN + 22699 ROSES", "0.027", "0.71", "18.39"],
    ["22698 + 22699 → 22697 GREEN", "0.027", "0.90", "17.81"],
    ["22698 PINK → 22697 GREEN", "0.032", "0.83", "16.27"],
], [5.2, 1.3, 1.2, 1.5], font_size=16)
_bullets(s, [
    "Defaults: support ≥ 0.02 · confidence ≥ 0.5 · lift ≥ 1 · max_len 3 (sidebar sliders)",
    "Mining step < 1 s on 19,944 × 3,476 matrix; CSV download in the tab",
    ("FP-Growth measured slower here (2.2× static) with identical output — "
     "Apriori stays default, FP-Growth selectable in Evaluation", 1),
], 10.15, 1.5, 2.6, 3.4, size=15, gap=10)
stat_card(s, 0.6, 5.2, "62", "rules at defaults")
stat_card(s, 3.75, 5.2, "18.39", "max lift (teacup family)")
stat_card(s, 6.9, 5.2, "0.027", "support of the top rule ≈540 baskets")

# ---------------------------------------------------------------------------
# 7 — Time-aware
# ---------------------------------------------------------------------------
s = new_slide("Time-aware: only 5 of 1,286 rules are labelled stable",
              "5:00 live: Time Compare → tick precomputed store → Run (instant). Say clearly: this is the labelled P7 snapshot of bundled UCI, loaded from JSON — not mined from an upload. Definitions: stable = at least 9 of 12 windows incl. both ends (S10 audit: only 3 of the 5 stable rules appear in ALL 12 windows; 2 appear in 9 — do not say '5 in every window'); emerging/fading by endpoints; seasonal = residual.")
labels = [("Stable", 5, TEAL), ("Emerging", 89, RGBColor(0x2E, 0x86, 0xAB)),
          ("Fading", 57, ORANGE), ("Seasonal", 1135, GREY)]
for i, (name, count, color) in enumerate(labels):
    top = 1.7 + i * 0.95
    _text(s, 0.6, top + 0.05, 1.9, 0.45, name, size=19, bold=True, color=DARK)
    width = max(0.25, 6.8 * count / 1135)
    _rect(s, 2.6, top, width, 0.52, color)
    _text(s, 2.6 + width + 0.18, top + 0.02, 1.4, 0.5, f"{count:,}", size=19, bold=True, color=color)
_bullets(s, [
    "12 equal-length windows · 1,122–3,017 baskets each · 2,046 rule-window rows",
    "Rules matched across windows by antecedent+consequent; undersized windows excluded",
    ("Headline: most co-purchase patterns are NOT year-round habits — "
     "yearly-average rules mislead assortment decisions", 1),
    ("Precision (S10): of the 5 stable rules, just 3 appear in all 12 windows — "
     "the other 2 appear in 9", 1),
], 0.6, 5.55, 12.1, 1.5, size=18, gap=8)

# ---------------------------------------------------------------------------
# 8 — Recommender
# ---------------------------------------------------------------------------
s = new_slide("Recommender: every suggestion carries its reason",
              "6:30 live: cart 22698 → 22697/22699 with the lift-18.39 sentence; then cart POST → popularity fallback (flagged, metrics shown as —). Stress: full antecedent must be in cart; cart items never re-suggested.")
box = _rect(s, 0.6, 1.5, 12.1, 1.7, WHITE, MSO_SHAPE.ROUNDED_RECTANGLE)
box.line.color.rgb = TEAL; box.line.width = Pt(2.5)
_text(s, 0.9, 1.72, 11.5, 0.4, "Cart {22698 PINK REGENCY TEACUP AND SAUCER}  →", size=17, bold=True, color=NAVY)
_text(s, 0.9, 2.2, 11.5, 0.8,
      "“Because 22698 are in your cart, we suggest 22697, 22699. "
      "Support: 0.027, Confidence: 0.707, Lift: 18.39.”",
      size=20, italic=True, color=DARK)
_bullets(s, [
    "Match: whole antecedent in cart · Rank: lift, then confidence · Explain: verbatim contract sentence",
    "Cold-start fallback: most popular by baskets — flagged as fallback, never dressed up with fake metrics",
    ("Cart {POST} → fallback: 85123A · 85099B · 22423 (measured on bundled UCI)", 1),
], 0.6, 3.6, 12.1, 2.6, size=20, gap=12)

# ---------------------------------------------------------------------------
# 9 — Evaluation
# ---------------------------------------------------------------------------
s = new_slide("Evaluation: rules beat popularity on future baskets (3.1% vs 1.7%)",
              "8:00 — present the RECORDED full-UCI result; do not re-run live (took ~609s). Protocol: chronological 70/30 split, hide one item per ≥2-product test basket, top-5, identical 224,057 cases for both methods. Say absolute % is low because guessing 1 of 3,476 products is hard — the paired comparison is the claim.")
for i, (name, val, color) in enumerate([("Rule-based @ 5", 3.1, TEAL), ("Most-popular baseline @ 5", 1.7, GREY)]):
    top = 1.7 + i * 1.05
    _text(s, 0.6, top + 0.05, 3.6, 0.5, name, size=19, bold=True, color=DARK)
    width = 5.6 * val / 3.1
    _rect(s, 4.35, top, width, 0.55, color)
    _text(s, 4.35 + width + 0.18, top + 0.02, 1.3, 0.5, f"{val}%", size=21, bold=True, color=color)
_bullets(s, [
    "Protocol: train on earlier 70% only (no leakage) → hide 1 item per test basket → top-5 → hit?",
    "6,953 hits (rules) vs 3,834 (baseline) on identical 224,057 leave-one-out cases · ≈1.8× uplift",
    ("Recorded full-UCI run ≈609 s — disclosed in the tab; demo does not re-run it live "
     "(tiny synthetic fixture available, labelled synthetic)", 1),
], 0.6, 4.05, 12.1, 2.6, size=19, gap=12)

# ---------------------------------------------------------------------------
# 10 — UI tour
# ---------------------------------------------------------------------------
s = new_slide("Dashboard tour: five tabs, one shared dataset",
              "If time, click tabs live in order. Mention sidebar Mine + status footer + staleness warnings (changing thresholds flags old results instead of silently mixing them).")
_table(s, 0.6, 1.45, 12.1, 4.6, [
    ["Tab", "What you see / do"],
    ["Explore", "Cleaning accounting · KPIs · top products · basket sizes · daily sales"],
    ["Rules", "Mine on demand · rule table with descriptions & lift · CSV download"],
    ["Time Compare", "Windows · lifecycle chart/table · live mining or labelled P7 snapshot"],
    ["Recommend", "Cart picker · ranked suggestions with reasons · honest fallback"],
    ["Evaluation", "Hit rate @ K vs baseline · split periods · per-case details"],
], [2.6, 9.5], font_size=18)

# ---------------------------------------------------------------------------
# 11 — Testing
# ---------------------------------------------------------------------------
s = new_slide("Testing & validation: 431 tests, numbers cross-checked",
              "9:00 — point at per-area counts. Be transparent: 2 pipeline tests need a local gitignored CSV and fail at the existence assert in this checkout; all other 428 pass. UI AppTests exercise every tab incl. S7/S8 flows.")
_table(s, 0.6, 1.45, 7.6, 4.4, [
    ["Suite", "Tests"],
    ["Recommender (K2–K8)", "138"],
    ["App/UI flows (S1–S8)", "68"],
    ["Time compare + P7 store", "57 + 17 labels"],
    ["Evaluation (K5–K7)", "51"],
    ["Mining incl. FP-Growth", "44"],
    ["Pipeline / cleaning / matrix / utils", "27 + 7 + 10 + 12"],
], [5.2, 2.4], font_size=17)
_bullets(s, [
    "Exact fixtures: Tea→Biscuits support/confidence/lift verified to hand values",
    "Every headline number measured on full UCI and cross-checked UI vs backend",
    ("Known caveat: 2 pipeline tests need local data/online_retail.csv "
     "(gitignored) — fail at existence assert here; 428 others pass", 1),
], 8.6, 1.5, 4.1, 4.2, size=17, gap=12)

# ---------------------------------------------------------------------------
# 12 — Limitations & close
# ---------------------------------------------------------------------------
s = new_slide("Limitations, future work & conclusion",
              "9:30–10:00 — limitations first (credibility), then the one-sentence close. Invite live questions on the dashboard.")
_bullets(s, [
    "Association ≠ causation — lift suggests bundles; margin/stock/experiments decide",
    "“Seasonal” is a residual label; quantity outliers skew unit rankings",
    "Full evaluation is slow (≈609 s recorded); snapshot store must be regenerated when data/thresholds change",
    ("NOT built in v1 (future scope — not demoed, not claimed): customer "
     "personalisation · forecasting · real-time mining · significance screening", 1),
    ("Future: seasonality modelling, incremental mining, faster evaluation", 1),
], 0.6, 1.5, 7.3, 3.6, size=19, gap=12)
box = _rect(s, 8.3, 1.5, 4.4, 3.5, NAVY, MSO_SHAPE.ROUNDED_RECTANGLE)
_text(s, 8.6, 1.75, 3.8, 3.1,
      "Discover patterns.\nTrack them over time.\nExplain every suggestion.\nProve it beats popularity.",
      size=21, bold=True, color=WHITE)
_text(s, 0.6, 5.6, 12.1, 0.9,
      "All numbers measured on the bundled UCI dataset (report: docs/report.md)  ·  "
      "Demo script: docs/demo_rehearsal.md  ·  Thank you — questions welcome.",
      size=17, italic=True, color=GREY)

prs.save(OUT)
print(f"Wrote {OUT} ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")

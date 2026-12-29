"""One-page-or-so PDF of a comparison, made with fpdf2 (pure Python, installs anywhere).

What a report holds, so it can be checked later: a report ID and time; the app version, code
commit and model checksum; every photo's name and SHA-1; the optional site, date and depth; the
decision with its two reasons; cover of every functional group for both surveys with 95%
intervals; the change in hard-coral cover with its interval and p-value; photo quality and the
photos left out; thumbnails with the scored points; the rule and how it did on real NOAA pairs; the
scope note and data attribution.

fpdf2's built-in fonts cover Latin-1 only, so text is converted to plain characters first
(``plain``).
"""

from __future__ import annotations

import io
import uuid
from datetime import UTC, datetime

from reefwatch import __version__
from reefwatch.demo.analysis import Comparison, SurveyResult, draw_points, group_name

SCOPE = ("A visible, image-derived estimate from a patch classifier; not an ecological diagnosis. "
         "It says nothing about causes of change, reef health, bleaching or disease.")  # fmt: skip
ATTRIBUTION = ("Classifier trained on ReefNet 1.0 point labels (CC BY-NC-SA 4.0; images from "
               "CoralNet sources); decision rule tested on NOAA PIFSC NCRMP permanent-site "
               "photo-quadrats. Non-commercial personal project.")  # fmt: skip
_PLAIN = {"\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2192": "->", "\u2265": ">=",
          "\u2264": "<=", "\u00d7": "x", "\u2018": "'", "\u2019": "'", "\u201c": '"',
          "\u201d": '"', "\u2026": "...", "\u0394": "change ", "\u00b2": "2",
          "\u2009": " "}  # fmt: skip


def plain(text: str) -> str:
    """Text the built-in PDF fonts can print (Latin-1), with common symbols spelled out."""
    for k, v in _PLAIN.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _fmt(x: float, nd: int = 1) -> str:
    return "-" if x != x else f"{x:.{nd}f}"  # NaN -> "-"


def build_pdf(a: SurveyResult, b: SurveyResult, comp: Comparison, model: dict, cfg,
              meta: dict | None = None, commit: str = "unknown",
              report_id: str | None = None, now: datetime | None = None) -> bytes:  # fmt: skip
    """The report as PDF bytes. ``meta``: optional site / date_a / date_b / depth_a / depth_b."""
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos
    from PIL import Image

    meta = meta or {}
    now = now or datetime.now(UTC)
    report_id = report_id or uuid.uuid4().hex[:10]
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    width = pdf.w - pdf.l_margin - pdf.r_margin

    def heading(text: str, size: int = 12) -> None:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", size)
        pdf.cell(0, 7, plain(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)

    def para(text: str, h: float = 4.6) -> None:
        pdf.multi_cell(0, h, plain(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def table(rows: list[list[str]], widths: list[float], bold_first: bool = True) -> None:
        with pdf.table(col_widths=widths, width=width, text_align="LEFT", line_height=4.6,
                       first_row_as_headings=bold_first) as t:  # fmt: skip
            for r in rows:
                row = t.row()
                for c in r:
                    row.cell(plain(str(c)))

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 9, "ReefWatch comparison report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 8)
    para(f"Report {report_id} | {now.strftime('%Y-%m-%d %H:%M UTC')} | ReefWatch {__version__}, "
         f"code {commit} | model {model.get('source_run', '?')}, checksum "
         f"{model.get('model_checksum', '?')}", 4)  # fmt: skip
    site = meta.get("site") or "-"
    para(f"Site: {site} | Survey A: {meta.get('date_a') or '-'}, depth "
         f"{meta.get('depth_a') or '-'} | Survey B: {meta.get('date_b') or '-'}, depth "
         f"{meta.get('depth_b') or '-'}", 4)  # fmt: skip

    heading(f"Decision: {comp.decision}", 14)
    pdf.set_font("Helvetica", "", 10)
    for r in comp.reasons:
        para(f"- {r}", 5)

    heading("Cover per functional group (mean calibrated probability over usable points)")
    rows = [["Group", "Survey A, %", "95% interval", "Survey B, %", "95% interval"]]
    ca, cb = a.cover.set_index("group"), b.cover.set_index("group")
    for g in ca.index:
        rows.append([group_name(g), _fmt(ca.loc[g, "cover_pp"]),
                     f"{_fmt(ca.loc[g, 'lo_pp'])} - {_fmt(ca.loc[g, 'hi_pp'])}",
                     _fmt(cb.loc[g, "cover_pp"]),
                     f"{_fmt(cb.loc[g, 'lo_pp'])} - {_fmt(cb.loc[g, 'hi_pp'])}"])  # fmt: skip
    table(rows, [60, 25, 30, 25, 30])
    para(f"Change in {group_name(comp.group).lower()} cover (B - A): {comp.delta_pp:+.1f} points, "
         f"95% interval {comp.lo_pp:+.1f} to {comp.hi_pp:+.1f}, p = {_fmt(comp.p_value, 3)}. "
         f"Standard errors treat photos as clusters.")  # fmt: skip

    heading("Photos and quality")
    rows = [["Survey", "Photos", "Usable", "Points", "Median clipped %", "Median sharpness",
             "Median cast", "Mean uncertainty"]]  # fmt: skip
    for s in (a, b):
        q = s.quality_median
        rows.append(
            [
                s.label,
                s.n_photos,
                s.n_usable,
                s.n_points,
                _fmt(100 * q["clip_frac"]),
                _fmt(q["log_lapvar"], 2),
                _fmt(q["cast_lab"]),
                _fmt(s.mean_entropy, 2),
            ]
        )
    table(rows, [15, 15, 15, 15, 30, 30, 25, 25])
    left_out = [f"{s.label}: {p.name} ({'; '.join(p.problems)})" for s in (a, b)
                for p in s.photos if not p.usable]  # fmt: skip
    para("Left out by the photo gates: " + ("; ".join(left_out) if left_out else "none") + ".")

    heading("Points on the first photos (yellow = most likely hard coral)")
    thumb_w, gap = (width - 6) / 3, 3
    for s in (a, b):
        shown = s.photos[:3]
        if not shown:
            continue
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(0, 5, f"Survey {s.label}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        imgs = [Image.fromarray(draw_points(p, comp.group)) for p in shown]
        h_max = max(thumb_w * im.height / im.width for im in imgs)
        if pdf.get_y() + h_max > pdf.h - pdf.b_margin:
            pdf.add_page()
        y = pdf.get_y()
        for i, im in enumerate(imgs):
            im.thumbnail((600, 600))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=80)
            pdf.image(buf, x=pdf.l_margin + i * (thumb_w + gap), y=y, w=thumb_w)
        pdf.set_y(y + h_max + 2)
    pdf.set_font("Helvetica", "", 9)

    heading("How the decision is made")
    d, g, t = cfg.decision, cfg.gates, cfg.tested
    para(f"Significance rule: LIKELY_CHANGE if hard-coral cover changes by at least "
         f"{d.change_min_pp:g} points with p < {d.alpha:g}, otherwise NO_CLEAR_CHANGE; REVIEW if a "
         f"survey has fewer than {g.min_photos} usable photos or {g.min_points} points. On "
         f"{t.changed_pairs + t.stable_pairs} NOAA site pairs ({t.sites} sites) it raised "
         f"{t.false_alarms} false alarms on {t.stable_pairs} stable pairs and caught {t.caught} of "
         f"{t.changed_pairs} changes, the best of the methods compared. Points: a "
         f"{cfg.points.rows} x {cfg.points.cols} grid per photo.")  # fmt: skip

    heading("Photo checksums (SHA-1)")
    pdf.set_font("Courier", "", 7)
    for s in (a, b):
        for p in s.photos:
            para(f"{s.label}  {p.sha1}  {p.name}", 3.6)
    pdf.set_font("Helvetica", "", 8)
    heading("Scope and data", 10)
    para(SCOPE)
    para(ATTRIBUTION)
    return bytes(pdf.output())

"""ReefWatch demo: compare two photo surveys of one reef site.

Run locally:  uv sync --extra app && uv run streamlit run app/streamlit_app.py
The model folder comes from configs/app.yaml (or REEFWATCH_MODEL_RUN / REEFWATCH_HF_REPO).
All the logic lives in src/reefwatch/demo and is tested there; this file is only the interface.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # runs without installing the package (Streamlit Cloud)
    sys.path.insert(0, str(ROOT / "src"))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from reefwatch.demo import analysis as A  # noqa: E402
from reefwatch.demo import bundle as B  # noqa: E402
from reefwatch.demo import report as R  # noqa: E402
from reefwatch.demo import texts  # noqa: E402

CFG = OmegaConf.load(ROOT / "configs" / "app.yaml")
PHOTO_TYPES = ["jpg", "jpeg", "png", "tif", "tiff"]
SURVEY_COLOURS = ["#257de0", "#f47230"]  # categorical slots 1 and 2 (A, B)
DECISION_TEXT = {
    "LIKELY_CHANGE": (":material/trending_up:", "Likely visible change"),
    "NO_CLEAR_CHANGE": (":material/check_circle:", "No clear visible change"),
    "REVIEW": (":material/visibility:", "Review: not enough evidence to decide"),
}

st.set_page_config(page_title="ReefWatch", page_icon=":material/waves:", layout="wide")


# --- model and per-photo work (cached) --------------------------------------------------------


def model_source() -> str:
    return (os.environ.get("REEFWATCH_HF_REPO") or CFG.model.get("hf_repo")
            or os.environ.get("REEFWATCH_MODEL_RUN") or str(CFG.model.run))  # fmt: skip


@st.cache_resource(show_spinner="Loading the model (first run only)...")
def load_model(source: str):
    from reefwatch.evaluation.predict import Calibrator, load_predictor

    folder = B.resolve(CFG)
    return load_predictor(folder, CFG.model.device), Calibrator.from_run(folder), B.manifest(folder)


def model_or_error():
    try:
        return load_model(model_source()), None
    except Exception as e:  # missing folder, failed download: show it instead of crashing
        return None, f"{type(e).__name__}: {e}"


@st.cache_data(max_entries=500, show_spinner=False)
def photo_result(data: bytes, name: str, model_checksum: str) -> A.PhotoResult:
    predictor, calibrator, _ = load_model(model_source())
    return A.analyse_photo(data, name, predictor, calibrator, CFG)


@st.cache_data(show_spinner=False)
def code_commit() -> str:
    env = os.environ.get("REEFWATCH_COMMIT")
    if env:
        return env[:10]
    try:
        out = subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)  # fmt: skip
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def clear_result() -> None:
    st.session_state.pop("result", None)


# --- pages ------------------------------------------------------------------------------------


def page_compare() -> None:
    st.title("ReefWatch")
    st.markdown(
        "Compare two photo surveys of the same reef site, for example two visits years apart. "
        "ReefWatch classifies a grid of points on every photo, estimates the cover of each "
        "bottom type per survey, and says whether **hard-coral cover** changed visibly: "
        "`LIKELY_CHANGE`, `NO_CLEAR_CHANGE`, or `REVIEW` when the photos can't support a "
        "decision. It is an image-derived estimate, not an ecological diagnosis."
    )
    model, err = model_or_error()
    if err:
        st.error(f"The model could not be loaded, so photos can't be analysed yet. {err}")
        st.caption("Set `model.run` or `model.hf_repo` in configs/app.yaml (see the README).")
    g = CFG.gates
    st.info(
        f"Upload **every photo of each survey** (all photos of the site on that day). The decision "
        f"rule was tested on surveys of at least {g.min_photos} photos; with fewer the app shows "
        f"the estimates but answers REVIEW. Photos of different spots are fine: surveys are "
        f"compared as a whole, never photo by photo.",
        icon=":material/info:",
    )
    st.text_input("Site (optional)", key="site", placeholder="e.g. site name or code")
    cols = st.columns(2, gap="large")
    for col, s in zip(cols, ("A", "B"), strict=True):
        with col:
            st.subheader(f"Survey {s}" + (" (earlier)" if s == "A" else " (later)"))
            st.file_uploader(f"Photos of survey {s}", type=PHOTO_TYPES, accept_multiple_files=True,
                             key=f"files_{s}", on_change=clear_result)  # fmt: skip
            c1, c2 = st.columns(2)
            c1.text_input("Date (optional)", key=f"date_{s}", placeholder="YYYY-MM-DD")
            c2.text_input("Depth (optional)", key=f"depth_{s}", placeholder="e.g. 10 m")
    files_a, files_b = st.session_state.get("files_A") or [], st.session_state.get("files_B") or []
    ready = bool(files_a and files_b and model)
    if st.button("Analyse", type="primary", disabled=not ready, icon=":material/play_arrow:"):
        run_analysis(model, files_a, files_b)
        st.switch_page(PAGES["result"])
    if not (files_a and files_b):
        st.caption("Add photos to both surveys to start.")


def run_analysis(model, files_a, files_b) -> None:
    _, calibrator, manifest = model
    key = manifest.get("model_checksum", "unknown")
    total = len(files_a) + len(files_b)
    bar = st.progress(0.0, text="Analysing photos...")
    results, done = {"A": [], "B": []}, 0
    for s, files in (("A", files_a), ("B", files_b)):
        for f in files:
            try:
                results[s].append(photo_result(f.getvalue(), f.name, key))
            except Exception as e:  # an unreadable file should not stop the rest
                st.warning(f"Skipped {f.name}: {type(e).__name__}: {e}")
            done += 1
            bar.progress(done / total, text=f"Analysed {done} of {total} photos")
    bar.empty()
    a = A.summarise_survey("A", results["A"], calibrator.groups)
    b = A.summarise_survey("B", results["B"], calibrator.groups)
    comp = A.compare(a, b, CFG)
    meta = {k: st.session_state.get(k, "") for k in
            ("site", "date_A", "depth_A", "date_B", "depth_B")}  # fmt: skip
    meta = {"site": meta["site"], "date_a": meta["date_A"], "depth_a": meta["depth_A"],
            "date_b": meta["date_B"], "depth_b": meta["depth_B"]}  # fmt: skip
    st.session_state["result"] = (a, b, comp, meta, manifest)


def cover_chart(a: A.SurveyResult, b: A.SurveyResult) -> alt.Chart:
    df = A.cover_table(a, b).round(1)
    order = list(dict.fromkeys(df["group"]))
    base = alt.Chart(df).encode(
        y=alt.Y("group:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
        yOffset=alt.YOffset("survey:N"),
        color=alt.Color("survey:N", scale=alt.Scale(range=SURVEY_COLOURS),
                        legend=alt.Legend(orient="top", title=None)),  # fmt: skip
        tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip("survey:N", title="Survey"),
                 alt.Tooltip("cover_pp:Q", title="Cover, %"),
                 alt.Tooltip("lo_pp:Q", title="95% low"), alt.Tooltip("hi_pp:Q", title="95% high")],
    )  # fmt: skip
    bars = base.mark_bar(cornerRadiusEnd=4, height={"band": 0.9}).encode(
        x=alt.X("cover_pp:Q", title="Cover, % of points", scale=alt.Scale(domain=[0, 100]))
    )
    ci = base.mark_rule(strokeWidth=2, color="#8a8a8a").encode(x="lo_pp:Q", x2="hi_pp:Q")
    return (bars + ci).properties(height=alt.Step(16))


def page_result() -> None:
    res = st.session_state.get("result")
    if not res:
        st.title("Result")
        st.info("Analyse two surveys on the Compare page first.", icon=":material/arrow_back:")
        return
    a, b, comp, meta, manifest = res
    icon, title = DECISION_TEXT[comp.decision]
    with st.container(border=True):
        st.markdown(f"### {icon} {title}  \n`{comp.decision}`")
        for r in comp.reasons:
            st.markdown(f"- {r}")
    m1, m2, m3, m4 = st.columns(4)
    name = A.group_name(comp.group)
    m1.metric(f"{name}, survey A", f"{comp.cover_a_pp:.1f}%")
    m2.metric(f"{name}, survey B", f"{comp.cover_b_pp:.1f}%")
    m3.metric("Change (B - A)", f"{comp.delta_pp:+.1f} points",
              help="95% interval " f"{comp.lo_pp:+.1f} to {comp.hi_pp:+.1f}")  # fmt: skip
    m4.metric("Usable photos A / B", f"{a.n_usable} / {b.n_usable}",
              help=f"{a.n_points} and {b.n_points} scored points")  # fmt: skip

    st.subheader("Points on the photos")
    st.caption("Yellow: the classifier's most likely group is hard coral. White ring: anything "
               "else. Each photo has a "
               f"{CFG.points.rows} x {CFG.points.cols} grid of points.")  # fmt: skip
    cols = st.columns(2, gap="large")
    for col, s in zip(cols, (a, b), strict=True):
        with col:
            st.markdown(f"**Survey {s.label}** ({s.n_photos} photos)")
            show = st.toggle("Show all photos", key=f"all_{s.label}") if s.n_photos > 4 else True
            for p in s.photos if show else s.photos[:4]:
                cap = p.name + ("" if p.usable else " (left out: " + "; ".join(p.problems) + ")")
                st.image(A.draw_points(p, comp.group), caption=cap, use_container_width=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Cover per bottom type")
        st.altair_chart(cover_chart(a, b), use_container_width=True)
        st.caption("Mean calibrated probability over the usable points; bars show 95% intervals "
                   "that treat photos as clusters.")  # fmt: skip
        with st.expander("Table"):
            t = A.cover_table(a, b).pivot(index="group", columns="survey")
            t.columns = [f"{c[1]}: {c[0]}" for c in t.columns]
            st.dataframe(t.round(1))
    with right:
        st.subheader("Photo quality")
        q = pd.DataFrame({f"Survey {s.label}": s.quality_median for s in (a, b)})
        q.index = [
            "Clipped pixels (share)",
            "Sharpness (log Laplacian var.)",
            "Brightness (0-1)",
            "Colour cast (Lab)",
            "Haze (green-blue dark channel)",
        ]
        q["Gap"] = (q.iloc[:, 1] - q.iloc[:, 0]).abs()
        st.dataframe(q.round(3))
        st.caption(
            f"Medians over usable photos. A photo is left out if more than "
            f"{100 * CFG.gates.clip_max:.0f}% of its pixels are clipped"
            + (" or it is too blurred." if CFG.gates.get("lapvar_min") is not None else ".")
            + " Mean model uncertainty (entropy, 0 = sure, 1.79 = no idea): "
            f"A {a.mean_entropy:.2f}, B {b.mean_entropy:.2f}. Gaps in light, colour and "
            "haze are shown for checking by eye: the project's learned rule that used them "
            "did no better than the plain significance test on real survey pairs."
        )
        for s in (a, b):
            with st.expander(f"Every photo of survey {s.label}"):
                st.dataframe(A.quality_table(s).round(2), hide_index=True)

    pdf = R.build_pdf(a, b, comp, manifest, CFG, meta, commit=code_commit())
    st.download_button("Download PDF report", pdf, file_name="reefwatch_report.pdf",
                       mime="application/pdf", icon=":material/download:")  # fmt: skip


def page_evidence() -> None:
    st.title("Evidence")
    st.markdown("The project's results, shown here exactly as in the README. Every number was "
                "produced once, under evaluation rules written down before the run.")  # fmt: skip
    st.markdown(texts.results_markdown())
    figs = sorted((ROOT / "reports" / "figures").glob("*.png"))
    if figs:
        st.subheader("Figures")
        for f in figs:
            st.image(str(f), caption=f.stem.replace("_", " "))


def page_about() -> None:
    st.title("About and limits")
    st.markdown(texts.doc_markdown("MODEL_CARD.md"))
    model, err = model_or_error()
    with st.expander("Loaded model"):
        if model:
            st.json({k: v for k, v in model[2].items() if k != "files"})
        else:
            st.write(err)
    with st.expander("Data licences"):
        st.markdown(texts.doc_markdown("DATA_LICENSES.md"))


PAGES = {
    "compare": st.Page(page_compare, title="Compare", icon=":material/compare:", default=True),
    "result": st.Page(
        page_result, title="Result", icon=":material/assignment:", url_path="result"
    ),  # fmt: skip
    "evidence": st.Page(
        page_evidence, title="Evidence", icon=":material/insights:", url_path="evidence"
    ),  # fmt: skip
    "about": st.Page(
        page_about, title="About and limits", icon=":material/info:", url_path="about"
    ),  # fmt: skip
}
st.navigation(list(PAGES.values())).run()

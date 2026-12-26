"""Figures of the NOAA results (static PNG, for the README and the report).

1. ``cover_agreement.png``: model against expert hard-coral cover, one dot per visit.
2. ``change_agreement.png``: model against expert cover change, one dot per labelled pair.
3. ``change_calls.png``: what each method calls on stable and on changed pairs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, NEUTRAL = "#257de0", "#f47230", "#b8b8b8"
AQUA = "#00b894"  # third slot of the same categorical palette
METHOD_NAMES = {"subtract_count": "Count, then subtract", "subtract_prob": "Average, then subtract",
                "significance": "Expert rule on model"}  # fmt: skip


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def cover_agreement(covers: pd.DataFrame, res: dict, path: Path) -> Path:
    import matplotlib.pyplot as plt

    c = res["cover"]["prob"]
    fig, ax = plt.subplots(figsize=(5.2, 5.0), dpi=200)
    _style(ax)
    hi = max(5.0, float(np.nanmax(covers[["cover_expert_pp", "cover_prob_pp"]].to_numpy())) + 3)
    ax.plot([0, hi], [0, hi], color=TEXT_2, linewidth=1, linestyle="--", zorder=1,
            label="Model = expert")  # fmt: skip
    ax.scatter(covers["cover_expert_pp"], covers["cover_prob_pp"], s=40, color=BLUE,
               edgecolor=SURFACE, linewidth=1, zorder=2)  # fmt: skip
    leg = ax.legend(frameon=False, fontsize=8, loc="lower right")
    for t in leg.get_texts():
        t.set_color(TEXT)
    ax.set(xlim=(0, hi), ylim=(0, hi))
    ax.set_xlabel("Expert hard-coral cover (%)", color=TEXT, fontsize=10)
    ax.set_ylabel("Model hard-coral cover (%)", color=TEXT, fontsize=10)
    ax.set_title(f"{c['n_visits']} NOAA site visits: mean error {c['mae_pp']['value']:.1f} "
                 f"points, r = {c['pearson_r']['value']:.2f}", color=TEXT, fontsize=10,
                 loc="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def change_agreement(pairs: pd.DataFrame, path: Path, threshold: float = 10.0) -> Path:
    import matplotlib.pyplot as plt

    p = pairs[pairs["scored"] & pairs["label"].isin(["CHANGE", "NO_CHANGE"])]
    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=200)
    _style(ax)
    lim = max(15.0, float(np.nanmax(np.abs(p[["delta_pp", "prob_delta_pp"]].to_numpy()))) + 3)
    ax.plot([-lim, lim], [-lim, lim], color=TEXT_2, linewidth=1, linestyle="--", zorder=1)
    for y in (-threshold, threshold):
        ax.axhline(y, color=TEXT_2, linewidth=0.8, linestyle=":", zorder=1)
    ax.text(-lim * 0.97, threshold + 0.8, f"±{threshold:g} points", color=TEXT_2, fontsize=8)
    for label, colour, name in (("NO_CHANGE", ORANGE, "Stable (experts)"),
                                ("CHANGE", BLUE, "Changed (experts)")):  # fmt: skip
        q = p[p["label"] == label]
        ax.scatter(q["delta_pp"], q["prob_delta_pp"], s=40, color=colour, edgecolor=SURFACE,
                   linewidth=1, zorder=2, label=f"{name}, n = {len(q)}")  # fmt: skip
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
    ax.set_xlabel("Expert change in hard-coral cover (points)", color=TEXT, fontsize=10)
    ax.set_ylabel("Model change (points)", color=TEXT, fontsize=10)
    ax.set_title("Cover change between visits, one dot per site pair", color=TEXT, fontsize=10,
                 loc="left")  # fmt: skip
    leg = ax.legend(frameon=False, fontsize=8, loc="lower right")
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def change_calls(res: dict, path: Path, names: dict | None = None) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    names = names or METHOD_NAMES
    methods = [m for m in names if m in res["calls"]]
    panels = (
        ("Stable pairs", "wrong = false alarm", "n_stable_pairs",
         ("stable_correct", "stable_review", ("false_alarms",))),
        ("Changed pairs", "wrong = missed or wrong way", "n_change_pairs",
         ("caught", "change_review", ("missed", "wrong_direction"))),
    )  # fmt: skip
    colours = (BLUE, NEUTRAL, ORANGE)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), dpi=200, sharey=True)
    for ax, (title, note, n_key, (right, review, wrong)) in zip(axes, panels, strict=True):
        _style(ax)
        ax.grid(False)
        ax.tick_params(axis="y", length=0)
        for row, m in enumerate(methods):
            s = res["calls"][m]
            n = max(1, s[n_key])
            counts = (s[right], s[review], sum(s[k] for k in wrong))
            left = 0.0
            for k, colour in zip(counts, colours, strict=True):
                w = 100 * k / n
                ax.barh(row, w, left=left, height=0.55, color=colour, edgecolor=SURFACE,
                        linewidth=2)  # fmt: skip
                if w >= 9:
                    ax.text(left + w / 2, row, str(k), ha="center", va="center", fontsize=8,
                            color=TEXT)  # fmt: skip
                left += w
            ax.text(103, row, f"{counts[2]} wrong", va="center", fontsize=8, color=TEXT,
                    clip_on=False)  # fmt: skip
        ax.set_xlim(0, 100)
        ax.set_yticks(range(len(methods)), [names[m] for m in methods], color=TEXT)
        ax.invert_yaxis()
        ax.set_xlabel("Share of pairs (%)", color=TEXT_2, fontsize=9)
        n = res["calls"][methods[0]][n_key]
        ax.set_title(f"{title} (n = {n}), {note}", color=TEXT, fontsize=10, loc="left")
    names = ("Right call", "Sent to review", "Wrong call")
    handles = [Patch(color=c, label=lab) for c, lab in zip(colours, names, strict=True)]
    leg = fig.legend(handles=handles, frameon=False, fontsize=8, ncol=3, loc="lower center",
                     bbox_to_anchor=(0.5, -0.06))  # fmt: skip
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.tight_layout(w_pad=6)
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


def noaa_figures(covers: pd.DataFrame, pairs: pd.DataFrame, res: dict, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    out.mkdir(parents=True, exist_ok=True)
    return [
        cover_agreement(covers, res, out / "cover_agreement.png"),
        change_agreement(pairs, out / "change_agreement.png"),
        change_calls(res, out / "change_calls.png"),
    ]


PAIR_NAMES = {"B0": "B0 plain subtraction", "B2": "B2 significance test",
              "A4": "A4 pair model, no REVIEW", "P": "P ReefWatch"}  # fmt: skip


def _calls_from_counts(c: dict) -> dict:
    """Counts of reefwatch.evaluation.pair_eval in the layout change_calls draws."""
    return {"n_stable_pairs": c["is_stable"], "stable_correct": c["stable_correct"],
            "false_alarms": c["false_alarm"],
            "stable_review": c["is_stable"] - c["stable_correct"] - c["false_alarm"],
            "n_change_pairs": c["is_change"], "caught": c["caught"], "missed": c["missed"],
            "wrong_direction": c["wrong_way"], "change_review": c["is_change"] - c["caught"]
            - c["missed"] - c["wrong_way"]}  # fmt: skip


def risk_coverage_plot(res: dict, path: Path) -> Path:
    import matplotlib.pyplot as plt

    curve = pd.DataFrame(res["risk_coverage"]).sort_values(["coverage", "alpha0"])
    fig, ax = plt.subplots(figsize=(5.6, 4.4), dpi=200)
    _style(ax)
    ax.plot(100 * curve["coverage"], 100 * curve["error_accepted"], color=BLUE, linewidth=2,
            marker="o", markersize=4, label="P ReefWatch, alpha0 from 0.01 to 0.30")  # fmt: skip
    at = curve.iloc[(curve["alpha0"] - 0.05).abs().argmin()]
    ax.scatter([100 * at["coverage"]], [100 * at["error_accepted"]], s=70, color=BLUE,
               edgecolor=TEXT, linewidth=1, zorder=3)  # fmt: skip
    ax.annotate("P at alpha0 = 0.05", (100 * at["coverage"], 100 * at["error_accepted"]),
                xytext=(8, -14), textcoords="offset points", fontsize=8, color=TEXT)  # fmt: skip
    tops = [curve["error_accepted"].max()]
    for m, marker, offset in (("B0", "s", (-16, -12)), ("B2", "D", (6, 6))):
        r = res["methods"][m]
        xy = (100 * r["coverage"]["value"], 100 * r["error_accepted"]["value"])
        tops.append(r["error_accepted"]["value"])
        ax.scatter([xy[0]], [xy[1]], s=50, marker=marker, color=ORANGE, edgecolor=SURFACE,
                   linewidth=1, zorder=3, label=PAIR_NAMES[m])  # fmt: skip
        ax.annotate(m, xy, xytext=offset, textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xlabel("Pairs answered (%), the rest sent to review", color=TEXT, fontsize=10)
    ax.set_ylabel("Wrong answers among answered pairs (%)", color=TEXT, fontsize=10)
    ax.set_xlim(0, 105)
    top = np.nanmax(tops) if np.isfinite(np.nanmax(tops)) else 0.5
    ax.set_ylim(0, max(5.0, 100 * top * 1.25))
    ax.set_title("Error among answered pairs against the share answered", color=TEXT,
                 fontsize=10, loc="left", pad=10)  # fmt: skip
    leg = ax.legend(frameon=False, fontsize=8, loc="best")
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def pair_figures(res: dict, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    out.mkdir(parents=True, exist_ok=True)
    calls = {"calls": {m: _calls_from_counts(res["methods"][m]["counts"]) for m in PAIR_NAMES}}
    return [risk_coverage_plot(res, out / "risk_coverage.png"),
            change_calls(calls, out / "pair_calls.png", PAIR_NAMES)]  # fmt: skip


STRESS_METHODS = {"P": ("P ReefWatch", BLUE, "o"), "B0": ("B0 plain subtraction", ORANGE, "s"),
                  "B2": ("B2 significance test", AQUA, "D")}  # fmt: skip
FAMILY_NAMES = {"water_clear": "clear water", "water_turbid": "turbid water",
                "illum_spectrum": "light colour", "exposure": "exposure",
                "strobe_falloff": "uneven light", "defocus": "defocus blur",
                "motion": "motion blur", "noise": "sensor noise", "jpeg": "JPEG compression",
                "combined": "combined"}  # fmt: skip
STRESS_METRICS = {
    "false_change_rate": ("False alarms on stable pairs (%)", "stress_false_alarms.png"),
    "recall": ("Changes caught (%)", "stress_changes_caught.png"),
    "coverage": ("Pairs answered (%), the rest sent to review", "stress_answered.png"),
}


def stress_plot(res: dict, families: list[str], metric: str, path: Path) -> Path:
    """Small multiples, one panel per degradation family: ``metric`` on the real pairs against
    the degradation level (0 = not degraded), one line per method. Synthetic, labelled so."""
    import matplotlib.pyplot as plt

    rates = pd.DataFrame([{"family": r["family"], "level": r["level"], "method": r["method"],
                           "value": 100 * r[metric]["value"],
                           "lo": 100 * r[metric]["ci95"][0], "hi": 100 * r[metric]["ci95"][1]}
                          for r in res["rates"] if r["kind"] == "real"])  # fmt: skip
    base = rates[rates["level"] == 0]
    ncol = 5
    nrow = int(np.ceil(len(families) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.2 * nrow + 0.8), dpi=200,
                             sharex=True, sharey=True)  # fmt: skip
    axes = np.atleast_1d(axes).ravel()
    for ax, fam in zip(axes, families, strict=False):
        _style(ax)
        sub = pd.concat([base, rates[rates["family"] == fam]])
        for m, (label, colour, marker) in STRESS_METHODS.items():
            d = sub[sub["method"] == m].sort_values("level")
            if d.empty:
                continue
            ax.fill_between(d["level"], d["lo"], d["hi"], color=colour, alpha=0.12, linewidth=0)
            ax.plot(d["level"], d["value"], color=colour, linewidth=2, marker=marker,
                    markersize=4, label=label)  # fmt: skip
        ax.set_title(FAMILY_NAMES.get(fam, fam), color=TEXT, fontsize=9, loc="left")
        ax.set_xticks(sorted(set(rates["level"])))
        ax.set_ylim(-2, 102)
    for ax in axes[len(families) :]:
        ax.set_visible(False)
    for ax in axes[::ncol]:
        ax.set_ylabel(STRESS_METRICS[metric][0], color=TEXT, fontsize=8)
    for ax in axes[-ncol:]:
        ax.set_xlabel("Degradation level", color=TEXT, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper left", ncol=3, frameon=False, fontsize=8,
                     bbox_to_anchor=(0.01, 0.995))  # fmt: skip
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.suptitle("Synthetic stress test: later survey degraded, real NOAA pairs (95% intervals)",
                 x=0.01, y=0.945, ha="left", color=TEXT_2, fontsize=8)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def stress_figures(res: dict, families: list[str], out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    out.mkdir(parents=True, exist_ok=True)
    return [stress_plot(res, families, m, out / name)
            for m, (_, name) in STRESS_METRICS.items()]  # fmt: skip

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


def change_calls(res: dict, path: Path) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    methods = [m for m in METHOD_NAMES if m in res["calls"]]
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
        ax.set_yticks(range(len(methods)), [METHOD_NAMES[m] for m in methods], color=TEXT)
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

"""Render presentation plots from seed-paired estimates."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from adaptive_exploratory_style import COLORS, apply_style, stamp


def plot_curve(ax, rows, color, *, label=None, offset=1.0, baseline=False, show_bridge=False):
    handles = []
    windows = sorted({row["duration_seconds"] for row in rows})
    for window in windows:
        current = sorted([row for row in rows if row["duration_seconds"] == window],
                         key=lambda row: row["target_ratio"])
        x = np.array([row["target_ratio"] * offset for row in current])
        y = np.array([row["estimate"] for row in current])
        lower = np.array([row["lower"] if row["lower"] is not None else np.nan for row in current])
        upper = np.array([row["upper"] if row["upper"] is not None else np.nan for row in current])
        marker = "o" if window == 60. else "D"
        ax.plot(x, y, color=color, marker=marker, ms=7, alpha=.98,
                label=label if not handles else None, zorder=4)
        ax.vlines(x, lower, upper, color=color, lw=1.35, alpha=.72, zorder=3)
        if len(x) > 1:
            ax.fill_between(x, lower, upper, color=color, alpha=.14, zorder=2)
        handles.append((x, y))
    if show_bridge and len(handles) == 2 and handles[0][0][-1] < handles[1][0][0]:
        ax.plot([handles[0][0][-1], handles[1][0][0]], [handles[0][1][-1], handles[1][1][0]],
                color=color, alpha=.35, linestyle=":", zorder=2)
    if baseline:
        ax.axhline(1, color=COLORS["ink"], lw=1, zorder=1)
    return bool(handles)


def y_limits(rows):
    values = [row[key] for row in rows for key in ("estimate", "lower", "upper") if row[key] is not None]
    spread = max([abs(value - 1.) for value in values] + [.03])
    hi = max([*values, 1.]) + .16 * spread
    lo = max(0, min([*values, 1.]) - .16 * spread)
    return min(lo, .995), max(hi, 1.008)


def axes_common(ax, y, *, xlimits, ticks=(.25, 1, 4, 8, 16)):
    ax.set_xscale("log")
    ax.set_xlim(*xlimits)
    ax.set_ylim(*y)
    ax.set_xticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    ax.set_xlabel("Full-sweep time / estimator half-life, r")
    ax.minorticks_off()
    ax.grid(axis="y", alpha=.82)
    ax.axhline(1, color=COLORS["ink"], lw=1.2, zorder=2)


def fig_text(fig, title, subtitle, note):
    fig.text(.075, .94, title, fontsize=24, va="top", weight="bold")
    fig.text(.075, .855, subtitle, fontsize=11, va="top", color=COLORS["muted"])
    fig.text(.075, .045, note, fontsize=9, va="bottom", color=COLORS["muted"])
    stamp(fig)


def speed_title(rows, near):
    high = [row for row in rows if row["target_ratio"] >= 8 and row["expected_pairs"] == len(row["seeds"])]
    if len(high) != 4:
        return "Adaptive reconstruction across scan speeds"
    lo, hi = near
    if all(row["lower"] >= lo and row["upper"] <= hi for row in high):
        return "P3 and fixed raster score within 1% at slow scan speeds"
    if all(row["upper"] < lo for row in high):
        return "P3 retains gains in all four slow-scan conditions"
    if any(row["upper"] < lo for row in high):
        return "Adaptive gains persist in at least one slow-scan setting"
    if any(row["lower"] > hi for row in high):
        return "Adaptive scanning scores worse in at least one slow-scan setting"
    return "Slow-scan intervals leave the adaptive advantage uncertain"


def render_speed(rows, near, path):
    if not rows:
        return False
    apply_style()
    fig, panels = plt.subplots(1, 2, figsize=(12, 6.25), sharey=True)
    fig.subplots_adjust(left=.082, right=.962, top=.76, bottom=.19, wspace=.14)
    title = speed_title(rows, near)
    size_note = "Medium plume width · P3 relative to fixed raster · 95% paired bootstrap intervals"
    note = "Circles  60 s window   •   Diamonds  210 s window   •   Open diamond  r=4 window check (up to 3 seeds)"
    fig_text(fig, title, size_note, note)
    for ax, scene in zip(panels, ("continuous", "cessation")):
        selected = [row for row in rows if row["scenario"] == scene]
        check = [row for row in rows if row["scenario"] == f"{scene}_bridge"]
        axes_common(ax, y_limits(rows), xlimits=(.2, 20))
        ax.axhspan(*near, color=COLORS["muted"], alpha=.12, zorder=0)
        plot_curve(ax, selected, COLORS["adaptive"], show_bridge=True)
        for row in check:
            x = row["target_ratio"] * 1.095
            ax.plot(x, row["estimate"], color=COLORS["adaptive"], marker="D", mfc="none", ms=7, zorder=5)
            if row["lower"] is not None:
                ax.vlines(x, row["lower"], row["upper"], color=COLORS["adaptive"], lw=1.2)
        ax.set_title("Continuing emission" if scene == "continuous" else "Emission stops at 30 s", loc="left", pad=12)
        if not selected:
            ax.text(.5, .5, "No completed pairs", transform=ax.transAxes,
                    ha="center", color=COLORS["muted"], fontsize=11)
    panels[0].set_ylabel("Adaptive / fixed causal reconstruction loss (J/T)")
    fig.savefig(path)
    plt.close(fig)
    return True


def headline_title(rows, drift):
    matched = [row for row in drift if row["candidate"] == "P3" and row["reference"] == "P0"
               and row.get("ratio_change") and row["ratio_change"][1] is not None]
    if any(row["ratio_change"][1] > 0 for row in matched) and any(row["ratio_change"][2] < 0 for row in matched):
        return "Wind drift changes the adaptive advantage in both directions"
    if len(matched) == 3 and all(len(row["matched_seeds"]) == row["expected_pairs"]
                                 and row["ratio_change"][1] > 0 for row in matched):
        return "Wind drift erodes the advantage at all three speeds"
    if any(row["ratio_change"][1] > 0 for row in matched):
        return "Wind drift weakens the adaptive advantage at some scan speeds"
    if any(row["ratio_change"][2] < 0 for row in matched):
        return "Wind drift improves adaptive performance at some scan speeds"
    if len(matched) == 3:
        return "The adaptive advantage under wind drift remains uncertain"
    return "Adaptive scanning under constant and drifting wind"


def render_headline(speed, drift, hardware, path):
    steady = []
    drifting = [row for row in drift if row["candidate"] == "P3" and row["reference"] == "P0"]
    for row in speed:
        if row["scenario"] != "continuous":
            continue
        aligned = next((d for d in drifting if d["speed"] == row["speed"] and d.get("control_matched")), None)
        if aligned:
            estimate, lower, upper = aligned["control_matched"]
            steady.append({**row, "estimate": estimate, "lower": lower, "upper": upper})
        else:
            steady.append(row)
    if not steady or not drifting:
        return False
    drifting = [{**row, **dict(zip(("estimate", "lower", "upper"), row["drift_matched"]))}
                if row.get("drift_matched") else row for row in drifting]
    apply_style()
    fig, ax = plt.subplots(figsize=(12, 6.75))
    fig.subplots_adjust(left=.106, right=.96, top=.7, bottom=.21)
    fig_text(fig, headline_title(speed, drift),
             "Medium plume width · Relative reconstruction loss from seed-paired simulations",
             "95% paired bootstrap intervals   •   Circles  60 s   •   Diamonds  210 s   •   Vertical lines use assumed hardware timing")
    y = y_limits(steady + drifting)
    axes_common(ax, y, xlimits=(.115, 21))
    ax.axhspan(y[0], 1, color=COLORS["advantage"], alpha=.12, zorder=0)
    ax.text(.018, .045, "Adaptive lower loss", transform=ax.transAxes, fontsize=10,
            color=COLORS["advantage"], weight="bold", zorder=4)
    plot_curve(ax, steady, COLORS["fixed"], label="Constant wind", show_bridge=True)
    plot_curve(ax, drifting, COLORS["adaptive"], label="Wind drift", show_bridge=True)
    for half_life, ratio in hardware["nominal"]["r_by_half_life_seconds"].items():
        ax.axvline(ratio, color=COLORS["hardware"], lw=1.05, linestyle=(0, (3, 3)), alpha=.85, zorder=1)
        ax.text(ratio, 1.018, f"τ={half_life} s", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=9, color=COLORS["hardware"])
    handles = [Line2D([0], [0], color=COLORS["fixed"], label="Constant wind"),
               Line2D([0], [0], color=COLORS["adaptive"], label="Wind drift")]
    ax.legend(handles=handles, loc="lower right", fontsize=11)
    ax.set_ylabel("P3 / fixed (P0) J/T")
    fig.savefig(path)
    plt.close(fig)
    return True

"""Figures: light theme, thin marks, direct labels, one y-axis per chart."""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from .model import FLOOR_2022, FLOOR_2023

S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
RED = "#ec4647"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#bdbdbd"
NOTE = "Representative model parameters, not team data"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def _title(ax, title, sub, y=1.10):
    ax.text(0, y, title, fontsize=14, weight="bold", color=INK, transform=ax.transAxes)
    ax.text(0, 1.035, sub, fontsize=9.5, color=INK2, transform=ax.transAxes)


def _note(fig):
    fig.text(0.99, -0.02, NOTE, fontsize=7.5, color=INK2, ha="right")


def downforce_curve(path):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    h = np.linspace(0, 0.06, 400)
    for fl, col, lab_y in [(FLOOR_2022, S1, 0), (FLOOR_2023, S2, 0)]:
        att = fl.cla(h, False)
        ax.plot(h * 1e3, att, color=col, lw=2)
        hs = np.linspace(0, fl.h_reattach, 50)
        ax.plot(hs * 1e3, np.full_like(hs, fl.cla_stalled), color=col, lw=2, dashes=(3, 3))
        ax.plot(fl.h_stall * 1e3, fl.cla(fl.h_stall, False), "o", ms=7, color=col, mec="white", mew=2)
        ax.annotate("", xy=(fl.h_stall * 1e3, fl.cla_stalled + 0.05),
                    xytext=(fl.h_stall * 1e3, fl.cla(fl.h_stall, False) - 0.08),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
    ax.text(44, FLOOR_2022.cla(0.044, False) - 0.35, "2022 floor", color=INK, fontsize=9.5, weight="bold")
    ax.text(30, FLOOR_2023.cla(0.030, False) + 0.22, "2023 floor-edge rule", color=INK, fontsize=9.5, weight="bold")
    ax.text(FLOOR_2022.h_reattach * 1e3 + 0.8, FLOOR_2022.cla_stalled, "stalled (2022)", va="center", fontsize=8.5, color=INK2)
    ax.text(FLOOR_2023.h_reattach * 1e3 + 0.8, FLOOR_2023.cla_stalled, "stalled (2023)", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(0, 60); ax.set_ylim(0, 6.5)
    ax.set_xlabel("Ride height at the floor (mm)"); ax.set_ylabel("Downforce coefficient ClA (m²)")
    _title(ax, "Why ground-effect floors porpoise",
           "Lower = more downforce, until the flow stalls (dot) and downforce collapses (arrow). Dashed = stalled.")
    _note(fig); fig.savefig(path); plt.close(fig)


def time_history(t, h_base, g_base, h_fix, g_fix, fix_name, path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"hspace": 0.35})
    t = t - t[0]
    m = t <= 1.5
    for ax, yb, yf, yl in [(a1, h_base * 1e3, h_fix * 1e3, "Ride height (mm)"),
                           (a2, g_base, g_fix, "Vertical acceleration (g)")]:
        ax.plot(t[m], yb[m], color=RED, lw=1.6)
        ax.plot(t[m], yf[m], color=S1, lw=2)
        ax.set_ylabel(yl)
    a1.axhline(FLOOR_2022.h_stall * 1e3, color=INK2, lw=0.8, dashes=(4, 3))
    a1.text(1.505, FLOOR_2022.h_stall * 1e3, "stall height", fontsize=8, color=INK2, va="center")
    a1.text(1.505, h_base[m].max() * 1e3, "2022 baseline", fontsize=9, color=INK, va="center", weight="bold")
    a1.text(1.505, h_fix[m][-1] * 1e3, fix_name, fontsize=9, color=INK, va="center", weight="bold")
    a2.set_xlabel("Time (s)")
    a2.set_xlim(0, 1.5)
    _title(a1, "Porpoising at 300 km/h: problem vs fix",
           "Red: the car hits the stall, gets thrown up, re-attaches and is sucked down again (~4 Hz). Blue: proposed fix.", y=1.20)
    _note(fig); fig.savefig(path); plt.close(fig)


def amplitude_vs_speed(speeds, series, path, v_max=335):
    """series: list of (name, amp_mm, stall_frac, colour, label_xy)."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    keep = speeds <= v_max
    sp = speeds[keep]
    for i, (name, amp, stall, col, (lx, ly)) in enumerate(series):
        amp, stall = amp[keep], stall[keep]
        stuck = stall > 0.99
        y = np.where(stuck, np.nan, amp)
        if i < len(series) - 1:   # hide the flat "not bouncing" part so the last (proposed) line shows
            first = np.argmax(amp > 0.3) if (amp > 0.3).any() else len(amp)
            y[: max(first - 1, 0)] = np.nan
        ax.plot(sp, y, color=col, lw=2)
        if stuck.any():
            ax.plot(sp, np.where(stuck, 0.0, np.nan), color=col, lw=2.5, dashes=(1, 2))
        idx = np.where(amp > 1)[0]
        if len(idx):
            ax.plot(sp[idx[0]], amp[idx[0]], "o", ms=6, color=col, mec="white", mew=2, zorder=4)
        ax.text(lx, ly, name, fontsize=8.5, color=INK, va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(sp[0], v_max); ax.set_ylim(-0.6, 15)
    ax.set_xlabel("Speed (km/h)"); ax.set_ylabel("Bounce amplitude (± mm)")
    _title(ax, "When does each car start bouncing?",
           "Dots = onset. Dotted = stuck in the stall (no bounce, but downforce lost). Up to 335 km/h top speed.")
    _note(fig); fig.savefig(path); plt.close(fig)


def onset_validation(names, calc, sim, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    lo, hi = 240, 350
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1.2, dashes=(4, 3), zorder=1)
    ax.text(258, 252, "perfect agreement", color=INK2, fontsize=8, rotation=45, rotation_mode="anchor")
    # merge identical points into one label
    groups = {}
    for n, c, s in zip(names, calc, sim):
        groups.setdefault((round(c, 1), round(s, 1)), []).append(n)
    offsets = {0: (-10, 8)}
    for i, ((c, s), ns) in enumerate(sorted(groups.items())):
        ax.plot(c, s, "o", ms=9, color=S1, mec="white", mew=2, zorder=3)
        off = (-12, -26) if 335 <= c < 340 else (-12, 10)
        ax.annotate(" / ".join(ns) + f"\ncalc {c:.0f}, sim {s:.0f} km/h", (c, s), xytext=off,
                    textcoords="offset points", ha="right", fontsize=8, color=INK)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("Calculated onset speed (km/h)\n(static equilibrium analysis)")
    ax.set_ylabel("Simulated onset speed (km/h)\n(time-domain simulation)")
    err = max(abs(c - s) for c, s in zip(calc, sim))
    _title(ax, "Calculation vs simulation",
           f"Every case lands on the 1:1 line: worst difference {err:.1f} km/h.")
    _note(fig); fig.savefig(path); plt.close(fig)


def setup_map(g, markers, load_limit, path):
    K, H, D = g["K"] / 1e3, g["H"] * 1e3, g["downforce"]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    Dm = np.where(g["stable"], D, np.nan)
    blues = ListedColormap(plt.cm.Blues(np.linspace(0.15, 0.95, 256)))
    pc = ax.pcolormesh(K, H, Dm, cmap=blues, shading="nearest")
    unstable = np.where(g["stable"], np.nan, 1.0)
    ax.pcolormesh(K, H, unstable, cmap=ListedColormap(["#f3f3f3"]), shading="nearest")
    lv = np.where(g["stable"], g["load_var"], np.nan)
    ax.contour(K, H, lv, levels=[load_limit], colors=[INK], linewidths=1.2, linestyles="--")
    cb = fig.colorbar(pc, ax=ax, pad=0.02); cb.set_label("Downforce at 250 km/h on a bumpy road (kN)", color=INK2)
    cb.outline.set_visible(False)
    for name, k, h, mk in markers:
        ax.plot(k / 1e3, h * 1e3, mk, ms=11 if mk == "*" else 8, color=RED if mk != "*" else S4, mec=INK, mew=1, zorder=5)
        ax.annotate(name, (k / 1e3, h * 1e3), xytext=(8, 6), textcoords="offset points", fontsize=8.5, color=INK,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=6)
    ax.text(K.min() + 8, H.min() + 1.2, "grey = porpoises or stalls below 335 km/h", fontsize=8.5, color=INK2)
    ax.text(K.max() - 8, H.max() - 2.5, "right of dashed line: too stiff\n(tyre load variation > limit)",
            fontsize=8.5, color=INK, ha="right", va="top")
    ax.grid(False)
    ax.set_xlabel("Heave stiffness (kN/m)"); ax.set_ylabel("Static ride height (mm)")
    _title(ax, "Finding a porpoise-free setup (2022 floor)",
           "Each cell = one simulated car. Star = most corner downforce that is stable and not too stiff.")
    _note(fig); fig.savefig(path); plt.close(fig)


def scorecard(names, downforce, onset, colors, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.55 * len(names) + 1.8), sharey=True,
                                 gridspec_kw={"wspace": 0.08})
    y = np.arange(len(names))[::-1]
    on_plot = np.minimum(onset, 350)
    a1.barh(y, on_plot, height=0.56, color=colors)
    a1.axvline(335, color=INK, lw=1, dashes=(4, 3))
    a1.text(335, y.max() + 0.62, "top speed 335", fontsize=8, color=INK, ha="center")
    for yi, v in zip(y, onset):
        a1.text(min(v, 350) + 3, yi, "none ≤350" if v >= 350 else f"{v:.0f}", va="center", fontsize=8.5, color=INK)
    a1.set_xlim(200, 385); a1.set_xlabel("Porpoising onset speed (km/h)")
    a2.barh(y, downforce, height=0.56, color=colors)
    for yi, v in zip(y, downforce):
        a2.text(v + 0.15, yi, f"{v:.1f} kN", va="center", fontsize=8.5, color=INK)
    a2.set_xlim(0, max(downforce) * 1.2); a2.set_xlabel("Downforce at 250 km/h on a bumpy road (kN)")
    for ax in (a1, a2):
        ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    a1.set_yticks(y); a1.set_yticklabels(names)
    a1.text(0, 1.13, "Scorecard: which fix actually works?", fontsize=14, weight="bold", color=INK, transform=a1.transAxes)
    a1.text(0, 1.05, "Red = still porpoises below top speed. Blue = porpoise-free to 335 km/h. Baseline downforce is measured while bouncing.",
            fontsize=9.5, color=INK2, transform=a1.transAxes)
    _note(fig); fig.savefig(path); plt.close(fig)

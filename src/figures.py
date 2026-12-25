"""Manuscript figure generation (Figures 1-8 and Supplementary Figures S1-S4) in 1200 DPI PNG and vector PDF.

Reads serialized results from results/results.json and data/processed/, using
the Deep Nature (NPG-Dark) color palette, nested two-frame panel layouts,
2D bounding-box text repulsion, and atomic temporary-directory staging.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import (
    DATA_PROC_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    get_logger,
    load_ssot,
    record_sanity_gate,
    save_ssot,
)

plt.rcParams.update(
    {
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "text.color": "#0F172A",
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "axes.labelweight": "bold",
        "axes.labelcolor": "#0F172A",
        "axes.edgecolor": "#334155",
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "legend.fontsize": 7.1,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

NPG_DARK = {
    "crimson": "#9E2A2B",
    "crimson_deep": "#6B161B",
    "burgundy_dark": "#4A0E17",
    "cinnabar": "#E64B35",
    "ochre": "#C97A2B",
    "navy": "#1E3557",
    "navy_deep": "#0B1F3A",
    "chambray": "#3C5488",
    "pine": "#0F4C45",
    "pine_teal": "#0F6B5E",
    "persian_green": "#00A087",
    "shakespeare": "#4DBBD5",
    "apricot": "#F39B7F",
    "charcoal": "#2D3748",
    "slate": "#64748B",
    "plum": "#7A3E73",
    "bronze": "#7F4F24",
}

NPG_DIVERGING = LinearSegmentedColormap.from_list(
    "npg_diverging",
    ["#0B4F44", "#00A087", "#8ED8CC", "#F8FAFC", "#F39B7F", "#E64B35", "#8C1D24"],
)
NPG_SEQ_CRIMSON = LinearSegmentedColormap.from_list(
    "npg_seq_crimson",
    ["#FAF0EC", "#F5D0C5", "#F39B7F", "#E64B35", "#9E2A2B", "#4A0E17"],
)
NPG_BEESWARM = LinearSegmentedColormap.from_list(
    "npg_beeswarm",
    ["#1E3557", "#4DBBD5", "#CBD5E1", "#E64B35", "#8C1D24"],
)
NPG_TEAL_CRIMSON = LinearSegmentedColormap.from_list(
    "npg_teal_crimson",
    ["#0F4C45", "#4DBBD5", "#F39B7F", "#9E2A2B"],
)

PILLAR_COLORS = {
    "P1_Central_Adiposity": NPG_DARK["crimson"],
    "P2_Lipids_Hepatic": NPG_DARK["navy"],
    "P3_Familial_Obstetric": NPG_DARK["plum"],
    "P4_Nutrition_Lifestyle": NPG_DARK["pine_teal"],
    "P5_Hemodynamic_Renal": NPG_DARK["ochre"],
    "P6_WeightTraj_Sleep_Psych": NPG_DARK["slate"],
    "Demographics": NPG_DARK["shakespeare"],
    "Other": "#94A3B8",
}

PILLAR_SHORT = {
    "P1_Central_Adiposity": "P1: Central Adiposity",
    "P2_Lipids_Hepatic": "P2: Lipids & Hepatic",
    "P3_Familial_Obstetric": "P3: Familial & Obstetric",
    "P4_Nutrition_Lifestyle": "P4: Nutrition & Lifestyle",
    "P5_Hemodynamic_Renal": "P5: Hemodynamic & Renal",
    "P6_WeightTraj_Sleep_Psych": "P6: WeightTraj/Sleep/Psych",
    "Demographics": "Demographics",
}

MODEL_COLORS = {
    "Traditional_Clinical_Baseline": NPG_DARK["slate"],
    "Occam_ElasticNet_Core": NPG_DARK["shakespeare"],
    "XGBoost_CUDA_Hist": NPG_DARK["chambray"],
    "LightGBM_LeafWise": NPG_DARK["ochre"],
    "PathwayAware_T2DM_BINN": NPG_DARK["pine"],
    "Cardiometabolic_SuperLearner": NPG_DARK["crimson"],
}

MODEL_SHORT = {
    "Traditional_Clinical_Baseline": "Traditional Baseline",
    "Occam_ElasticNet_Core": "Occam ElasticNet Core",
    "XGBoost_CUDA_Hist": "XGBoost CUDA Hist",
    "LightGBM_LeafWise": "LightGBM LeafWise",
    "PathwayAware_T2DM_BINN": "6-Pillar BINN",
    "Cardiometabolic_SuperLearner": "SuperLearner Ensemble",
}

FROSTED_BBOX = dict(boxstyle="round,pad=0.14", facecolor="white", alpha=0.82, edgecolor="none")


def _repel_text_labels(
    ax: plt.Axes,
    points: List[Tuple[float, float, str]],
    fontsize: float = 6.8,
    max_iter: int = 240,
    color: str = "#1E293B",
    draw_arrows: bool = True,
    transparent_bbox: bool = False,
    avoid_points: Optional[np.ndarray] = None,
    avoid_diagonal: bool = False,
    initial_offsets: Optional[Dict[str, Tuple[float, float]]] = None,
) -> None:
    """Place scatter annotations via iterative 2D bounding-box repulsion."""
    if not points:
        return
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    dx_span = max(xlim[1] - xlim[0], 1e-6)
    dy_span = max(ylim[1] - ylim[0], 1e-6)

    bbox_kw = None if transparent_bbox else dict(
        boxstyle="round,pad=0.15", fc="white", ec="#CBD5E1", alpha=0.92, lw=0.5
    )

    texts, anchors = [], []
    for i, (px, py, lbl) in enumerate(points):
        if initial_offsets and lbl in initial_offsets:
            ox, oy = initial_offsets[lbl]
            tx = px + ox * dx_span
            ty = py + oy * dy_span
        else:
            ox = 0.045 * dx_span * (1 if i % 2 == 0 else -1)
            oy = 0.048 * dy_span * (1 if (i // 2) % 2 == 0 else -1)
            tx = px + ox
            ty = py + oy
        tx = min(max(tx, xlim[0] + 0.08 * dx_span), xlim[1] - 0.10 * dx_span)
        ty = min(max(ty, ylim[0] + 0.06 * dy_span), ylim[1] - 0.06 * dy_span)
        t = ax.text(
            tx, ty, lbl, fontsize=fontsize, color=color, fontweight="bold",
            ha="center", va="center", zorder=10, bbox=bbox_kw,
        )
        texts.append(t)
        anchors.append((px, py))

    ax_bb = ax.get_window_extent(renderer=renderer)
    inv_trans = ax.transData.inverted()
    pad_px = 6.0

    # Pre-transform background scatter coordinates for point-avoidance repulsion
    avoid_disp = None
    if avoid_points is not None and len(avoid_points) > 0:
        avoid_disp = ax.transData.transform(avoid_points)

    for _ in range(max_iter):
        fig.canvas.draw()
        bbs = [t.get_window_extent(renderer=renderer).expanded(1.12, 1.28) for t in texts]
        moved = False
        for i in range(len(texts)):
            disp_x, disp_y = ax.transData.transform(texts[i].get_position())
            shift_x, shift_y = 0.0, 0.0
            # Label-to-label repulsion
            for j in range(len(texts)):
                if i == j:
                    continue
                if bbs[i].overlaps(bbs[j]):
                    cx_i, cy_i = 0.5 * (bbs[i].x0 + bbs[i].x1), 0.5 * (bbs[i].y0 + bbs[i].y1)
                    cx_j, cy_j = 0.5 * (bbs[j].x0 + bbs[j].x1), 0.5 * (bbs[j].y0 + bbs[j].y1)
                    vx, vy = cx_i - cx_j, cy_i - cy_j
                    if abs(vx) < 1e-2 and abs(vy) < 1e-2:
                        vx, vy = (1.0 if i > j else -1.0), (1.0 if i % 2 == 0 else -1.0)
                    ox_ov = min(bbs[i].x1, bbs[j].x1) - max(bbs[i].x0, bbs[j].x0) + pad_px
                    oy_ov = min(bbs[i].y1, bbs[j].y1) - max(bbs[i].y0, bbs[j].y0) + pad_px
                    if oy_ov <= ox_ov * 1.45:
                        shift_y += (0.58 * oy_ov) * (1.0 if vy >= 0 else -1.0)
                        shift_x += (0.14 * ox_ov) * (1.0 if vx >= 0 else -1.0)
                    else:
                        shift_x += (0.58 * ox_ov) * (1.0 if vx >= 0 else -1.0)
                        shift_y += (0.14 * oy_ov) * (1.0 if vy >= 0 else -1.0)
                    moved = True

            # Label-to-point repulsion
            if avoid_disp is not None:
                px0, py0, px1, py1 = bbs[i].x0 - 5.0, bbs[i].y0 - 5.0, bbs[i].x1 + 5.0, bbs[i].y1 + 5.0
                inside = (
                    (avoid_disp[:, 0] >= px0) & (avoid_disp[:, 0] <= px1)
                    & (avoid_disp[:, 1] >= py0) & (avoid_disp[:, 1] <= py1)
                )
                if np.any(inside):
                    cx_i, cy_i = 0.5 * (bbs[i].x0 + bbs[i].x1), 0.5 * (bbs[i].y0 + bbs[i].y1)
                    hit_pts = avoid_disp[inside]
                    mean_dx = cx_i - float(np.mean(hit_pts[:, 0]))
                    mean_dy = cy_i - float(np.mean(hit_pts[:, 1]))
                    norm = max(math.hypot(mean_dx, mean_dy), 1e-3)
                    shift_x += 7.5 * (mean_dx / norm)
                    shift_y += 7.5 * (mean_dy / norm)
                    moved = True

            # Optional diagonal y=x repulsion (Panel 1C)
            if avoid_diagonal:
                d_x, d_y = texts[i].get_position()
                if abs(d_y - d_x) < 0.11 * dx_span:
                    sign_d = 1.0 if (d_y >= d_x) else -1.0
                    shift_x -= 4.0 * sign_d
                    shift_y += 4.0 * sign_d
                    moved = True

            anc_dx, anc_dy = ax.transData.transform(anchors[i])
            if abs(disp_x - anc_dx) > 95:
                shift_x -= 0.05 * (disp_x - anc_dx)
            if abs(disp_y - anc_dy) > 75:
                shift_y -= 0.05 * (disp_y - anc_dy)
            nx = min(max(disp_x + shift_x, ax_bb.x0 + bbs[i].width * 0.55 + 4.0), ax_bb.x1 - bbs[i].width * 0.55 - 4.0)
            ny = min(max(disp_y + shift_y, ax_bb.y0 + bbs[i].height * 0.55 + 4.0), ax_bb.y1 - bbs[i].height * 0.55 - 4.0)
            new_data = inv_trans.transform((nx, ny))
            texts[i].set_position((float(new_data[0]), float(new_data[1])))
        if not moved:
            break

    if draw_arrows:
        fig.canvas.draw()
        for t, (px, py) in zip(texts, anchors):
            bb = t.get_window_extent(renderer=renderer)
            anc_disp = ax.transData.transform((px, py))
            cx = min(max(anc_disp[0], bb.x0), bb.x1)
            cy = min(max(anc_disp[1], bb.y0), bb.y1)
            vx, vy = cx - anc_disp[0], cy - anc_disp[1]
            dist = math.hypot(vx, vy)
            if dist > 4.0:
                end_disp = (anc_disp[0] + vx * max(0.0, (dist - 3.5) / dist), anc_disp[1] + vy * max(0.0, (dist - 3.5) / dist))
                end_data = inv_trans.transform(end_disp)
                ax.plot([px, float(end_data[0])], [py, float(end_data[1])], color="#64748B", lw=0.65, alpha=0.78, zorder=4)


def _finalize_two_frame_figure(
    fig: plt.Figure,
    panels: List[Dict[str, Any]],
    nrows: int,
    ncols: int,
    width_ratios: Optional[Sequence[float]] = None,
    height_ratios: Optional[Sequence[float]] = None,
    gap_in: float = 0.16,
    header_in: float = 0.36,
    inner_pad_in: float = 0.13,
    outer_canvas_pad_in: float = 0.06,
) -> List[Any]:
    """Partition the outer figure frame into exact uniform-gutter panel cards
    (outer-to-panel == horizontal inter-panel == vertical inter-panel == gap_in inches),
    fit every panel's axes/colorbars/labels strictly inside its card, and draw both frames."""
    fig_w, fig_h = [float(v) for v in fig.get_size_inches()]
    dx_gap = gap_in / fig_w
    dy_gap = gap_in / fig_h
    hdr_h = header_in / fig_h
    pad_x = inner_pad_in / fig_w
    pad_b = inner_pad_in / fig_h
    pad_t = 0.10 / fig_h

    ox0 = outer_canvas_pad_in / fig_w
    ox1 = 1.0 - ox0
    oy0 = outer_canvas_pad_in / fig_h
    oy1 = 1.0 - oy0

    gx0, gx1 = ox0 + dx_gap, ox1 - dx_gap
    gy0, gy1 = oy0 + dy_gap, oy1 - dy_gap

    wr = [float(v) for v in (width_ratios if width_ratios is not None else [1.0] * ncols)]
    hr = [float(v) for v in (height_ratios if height_ratios is not None else [1.0] * nrows)]
    avail_w = (gx1 - gx0) - (ncols - 1) * dx_gap
    avail_h = (gy1 - gy0) - (nrows - 1) * dy_gap
    col_ws = [avail_w * (w / sum(wr)) for w in wr]
    row_hs = [avail_h * (h / sum(hr)) for h in hr]

    col_x0, col_x1 = [], []
    cur_x = gx0
    for w_c in col_ws:
        col_x0.append(cur_x)
        col_x1.append(cur_x + w_c)
        cur_x += w_c + dx_gap

    row_y0, row_y1 = [], []
    cur_y = gy1
    for h_r in row_hs:
        row_y1.append(cur_y)
        row_y0.append(cur_y - h_r)
        cur_y -= h_r + dy_gap

    inv_fig = fig.transFigure.inverted()
    cards: List[Dict[str, Any]] = []
    for p in panels:
        r0, r1 = p["rows"]
        c0, c1 = p["cols"]
        x0, x1 = col_x0[c0], col_x1[c1 - 1]
        y0, y1 = row_y0[r1 - 1], row_y1[r0]
        cards.append(
            {
                "panel": p,
                "tag": p["tag"],
                "title": p["title"],
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "tx0": x0 + pad_x,
                "ty0": y0 + pad_b,
                "tx1": x1 - pad_x,
                "ty1": y1 - hdr_h - pad_t,
            }
        )

    def _fit_all_cards(n_iters: int = 4) -> None:
        cb_w = 0.14 / fig_w
        cb_gap = 0.08 / fig_w
        for _ in range(n_iters):
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for c in cards:
                p = c["panel"]
                ax = p["ax"]
                cbar_ax = p.get("cbar_ax")
                extra_axes = list(p.get("extra_axes", []))
                tx0, ty0, tx1, ty1 = c["tx0"], c["ty0"], c["tx1"], c["ty1"]

                if cbar_ax is not None:
                    bb_main = ax.get_tightbbox(renderer=renderer)
                    bb_cb = cbar_ax.get_tightbbox(renderer=renderer)
                    if bb_main is None or bb_cb is None:
                        continue
                    f_main = bb_main.transformed(inv_fig)
                    f_cb = bb_cb.transformed(inv_fig)
                    act_main = ax.get_position(original=False)
                    act_cb = cbar_ax.get_position(original=False)

                    sk_l = max(0.0, float(act_main.x0 - f_main.x0))
                    sk_b = max(0.0, float(act_main.y0 - f_main.y0))
                    sk_t = max(0.0, float(f_main.y1 - act_main.y1))
                    sk_mr = max(0.0, float(f_main.x1 - act_main.x1))
                    sk_cbr = max(0.0, float(f_cb.x1 - act_cb.x1))

                    nx0 = tx0 + sk_l
                    ny0 = ty0 + sk_b
                    nw = max((tx1 - sk_mr - cb_gap - cb_w - sk_cbr) - nx0, 0.05)
                    nh = max((ty1 - sk_t) - ny0, 0.05)
                    ax.set_position([nx0, ny0, nw, nh])
                    ax.apply_aspect()
                    act_new = ax.get_position(original=False)
                    cb_h = act_new.height * 0.82
                    cb_y0 = act_new.y0 + 0.5 * (act_new.height - cb_h)
                    cbar_ax.set_position([act_new.x1 + sk_mr + cb_gap, cb_y0, cb_w, cb_h])
                else:
                    ax_group = [ax] + extra_axes
                    x0s, y0s, x1s, y1s = [], [], [], []
                    for a in ax_group:
                        bb = a.get_tightbbox(renderer=renderer)
                        if bb is not None:
                            fb = bb.transformed(inv_fig)
                            x0s.append(float(fb.x0)); y0s.append(float(fb.y0))
                            x1s.append(float(fb.x1)); y1s.append(float(fb.y1))
                    if not x0s:
                        continue
                    act = ax.get_position(original=False)
                    sk_l = max(0.0, float(act.x0 - min(x0s)))
                    sk_r = max(0.0, float(max(x1s) - act.x1))
                    sk_b = max(0.0, float(act.y0 - min(y0s)))
                    sk_t = max(0.0, float(max(y1s) - act.y1))
                    nx0 = tx0 + sk_l
                    ny0 = ty0 + sk_b
                    nw = max((tx1 - sk_r) - nx0, 0.05)
                    nh = max((ty1 - sk_t) - ny0, 0.05)
                    ax.set_position([nx0, ny0, nw, nh])
                    for ea in extra_axes:
                        if ea.get_axes_locator() is None:
                            ea.set_position([nx0, ny0, nw, nh])

    _fit_all_cards(n_iters=4)

    # Run panel post-fit callbacks (pixel-accurate legends/stacked callout boxes)
    has_hooks = False
    for c in cards:
        hook = c["panel"].get("post_fit")
        if hook is not None:
            hook()
            has_hooks = True
    if has_hooks:
        _fit_all_cards(n_iters=2)
        for c in cards:
            hook = c["panel"].get("post_fit")
            if hook is not None:
                hook()

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # Final safety guard ensuring zero protrusion beyond any Frame 2 border
    safe_x = 0.07 / fig_w
    safe_y = 0.07 / fig_h
    for c in cards:
        p = c["panel"]
        ax = p["ax"]
        cbar_ax = p.get("cbar_ax")
        extra_axes = list(p.get("extra_axes", []))
        ax_group = [ax] + extra_axes + ([cbar_ax] if cbar_ax is not None else [])
        x0s, y0s, x1s, y1s = [], [], [], []
        for a in ax_group:
            bb = a.get_tightbbox(renderer=renderer)
            if bb is not None:
                fb = bb.transformed(inv_fig)
                x0s.append(float(fb.x0)); y0s.append(float(fb.y0))
                x1s.append(float(fb.x1)); y1s.append(float(fb.y1))
        if not x0s:
            continue
        over_l = max(0.0, (c["x0"] + safe_x) - min(x0s))
        over_r = max(0.0, max(x1s) - (c["x1"] - safe_x))
        over_b = max(0.0, (c["y0"] + safe_y) - min(y0s))
        over_t = max(0.0, max(y1s) - (c["y1"] - hdr_h - safe_y))
        if over_l > 0.0 or over_r > 0.0 or over_b > 0.0 or over_t > 0.0:
            pos = ax.get_position(original=True)
            nx0 = pos.x0 + over_l
            ny0 = pos.y0 + over_b
            nw = max(pos.width - over_l - over_r, 0.05)
            nh = max(pos.height - over_b - over_t, 0.05)
            ax.set_position([nx0, ny0, nw, nh])
            if cbar_ax is not None:
                ax.apply_aspect()
                act_new = ax.get_position(original=False)
                cb_p = cbar_ax.get_position(original=False)
                cb_h = act_new.height * 0.82
                cbar_ax.set_position([act_new.x1 + 0.08 / fig_w, act_new.y0 + 0.5 * (act_new.height - cb_h), cb_p.width, cb_h])
            for ea in extra_axes:
                if ea.get_axes_locator() is None:
                    ea.set_position([nx0, ny0, nw, nh])
            if p.get("post_fit") is not None:
                p["post_fit"]()

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    extra_artists: List[Any] = []
    r_card = 0.06 / fig_w
    r_outer = 0.08 / fig_w
    mut_asp = fig_w / fig_h

    # Draw Frame 2 cards and top-left panel headers
    for c in cards:
        w_c = c["x1"] - c["x0"]
        h_c = c["y1"] - c["y0"]

        hdr_rect = mpatches.Rectangle(
            (c["x0"] + 0.0008, c["y1"] - hdr_h),
            w_c - 0.0016,
            hdr_h - 0.0008,
            transform=fig.transFigure,
            facecolor="#EEF2F6",
            edgecolor="none",
            zorder=-9,
        )
        fig.add_artist(hdr_rect)
        extra_artists.append(hdr_rect)

        sep_line = plt.Line2D(
            [c["x0"] + 0.0012, c["x1"] - 0.0012],
            [c["y1"] - hdr_h, c["y1"] - hdr_h],
            transform=fig.transFigure,
            color="#CBD5E1",
            linewidth=0.65,
            zorder=-8,
        )
        fig.add_artist(sep_line)
        extra_artists.append(sep_line)

        card_patch = mpatches.FancyBboxPatch(
            (c["x0"], c["y0"]),
            w_c,
            h_c,
            boxstyle=f"round,pad=0.0,rounding_size={r_card:.5f}",
            mutation_aspect=mut_asp,
            transform=fig.transFigure,
            facecolor="none",
            edgecolor="#94A3B8",
            linewidth=0.95,
            zorder=20,
        )
        fig.add_artist(card_patch)
        extra_artists.append(card_patch)

        hdr_mid_y = c["y1"] - 0.50 * hdr_h
        tag_x = c["x0"] + 0.11 / fig_w
        tag_t = fig.text(
            tag_x,
            hdr_mid_y,
            c["tag"],
            fontsize=10.0,
            fontweight="bold",
            color="#FFFFFF",
            ha="left",
            va="center",
            zorder=22,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#1E293B", edgecolor="#0F172A", lw=0.6),
        )
        extra_artists.append(tag_t)

        fig.canvas.draw()
        tag_bb_fig = tag_t.get_window_extent(renderer=renderer).transformed(inv_fig)
        title_x = float(tag_bb_fig.x1) + 0.09 / fig_w

        title_fs = 8.9
        title_t = fig.text(
            title_x,
            hdr_mid_y,
            c["title"],
            fontsize=title_fs,
            fontweight="bold",
            color="#0F172A",
            ha="left",
            va="center",
            zorder=22,
        )
        while title_fs > 6.5:
            fig.canvas.draw()
            t_bb = title_t.get_window_extent(renderer=renderer).transformed(inv_fig)
            if float(t_bb.x1) <= c["x1"] - 0.10 / fig_w:
                break
            title_fs -= 0.35
            title_t.set_fontsize(title_fs)
        extra_artists.append(title_t)

    # Draw Outer Figure Frame (Frame 1) at exact uniform gap_in around all panel cards
    outer_patch = mpatches.FancyBboxPatch(
        (ox0, oy0),
        ox1 - ox0,
        oy1 - oy0,
        boxstyle=f"round,pad=0.0,rounding_size={r_outer:.5f}",
        mutation_aspect=mut_asp,
        transform=fig.transFigure,
        facecolor="none",
        edgecolor="#334155",
        linewidth=1.20,
        zorder=25,
    )
    fig.add_artist(outer_patch)
    extra_artists.append(outer_patch)
    return extra_artists


def _save_fig(fig: plt.Figure, stem: str, extra_artists: Optional[Sequence[Any]] = None) -> Tuple[Path, Path]:
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    tmp_dir = Path(tempfile.gettempdir())
    png_tmp = tmp_dir / f"t2d_{stem}_{os.getpid()}.png"
    pdf_tmp = tmp_dir / f"t2d_{stem}_{os.getpid()}.pdf"
    save_kw: Dict[str, Any] = {"bbox_inches": "tight", "pad_inches": 0.06}
    if extra_artists:
        save_kw["bbox_extra_artists"] = list(extra_artists)
    fig.savefig(png_tmp, dpi=1200, **save_kw)
    fig.savefig(pdf_tmp, **save_kw)
    plt.close(fig)
    for src, dst in [(png_tmp, png_path), (pdf_tmp, pdf_path)]:
        for _ in range(12):
            try:
                if dst.exists():
                    dst.unlink()
                shutil.move(str(src), str(dst))
                break
            except OSError:
                time.sleep(1.5)
        else:
            shutil.copyfile(src, dst)
            src.unlink(missing_ok=True)
    return png_path, pdf_path


def _align_vertical_boxes_left(
    ax: plt.Axes,
    items: List[Tuple[str, Any]],
    x_left: float = 0.025,
    y_top: float = 0.965,
    v_gap: float = 0.022,
) -> None:
    """Align a stack of text boxes and legend along an identical left axis x-coordinate."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    inv_ax = ax.transAxes.inverted()

    curr_y = y_top
    for kind, obj in items:
        if kind == "text":
            obj.set_position((x_left, curr_y))
            obj.set_ha("left")
            obj.set_va("top")
            fig.canvas.draw()
            bb_ax = obj.get_window_extent(renderer=renderer).transformed(inv_ax)
            dx_corr = x_left - float(bb_ax.x0)
            dy_corr = curr_y - float(bb_ax.y1)
            obj.set_position((x_left + dx_corr, curr_y + dy_corr))
            fig.canvas.draw()
            bb_ax = obj.get_window_extent(renderer=renderer).transformed(inv_ax)
            curr_y = float(bb_ax.y0) - v_gap
        elif kind == "legend":
            obj.set_bbox_to_anchor((x_left, curr_y), transform=ax.transAxes)
            fig.canvas.draw()
            bb_ax = obj.get_window_extent(renderer=renderer).transformed(inv_ax)
            dx_corr = x_left - float(bb_ax.x0)
            dy_corr = curr_y - float(bb_ax.y1)
            obj.set_bbox_to_anchor((x_left + dx_corr, curr_y + dy_corr), transform=ax.transAxes)
            fig.canvas.draw()
            bb_ax = obj.get_window_extent(renderer=renderer).transformed(inv_ax)
            curr_y = float(bb_ax.y0) - v_gap


def plot_fig1(ssot: Dict[str, Any]) -> Tuple[Path, Path]:
    s1 = ssot["stages"]["stage1_nhanes"]
    s2 = ssot["stages"]["stage2_stats_ortho"]
    fd, fp, fl = s1["discovery_flowchart"], s1["external_p_flowchart"], s1["external_l_flowchart"]
    ortho = s2["orthogonalization"]
    rep = s2["cross_cohort_replication"]
    st_df = pd.DataFrame(s2["feature_statistics"])

    fig = plt.figure(figsize=(14.4, 11.2))
    gs = gridspec.GridSpec(2, 2, left=0.07, right=0.97, top=0.93, bottom=0.07, wspace=0.28, hspace=0.40)

    # Panel A: Multi-Cycle NHANES Inclusion & Sensitivity Architecture
    axA = fig.add_subplot(gs[0, 0])
    stages_lbl = ["Eligible Adults\n" + r"($\geq$20y)", "Non-Fasting\nSensitivity", "Fasting Panel\nComplete", "Primary Binary\n(T2D + Norm)", "Prediabetes\nContinuum", "Undiagnosed\nT2D Only"]
    d_vals = [fd["n_eligible_adults"], fd["n_nonfasting_binary"], fd["n_fasting_complete_panel"], fd["n_fasting_primary_binary"], fd["n_fasting_prediabetes_audit"], fd["n_fasting_undiagnosed_t2d"]]
    p_vals = [fp["n_eligible_adults"], fp["n_nonfasting_binary"], fp["n_fasting_complete_panel"], fp["n_fasting_primary_binary"], fp["n_fasting_prediabetes_audit"], fp["n_fasting_undiagnosed_t2d"]]
    l_vals = [fl["n_eligible_adults"], fl["n_nonfasting_binary"], fl["n_fasting_complete_panel"], fl["n_fasting_primary_binary"], fl["n_fasting_prediabetes_audit"], fl["n_fasting_undiagnosed_t2d"]]
    x = np.arange(len(stages_lbl))
    w = 0.27
    b1 = axA.bar(x - w, d_vals, width=w, color=NPG_DARK["navy"], label=f"Discovery G+H+I 2011-16 (T2D={fd['n_fasting_t2d']:,})")
    b2 = axA.bar(x, p_vals, width=w, color=NPG_DARK["crimson"], label=f"External P 2017-20 (T2D={fp['n_fasting_t2d']:,})")
    b3 = axA.bar(x + w, l_vals, width=w, color=NPG_DARK["pine"], label=f"Post-Pandemic L 2021-23 (T2D={fl['n_fasting_t2d']:,})")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2, h + 220, f"{int(h):,}", ha="center", va="bottom", fontsize=5.3, rotation=45)
    axA.set_xticks(x)
    axA.set_xticklabels(stages_lbl, fontsize=6.8)
    axA.set_ylabel("Participants (N)")
    axA.set_ylim(0, max(d_vals) * 1.24)
    axA.legend(loc="upper right", fontsize=6.6)

    # Panel B: Signal-Preserving Gram Orthogonalization
    axB = fig.add_subplot(gs[0, 1])
    cats = [
        "Discovery G+H+I\n" + r"Pre-$\Omega$",
        "Discovery G+H+I\n" + r"Post-$\Omega$",
        "External P\n" + r"Pre-$\Omega$",
        "External P\n" + r"Post-$\Omega$",
    ]
    r2s = [
        ortho["discovery_nuisance_r2_pre"] * 100.0, ortho["discovery_nuisance_r2_post"] * 100.0,
        ortho["external_nuisance_r2_pre"] * 100.0, ortho["external_nuisance_r2_post"] * 100.0,
    ]
    bars_b = axB.bar(cats, r2s, color=[NPG_DARK["crimson"], NPG_DARK["pine"], NPG_DARK["cinnabar"], NPG_DARK["chambray"]], width=0.50, edgecolor="#1E293B", lw=0.6)
    for bar, v in zip(bars_b, r2s):
        axB.text(bar.get_x() + bar.get_width() / 2, v + max(r2s) * 0.03, f"{v:.3f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axB.set_ylabel(r"Mean Nuisance Variance Explained $R^2$ (%)")
    axB.set_ylim(0, max(r2s) * 1.44)
    axB.text(
        0.03, 0.94,
        f"Ridge Cholesky ($\\lambda = 1.0$) | 91.6% Nuisance Attenuation\nTarget Hedges' g preservation Pearson r = {ortho['target_signal_hedges_g_pearson_r']:.4f}",
        transform=axB.transAxes, fontsize=7.0, va="top",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec="#475569", lw=0.8),
    )

    # Panel C: Cross-Cohort Hedges' g Replication with transparent, collision-free annotations
    axC = fig.add_subplot(gs[1, 0])
    rep_df = st_df.loc[st_df["disc_hedges_g"].notna() & st_df["ext_hedges_g"].notna()].copy()
    lim = max(rep_df["disc_hedges_g"].abs().max(), rep_df["ext_hedges_g"].abs().max()) * 1.18
    axC.plot([-lim, lim], [-lim, lim], ls="--", color="#94A3B8", lw=0.9, zorder=1)
    axC.axhline(0, color="#CBD5E1", lw=0.6, zorder=1)
    axC.axvline(0, color="#CBD5E1", lw=0.6, zorder=1)
    for pname, grp in rep_df.groupby("pillar"):
        axC.scatter(grp["disc_hedges_g"], grp["ext_hedges_g"], s=42, color=PILLAR_COLORS.get(pname, "#555"),
                    label=PILLAR_SHORT.get(pname, pname), edgecolor="white", lw=0.5, alpha=0.92, zorder=3)
    axC.set_xlim(-lim, lim)
    axC.set_ylim(-lim, lim)
    axC.set_xlabel("Discovery (NHANES G+H+I, 2011-2016) Hedges' g")
    axC.set_ylabel("Primary External (NHANES P, 2017-2020) Hedges' g")
    fig1_pillar_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=c,
                   markeredgecolor="white", markeredgewidth=0.5, markersize=5.8, label=PILLAR_SHORT.get(k, k))
        for k, c in PILLAR_COLORS.items() if k != "Other"
    ]
    axC.legend(
        handles=fig1_pillar_handles,
        loc="lower right",
        fontsize=5.9,
        ncol=1,
        framealpha=0.95,
        edgecolor="#CBD5E1",
        borderpad=0.30,
        labelspacing=0.25,
        handletextpad=0.35,
    )

    top_rep = rep_df.reindex(rep_df["disc_hedges_g"].abs().sort_values(ascending=False).index).head(9)
    # Explicit transparent-background label positions fanned clear of the diagonal and scatter points
    fig1c_pos = {
        "Age": (0.86, 1.40),
        "WHtR": (0.45, 1.32),
        "BMXWAIST": (0.34, 1.13),
        "BRI": (1.28, 0.80),
        "AIP": (0.28, 0.94),
        "BMXBMI": (0.20, 0.72),
        "PP": (1.16, 0.56),
        "SBP": (1.24, 0.34),
        "Max_Lifetime_Wt_kg": (0.04, 0.48),
    }
    for _, r in top_rep.iterrows():
        feat = str(r["feature"])
        px, py = float(r["disc_hedges_g"]), float(r["ext_hedges_g"])
        tx, ty = fig1c_pos.get(feat, (px - 0.35, py + 0.25))
        axC.annotate(
            feat,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.5,
            fontweight="bold",
            color="#1E293B",
            ha="center",
            va="center",
            zorder=10,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65, shrinkA=3, shrinkB=4, alpha=0.80),
        )

    # Panel D: Hybrid Frequentist-Bayesian Volcano Plot with transparent labels clear of points & lines
    axD = fig.add_subplot(gs[1, 1])
    core_st = st_df.loc[st_df["disc_neg_log10_p"].notna()].copy()
    for pname, grp in core_st.groupby("pillar"):
        sz = np.clip(np.abs(grp["disc_log10_bf10"].to_numpy()), 0.5, 120.0) * 1.35 + 18.0
        axD.scatter(grp["disc_hedges_g"], grp["disc_neg_log10_p"], s=sz, color=PILLAR_COLORS.get(pname, "#555"), edgecolor="white", lw=0.5, alpha=0.88, zorder=3)
    axD.axhline(-math.log10(0.05), color="#94A3B8", ls=":", lw=0.9, zorder=1)
    axD.axvline(0.0, color="#CBD5E1", lw=0.6, zorder=1)
    axD.set_xlim(core_st["disc_hedges_g"].min() - 0.20, core_st["disc_hedges_g"].max() + 0.32)
    axD.set_ylim(-6.0, core_st["disc_neg_log10_p"].max() * 1.16)
    axD.set_xlabel("Discovery (G+H+I, N=3,944) Hedges' g")
    axD.set_ylabel(r"Analytic $-\log_{10}(p)$ [No Float64 Underflow]")
    axD.legend(
        handles=fig1_pillar_handles,
        loc="upper left",
        fontsize=5.8,
        ncol=1,
        framealpha=0.95,
        edgecolor="#CBD5E1",
        borderpad=0.28,
        labelspacing=0.24,
        handletextpad=0.35,
    )

    top_vol = core_st.head(10)
    fig1d_pos = {
        "Age": (0.76, 300.0),
        "WHtR": (0.58, 250.0),
        "BMXWAIST": (0.52, 212.0),
        "BRI": (1.33, 188.0),
        "SBP": (1.30, 145.0),
        "AIP": (0.36, 174.0),
        "BMXBMI": (1.28, 112.0),
        "PP": (1.30, 78.0),
        "Max_Lifetime_Wt_kg": (0.22, 132.0),
        "Family_History_T2D": (0.14, 96.0),
    }
    for _, r in top_vol.iterrows():
        feat = str(r["feature"])
        px, py = float(r["disc_hedges_g"]), float(r["disc_neg_log10_p"])
        lbl = f"{feat} (BF={r['disc_log10_bf10']:.0f})"
        tx, ty = fig1d_pos.get(feat, (px - 0.35, py + 25.0))
        axD.annotate(
            lbl,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.2,
            fontweight="bold",
            color="#1E293B",
            ha="center",
            va="center",
            zorder=10,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65, shrinkA=3, shrinkB=5, alpha=0.80),
        )

    panels = [
        {"tag": "A", "title": "Multi-Cycle NHANES (2011-2023) Architecture (0 SEQN Overlap)", "ax": axA, "rows": (0, 1), "cols": (0, 1)},
        {"tag": "B", "title": f"Signal-Preserving Gram Orthogonalization (Target g r = {ortho['target_signal_hedges_g_pearson_r']:.4f})", "ax": axB, "rows": (0, 1), "cols": (1, 2)},
        {"tag": "C", "title": f"6-Pillar Effect-Size Replication (P: r={rep['pearson_r']:.4f} | L: r={rep['post_pandemic_l_pearson_r']:.4f})", "ax": axC, "rows": (1, 2), "cols": (0, 1)},
        {"tag": "D", "title": r"Hybrid Frequentist-Bayesian Volcano (Point Size $\sim |\log_{10}\mathrm{BF}_{10}|$)", "ax": axD, "rows": (1, 2), "cols": (1, 2)},
    ]
    extra = _finalize_two_frame_figure(fig, panels, nrows=2, ncols=2)
    return _save_fig(fig, "Fig1_Study_Design_Cohort_Replication_and_Orthogonalization", extra_artists=extra)


def plot_figs1(ssot: Dict[str, Any]) -> Tuple[Path, Path]:
    s3 = ssot["stages"]["stage3_stability"]
    stab_df = pd.DataFrame(s3["stability_table"])
    cv_df = pd.DataFrame(s3["cv_curve"])
    k_star = int(s3["k_star_1se"])

    fig = plt.figure(figsize=(14.8, 10.6))
    gs = gridspec.GridSpec(2, 2, left=0.12, right=0.97, top=0.93, bottom=0.07, height_ratios=[1.12, 0.88], width_ratios=[1.22, 1.0], wspace=0.34, hspace=0.40)

    # Panel A: 6-Pillar Randomized ElasticNet Stability Ranking
    axA = fig.add_subplot(gs[:, 0])
    show_df = stab_df.head(25).iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(show_df))
    colors = [PILLAR_COLORS.get(p, "#555") for p in show_df["pillar"]]
    axA.hlines(y_pos, 0, show_df["selection_prob"], color=colors, lw=2.0, alpha=0.85, zorder=2)
    axA.scatter(show_df["selection_prob"], y_pos, color=colors, s=52, edgecolor="white", lw=0.6, zorder=4)
    cutoff_pi = float(stab_df.loc[k_star - 1, "selection_prob"])
    axA.axvline(cutoff_pi, color=NPG_DARK["crimson"], ls="--", lw=1.25, zorder=2)
    axA.set_yticks(y_pos)
    axA.set_yticklabels([f"{r['feature']} {'*' if r['in_core_1se'] else ''}" for _, r in show_df.iterrows()], fontsize=7.3)
    axA.set_xlabel(r"Empirical Selection Probability $\Pi_j$ ($B = 5,000$ CUDA Subsamples, G+H+I)")
    axA.set_xlim(0, 1.13)
    for yi, (_, r) in enumerate(show_df.iterrows()):
        axA.text(
            r["selection_prob"] + 0.017,
            yi,
            f"{r['selection_prob']:.3f}",
            va="center",
            ha="left",
            fontsize=6.4,
            color="#1E293B",
            zorder=7,
            bbox=FROSTED_BBOX,
        )
    # Pillar legend shifted left of vertical orange cutoff line (x=0.923 -> axes ~0.817)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=6.2, label=PILLAR_SHORT.get(k, k))
        for k, c in PILLAR_COLORS.items() if k != "Other"
    ]
    leg_pillars = axA.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.79, 0.015),
        fontsize=6.1,
        borderaxespad=0.0,
        framealpha=0.95,
    )
    axA.add_artist(leg_pillars)

    # Compact separate callout legend box directly above the main legend, clear of the cutoff line
    cutoff_handle = [
        plt.Line2D([0], [0], color=NPG_DARK["crimson"], ls="--", lw=1.3, label=f"1-SE Core Cutoff ($K^*$={k_star}, $\\Pi$={cutoff_pi:.3f})")
    ]
    leg_cutoff = axA.legend(
        handles=cutoff_handle,
        loc="lower right",
        bbox_to_anchor=(0.79, 0.25),
        fontsize=6.0,
        borderaxespad=0.0,
        facecolor="#FDF2F2",
        edgecolor=NPG_DARK["crimson"],
        framealpha=0.95,
    )

    def _align_figs1a_cutoff() -> None:
        fig.canvas.draw()
        leg_bb_ax = leg_pillars.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(axA.transAxes.inverted())
        leg_cutoff.set_bbox_to_anchor((float(leg_bb_ax.x1), float(leg_bb_ax.y1) + 0.014), transform=axA.transAxes)

    # Panel B: 1-SE Parsimony Curve
    axB = fig.add_subplot(gs[0, 1])
    ks, aucs, ses = cv_df["K"].to_numpy(), cv_df["mean_auroc"].to_numpy(), cv_df["se_auroc"].to_numpy()
    axB.plot(ks, aucs, color=NPG_DARK["navy"], lw=2.0, marker="o", ms=3.2, label=r"5-Fold Cycle$\times$Outcome CV AUROC")
    axB.fill_between(ks, aucs - ses, aucs + ses, color=NPG_DARK["shakespeare"], alpha=0.22, label=r"$\pm$ 1 SE Band")
    axB.axhline(s3["one_se_threshold"], color=NPG_DARK["slate"], ls="--", lw=1.1, label=f"1-SE Floor ({s3['one_se_threshold']:.4f})")
    axB.axvline(k_star, color=NPG_DARK["crimson"], ls="-.", lw=1.4, label=f"Locked $K^*_{{\\mathrm{{1SE}}}}$ = {k_star} ({s3['pillars_covered_k_star']}/6 Pillars)")
    axB.scatter([k_star], [s3["auroc_k_star_cv"]], color=NPG_DARK["crimson"], s=85, zorder=5, edgecolor="white", lw=0.8)
    axB.set_xlabel("Signature Size (K Stability-Ranked Predictors)")
    axB.set_ylabel("Discovery 5-Fold CV AUROC")
    axB.legend(loc="lower right", fontsize=6.7)

    # Panel C: Multicollinearity Audit with legend shifted left of VIF=5.0 vertical dashed line
    axC = fig.add_subplot(gs[1, 1])
    core_df = stab_df.loc[stab_df["in_core_1se"]].copy().sort_values("core_vif", ascending=True)
    yc = np.arange(len(core_df))
    axC.barh(yc, core_df["core_vif"], color=[PILLAR_COLORS.get(p, NPG_DARK["slate"]) for p in core_df["pillar"]], alpha=0.90, edgecolor="white")
    axC.axvline(5.0, color=NPG_DARK["crimson"], ls="--", lw=1.15, label="VIF = 5.0 Threshold")
    axC.set_yticks(yc)
    axC.set_yticklabels(core_df["feature"], fontsize=7.3)
    axC.set_xlim(0, 5.55)
    axC.set_xlabel("Variance Inflation Factor (VIF) Inside Locked Core")
    max_vif = float(core_df["core_vif"].max())
    axC.legend(loc="lower right", bbox_to_anchor=(0.865, 0.03), fontsize=6.9, borderaxespad=0.0)

    panels = [
        {"tag": "A", "title": "6-Pillar Randomized ElasticNet Stability Ranking (* = Locked Core)", "ax": axA, "rows": (0, 2), "cols": (0, 1), "post_fit": _align_figs1a_cutoff},
        {"tag": "B", "title": "1-SE Parsimony Lock & 6-Pillar Coverage Criterion", "ax": axB, "rows": (0, 1), "cols": (1, 2)},
        {"tag": "C", "title": f"Locked Core ($K^*_{{\\mathrm{{1SE}}}}$={k_star}) Multicollinearity Audit (Max VIF={max_vif:.2f}, All < 5)", "ax": axC, "rows": (1, 2), "cols": (1, 2)},
    ]
    extra = _finalize_two_frame_figure(fig, panels, nrows=2, ncols=2, width_ratios=[1.20, 1.0], height_ratios=[1.06, 0.94])
    return _save_fig(fig, "FigS1_ElasticNet_Stability_Selection_and_1SE_Parsimony", extra_artists=extra)


def plot_fig2(ssot: Dict[str, Any]) -> Tuple[Path, Path]:
    oof_df = pd.read_parquet(DATA_PROC_DIR / "stage4_discovery_oof_preds.parquet")
    ext_p_df = pd.read_parquet(DATA_PROC_DIR / "stage4_external_p_locked_preds.parquet")
    s4 = ssot["stages"]["stage4_binn_benchmark"]
    s5 = ssot["stages"]["stage5_clinical_utility"]
    bench = {(r["cohort"], r["model"]): r for r in s5["benchmark_metrics"]}
    wt_p = next(r for r in s5["survey_weighted_external"] if r["cohort"] == "External_P_Weighted" and r["model"] == "Cardiometabolic_SuperLearner")
    models = s4["model_names"]

    fig = plt.figure(figsize=(14.4, 11.2))
    gs = gridspec.GridSpec(2, 2, left=0.07, right=0.97, top=0.93, bottom=0.07, wspace=0.28, hspace=0.40)

    axA = fig.add_subplot(gs[0, 0])
    y_d = oof_df["Y_Primary"].to_numpy()
    for m in models:
        fpr, tpr, _ = roc_curve(y_d, oof_df[m].to_numpy())
        b = bench[("Discovery_GHI_OOF", m)]
        lw = 2.3 if m in ("Cardiometabolic_SuperLearner", "PathwayAware_T2DM_BINN") else 1.5
        axA.plot(fpr, tpr, color=MODEL_COLORS[m], lw=lw, label=f"{MODEL_SHORT[m]}: {b['AUROC']:.4f} ({b['AUROC_ci_low']:.3f}-{b['AUROC_ci_high']:.3f})")
    axA.plot([0, 1], [0, 1], ls="--", color="#94A3B8", lw=0.8)
    axA.set_xlabel("1 - Specificity (FPR)")
    axA.set_ylabel("Sensitivity (TPR)")
    axA.legend(loc="lower right", fontsize=6.4)

    axB = fig.add_subplot(gs[0, 1])
    y_p = ext_p_df["Y_Primary"].to_numpy()
    sl_fpr, sl_tpr = None, None
    for m in models:
        fpr, tpr, _ = roc_curve(y_p, ext_p_df[m].to_numpy())
        if m == "Cardiometabolic_SuperLearner":
            sl_fpr, sl_tpr = fpr, tpr
        b = bench[("External_P_Locked", m)]
        lw = 2.3 if m in ("Cardiometabolic_SuperLearner", "PathwayAware_T2DM_BINN") else 1.5
        axB.plot(fpr, tpr, color=MODEL_COLORS[m], lw=lw, label=f"{MODEL_SHORT[m]}: {b['AUROC']:.4f} ({b['AUROC_ci_low']:.3f}-{b['AUROC_ci_high']:.3f})")
    axB.plot([0, 1], [0, 1], ls="--", color="#94A3B8", lw=0.8)
    # Anchor survey-weighted callout in open upper-middle whitespace above diagonal, pointing to SuperLearner ROC
    idx_pt = int(np.argmin(np.abs(sl_fpr - 0.14))) if sl_fpr is not None else 0
    pt_x = float(sl_fpr[idx_pt]) if sl_fpr is not None else 0.14
    pt_y = float(sl_tpr[idx_pt]) if sl_tpr is not None else 0.88
    axB.annotate(
        f"Survey-Weighted NHANES P:\nSuperLearner AUROC = {wt_p['weighted_AUROC']:.4f}\n(PSU-JK 95% CI {wt_p['weighted_AUROC_ci_low']:.3f}-{wt_p['weighted_AUROC_ci_high']:.3f})",
        xy=(pt_x, pt_y),
        xytext=(0.24, 0.57),
        fontsize=6.5,
        va="center",
        ha="left",
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FDF2F2", ec=NPG_DARK["crimson"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=NPG_DARK["crimson"], lw=1.0, connectionstyle="arc3,rad=-0.15", shrinkA=2, shrinkB=4),
    )
    axB.set_xlabel("1 - Specificity (FPR)")
    axB.set_ylabel("Sensitivity (TPR)")
    axB.legend(loc="lower right", fontsize=6.4)

    # Panel C: PR curve with legend shifted cleanly above the horizontal No-Skill dashed line
    axC = fig.add_subplot(gs[1, 0])
    prev_p = float(np.mean(y_p))
    for m in models:
        prec, rec, _ = precision_recall_curve(y_p, ext_p_df[m].to_numpy())
        b = bench[("External_P_Locked", m)]
        lw = 2.3 if m in ("Cardiometabolic_SuperLearner", "PathwayAware_T2DM_BINN") else 1.5
        axC.plot(rec, prec, color=MODEL_COLORS[m], lw=lw, label=f"{MODEL_SHORT[m]}: PR-AUC={b['PR_AUC']:.4f}")
    axC.axhline(prev_p, ls="--", color=NPG_DARK["slate"], lw=0.9, label=f"No-Skill Prevalence ({prev_p:.3f})")
    axC.set_ylim(0.36, 1.03)
    axC.set_xlabel("Recall (Sensitivity)")
    axC.set_ylabel("Precision (PPV)")
    axC.legend(loc="lower left", bbox_to_anchor=(0.02, 0.145), fontsize=6.4, borderaxespad=0.0)

    # Panel D: Temporal Stability
    axD = fig.add_subplot(gs[1, 1])
    loco_sl = s4["loco_temporal_cv"]["pooled"]["Cardiometabolic_SuperLearner"]["auroc"]
    l_sl = s4["cycle_l_postpandemic_overlap"]["models"]["SuperLearner_Overlap"]["external_l_postpandemic_auroc"]
    nf_a = s4["sensitivity_arms"]["arm4_nonfasting_full_adult"]
    whr_a = s4["sensitivity_arms"]["arm5_native_whr_hscrp"]
    labels_d = [
        "SL Disc\nG+H+I", "SL LOCO\nTemporal", "SL Ext P\n(Unwt)", "SL Ext P\n(SurveyWt)",
        "SL Ext L\nPostPand", "NonFast\nExt P", "NonFast\nExt L", "P+WHR\n+hsCRP",
    ]
    vals_d = [
        bench[("Discovery_GHI_OOF", "Cardiometabolic_SuperLearner")]["AUROC"],
        loco_sl,
        bench[("External_P_Locked", "Cardiometabolic_SuperLearner")]["AUROC"],
        wt_p["weighted_AUROC"],
        l_sl,
        nf_a["external_p_locked_auroc"],
        nf_a["external_l_overlap_auroc"],
        whr_a["xgb_whr_hscrp_auroc_p_cv"],
    ]
    cols_d = [
        NPG_DARK["navy"], NPG_DARK["shakespeare"], NPG_DARK["crimson"], NPG_DARK["cinnabar"],
        NPG_DARK["pine"], NPG_DARK["ochre"], NPG_DARK["slate"], NPG_DARK["plum"],
    ]
    xd = np.arange(len(labels_d))
    bars = axD.bar(xd, vals_d, color=cols_d, width=0.62, edgecolor="#1E293B", lw=0.6, alpha=0.92)
    for b, v in zip(bars, vals_d):
        axD.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    axD.set_xticks(xd)
    axD.set_xticklabels(labels_d, fontsize=6.6)
    axD.set_ylim(0.78, min(1.01, max(vals_d) + 0.04))
    axD.set_ylabel("AUROC")

    panels = [
        {"tag": "A", "title": "Discovery OOF ROC (NHANES G+H+I, N=3,944, 5-Fold Nested CV)", "ax": axA, "rows": (0, 1), "cols": (0, 1)},
        {"tag": "B", "title": "Locked Primary External Validation ROC (NHANES P, 2017-2020)", "ax": axB, "rows": (0, 1), "cols": (1, 2)},
        {"tag": "C", "title": "Locked External P Precision-Recall Performance", "ax": axC, "rows": (1, 2), "cols": (0, 1)},
        {"tag": "D", "title": "Temporal Stability: LOCO CV, Pre/Post-Pandemic & Sensitivity Arms", "ax": axD, "rows": (1, 2), "cols": (1, 2)},
    ]
    extra = _finalize_two_frame_figure(fig, panels, nrows=2, ncols=2)
    return _save_fig(fig, "Fig2_MultiArchitecture_Benchmark_ROC_and_PR", extra_artists=extra)


def plot_figs2(ssot: Dict[str, Any]) -> Tuple[Path, Path]:
    ext_p_df = pd.read_parquet(DATA_PROC_DIR / "stage4_external_p_locked_preds.parquet")
    dca_ext = pd.read_csv(RESULTS_DIR / "stage5_dca_external_p.tsv", sep="\t")
    s4 = ssot["stages"]["stage4_binn_benchmark"]
    s5 = ssot["stages"]["stage5_clinical_utility"]
    bench_e = {r["model"]: r for r in s5["benchmark_metrics"] if r["cohort"] == "External_P_Locked"}
    y_e = ext_p_df["Y_Primary"].to_numpy()

    fig = plt.figure(figsize=(14.4, 11.2))
    gs = gridspec.GridSpec(2, 2, left=0.07, right=0.97, top=0.93, bottom=0.07, wspace=0.28, hspace=0.40)

    axA = fig.add_subplot(gs[0, 0])
    axA.plot([0, 1], [0, 1], ls="--", color=NPG_DARK["slate"], lw=1.0, label="Perfect Calibration")
    for m in ["Cardiometabolic_SuperLearner", "PathwayAware_T2DM_BINN", "XGBoost_CUDA_Hist", "Traditional_Clinical_Baseline"]:
        p = ext_p_df[m].to_numpy()
        qs = np.quantile(p, np.linspace(0, 1, 11))
        qs[0], qs[-1] = 0.0, 1.0
        mx, my = [], []
        for bi in range(10):
            mask = (p >= qs[bi]) & (p <= qs[bi + 1] if bi == 9 else p < qs[bi + 1])
            if np.sum(mask) > 5:
                mx.append(float(np.mean(p[mask])))
                my.append(float(np.mean(y_e[mask])))
        b = bench_e[m]
        axA.plot(mx, my, marker="o", ms=4.5, lw=1.9, color=MODEL_COLORS[m],
                 label=f"{MODEL_SHORT[m]} (Brier={b['Brier_Score']:.3f}, ECE={b['ECE']:.3f}, Slope={b['Calibration_Slope']:.2f})")
    axA.set_xlabel("Mean Predicted T2D Probability (Deciles)")
    axA.set_ylabel("Observed Empirical T2D Proportion")
    axA.legend(loc="upper left", fontsize=6.2)

    axB = fig.add_subplot(gs[0, 1])
    pt = dca_ext["threshold_pt"].to_numpy()
    axB.plot(pt, dca_ext["NB_TreatAll"], color="#334155", ls="--", lw=1.2, label="Treat All")
    axB.plot(pt, dca_ext["NB_TreatNone"], color="#94A3B8", ls=":", lw=1.2, label="Treat None")
    for m in ["Cardiometabolic_SuperLearner", "PathwayAware_T2DM_BINN", "XGBoost_CUDA_Hist", "Traditional_Clinical_Baseline"]:
        axB.plot(pt, dca_ext[f"NB_{m}"], color=MODEL_COLORS[m], lw=2.2 if m == "Cardiometabolic_SuperLearner" else 1.5, label=MODEL_SHORT[m])
    axB.set_xlim(0.05, 0.75)
    axB.set_ylim(-0.04, float(np.mean(y_e)) + 0.05)
    axB.set_xlabel(r"Decision Probability Threshold ($p_t$)")
    axB.set_ylabel("Clinical Net Benefit")
    axB.legend(loc="upper right", fontsize=6.7)

    # Panel C: NIA100 with legend shifted clearly above the horizontal y = 0 reference line
    axC = fig.add_subplot(gs[1, 0])
    sub_dca = dca_ext.loc[(dca_ext["threshold_pt"] >= 0.10) & (dca_ext["threshold_pt"] <= 0.55)]
    for m in ["Cardiometabolic_SuperLearner", "PathwayAware_T2DM_BINN", "XGBoost_CUDA_Hist", "Traditional_Clinical_Baseline"]:
        axC.plot(sub_dca["threshold_pt"], sub_dca[f"NIA100_{m}"], color=MODEL_COLORS[m], lw=2.2 if m == "Cardiometabolic_SuperLearner" else 1.5, label=MODEL_SHORT[m])
    axC.axhline(0, color="#94A3B8", ls=":", lw=0.95)
    axC.set_ylim(-3.5, 48.5)
    axC.set_xlabel(r"Decision Probability Threshold ($p_t$)")
    axC.set_ylabel("Unnecessary Glycemic Tests Avoided / 100 Patients")
    axC.legend(loc="lower right", bbox_to_anchor=(0.98, 0.12), fontsize=6.8, borderaxespad=0.0)

    axD = fig.add_subplot(gs[1, 1])
    tpp_ext = [r for r in s5["who_tpp_audit"] if r["cohort"] == "External_P_Locked" and r["model"] in ("Cardiometabolic_SuperLearner", "PathwayAware_T2DM_BINN", "Traditional_Clinical_Baseline")]
    modes = ["Rule_Out_Sens90", "Balanced_Youden", "Rule_In_Spec90"]
    mode_lbls = ["Rule-Out\n" + r"(Sens $\geq$ 90%)", "Balanced\n(Youden J)", "Rule-In\n" + r"(Spec $\geq$ 90%)"]
    x_m, w = np.arange(len(modes)), 0.25
    for idx_m, m in enumerate(["Cardiometabolic_SuperLearner", "PathwayAware_T2DM_BINN", "Traditional_Clinical_Baseline"]):
        scores, annots = [], []
        for mode in modes:
            rec = next(r for r in tpp_ext if r["model"] == m and r["operating_mode"] == mode)
            if mode == "Rule_Out_Sens90":
                scores.append(rec["Specificity"]); annots.append(f"Se={rec['Sensitivity']:.2f}\nSp={rec['Specificity']:.2f}")
            elif mode == "Rule_In_Spec90":
                scores.append(rec["Sensitivity"]); annots.append(f"Sp={rec['Specificity']:.2f}\nSe={rec['Sensitivity']:.2f}")
            else:
                scores.append(rec["Balanced_Accuracy"]); annots.append(f"Se={rec['Sensitivity']:.2f}\nSp={rec['Specificity']:.2f}")
        bars = axD.bar(x_m + (idx_m - 1) * w, scores, width=w, color=MODEL_COLORS[m], label=MODEL_SHORT[m], alpha=0.9)
        for b, txt in zip(bars, annots):
            axD.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, txt, ha="center", va="bottom", fontsize=5.8)
    pm_p = s4["prediabetes_continuum_audit"]["external_p"]
    pm_l = s4["prediabetes_continuum_audit"]["external_l"]
    axD.axhline(0.70, color=NPG_DARK["crimson"], ls="--", lw=0.9, label="WHO TPP Companion Floor (0.70)")
    axD.set_xticks(x_m); axD.set_xticklabels(mode_lbls, fontsize=7.5); axD.set_ylim(0.0, 1.34)
    axD.set_ylabel("Operating Metric\n(Spec @ Rule-Out | BalAcc | Sens @ Rule-In)", fontsize=7.4)
    axD.legend(loc="upper right", fontsize=5.9)
    axD.text(
        0.02, 0.97,
        f"Prediabetes Monotonicity:\nExt P: {pm_p['mean_prob_normoglycemic']:.2f} < {pm_p['mean_prob_prediabetes']:.2f} < {pm_p['mean_prob_t2d']:.2f} (A1c $\\rho$={pm_p['continuum_spearman_hba1c']:.3f})\n"
        f"Ext L: {pm_l['mean_prob_normoglycemic']:.2f} < {pm_l['mean_prob_prediabetes']:.2f} < {pm_l['mean_prob_t2d']:.2f} (A1c $\\rho$={pm_l['continuum_spearman_hba1c']:.3f})",
        transform=axD.transAxes, fontsize=5.9, va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#334155", lw=0.75),
    )

    panels = [
        {"tag": "A", "title": "Locked External P Calibration Reliability Diagrams", "ax": axA, "rows": (0, 1), "cols": (0, 1)},
        {"tag": "B", "title": "Decision Curve Analysis (Locked External P)", "ax": axB, "rows": (0, 1), "cols": (1, 2)},
        {"tag": "C", "title": r"Net Interventions Avoided ($\mathrm{NIA}_{100}$) on Locked External P", "ax": axC, "rows": (1, 2), "cols": (0, 1)},
        {"tag": "D", "title": "Frozen-Threshold WHO TPP Audit (External P)", "ax": axD, "rows": (1, 2), "cols": (1, 2)},
    ]
    extra = _finalize_two_frame_figure(fig, panels, nrows=2, ncols=2)
    return _save_fig(fig, "FigS2_Calibration_DCA_and_WHO_TPP_Compliance", extra_artists=extra)


def plot_fig3(ssot: Dict[str, Any]) -> Tuple[Path, Path]:
    s5 = ssot["stages"]["stage5_clinical_utility"]
    pair_ext = [r for r in s5["pairwise_comparisons"] if r["cohort"] == "External_P_Locked" and r["reference"] == "Traditional_Clinical_Baseline"]
    fair_ext = s5["fairness_external_p_superlearner"]
    fair_binn = {r["stratum"]: r["AUROC"] for r in s5["fairness_external_p_binn"]}
    overall_ext_auc = next(r["AUROC"] for r in s5["benchmark_metrics"] if r["cohort"] == "External_P_Locked" and r["model"] == "Cardiometabolic_SuperLearner")

    fig = plt.figure(figsize=(15.4, 9.6))
    gs = gridspec.GridSpec(1, 2, left=0.11, right=0.97, top=0.91, bottom=0.08, width_ratios=[1.02, 1.32], wspace=0.44)

    axA = fig.add_subplot(gs[0, 0])
    pair_sorted = sorted(pair_ext, key=lambda r: r["delta_auroc"])
    yp = np.arange(len(pair_sorted))
    axA.axvline(0.0, color=NPG_DARK["slate"], ls="--", lw=1.0, zorder=1)
    for i, r in enumerate(pair_sorted):
        axA.errorbar(r["delta_auroc"], i, xerr=[[r["delta_auroc"] - r["ci_low"]], [r["ci_high"] - r["delta_auroc"]]],
                     fmt="o", color=MODEL_COLORS.get(r["model"], NPG_DARK["navy"]), ms=7.5, capsize=4, lw=1.8, zorder=3)
        axA.text(
            r["ci_high"] + 0.0025,
            i,
            f"+{r['delta_auroc']:.4f} | Z={r['z_delong']:.1f} | cNRI={r['cNRI']:+.2f} | $\\log_{{10}}\\mathrm{{BF}}$={r['paired_jzs_log10_bf10']:.0f}",
            va="center",
            fontsize=6.4,
            color="#1E293B",
            zorder=8,
            bbox=FROSTED_BBOX,
        )
    axA.set_yticks(yp)
    axA.set_yticklabels([MODEL_SHORT.get(r["model"], r["model"]) for r in pair_sorted], fontsize=7.8)
    axA.set_xlim(min(-0.006, min(r["ci_low"] for r in pair_sorted) - 0.005), max(r["ci_high"] for r in pair_sorted) + 0.068)
    axA.set_xlabel(r"External P $\Delta\mathrm{AUROC}$ vs Traditional Clinical Baseline (95% CI)")

    axB = fig.add_subplot(gs[0, 1])
    fair_rev = list(reversed(fair_ext))
    yf = np.arange(len(fair_rev))
    axB.axvline(overall_ext_auc, color=NPG_DARK["crimson"], ls="--", lw=1.2, zorder=1, label=f"Overall External P SuperLearner ({overall_ext_auc:.4f})")
    axB.axvspan(overall_ext_auc - 0.05, overall_ext_auc + 0.05, color=NPG_DARK["crimson"], alpha=0.07, zorder=0)
    axis_pal = {
        "Age": NPG_DARK["navy"], "Sex": NPG_DARK["plum"], "Race/Ethnicity": NPG_DARK["pine_teal"],
        "BMI": NPG_DARK["ochre"], "Family History": NPG_DARK["crimson"], "SES (PIR)": NPG_DARK["shakespeare"],
        "Food Security": NPG_DARK["bronze"],
    }
    for i, r in enumerate(fair_rev):
        col = axis_pal.get(r["axis"], NPG_DARK["slate"])
        axB.errorbar(r["AUROC"], i, xerr=[[r["AUROC"] - r["AUROC_ci_low"]], [r["AUROC_ci_high"] - r["AUROC"]]],
                     fmt="o", color=col, ms=5.5, capsize=2.8, lw=1.35, zorder=3)
        if r["stratum"] in fair_binn:
            axB.scatter([fair_binn[r["stratum"]]], [i], marker="D", s=22, color="#0F172A", alpha=0.72, zorder=5)
        axB.text(
            min(1.008, r["AUROC_ci_high"] + 0.006),
            i,
            f"{r['AUROC']:.3f} (n={r['n']})",
            va="center",
            fontsize=6.2,
            color="#1E293B",
            zorder=8,
            bbox=FROSTED_BBOX,
        )
    axis_tag = {
        "Age": "Age", "Sex": "Sex", "Race/Ethnicity": "Race",
        "BMI": "BMI", "Family History": "FamHx", "SES (PIR)": "SES", "Food Security": "Food",
    }
    axB.set_yticks(yf)
    axB.set_yticklabels(
        [
            f"[{axis_tag.get(r['axis'], r['axis'][:5])}] "
            + r["stratum"].replace(">=", r"$\geq$").replace("<=", r"$\leq$")
            for r in fair_rev
        ],
        fontsize=6.9,
    )
    axB.set_xlim(max(0.75, min(r["AUROC_ci_low"] for r in fair_rev) - 0.03), 1.07)
    axB.set_xlabel("Locked External P Validation AUROC (95% DeLong CI)")
    axB.legend(loc="lower left", fontsize=6.8)

    panels = [
        {"tag": "A", "title": r"Exact DeLong Superiority, cNRI & Paired JZS $\mathrm{BF}_{10}$", "ax": axA, "rows": (0, 1), "cols": (0, 1)},
        {"tag": "B", "title": f"{len(fair_ext)}-Strata Algorithmic Fairness Audit incl. Food Security (Circle=SL, Diamond=BINN)", "ax": axB, "rows": (0, 1), "cols": (1, 2)},
    ]
    extra = _finalize_two_frame_figure(fig, panels, nrows=1, ncols=2, width_ratios=[0.92, 1.08])
    return _save_fig(fig, "Fig3_Inferential_Forest_and_19Strata_Fairness_Audit", extra_artists=extra)


def plot_fig5(ssot: Dict[str, Any]) -> Tuple[Path, Path]:
    s6 = ssot["stages"]["stage6_xai_subtyping"]
    npz = np.load(DATA_PROC_DIR / "stage6_xai_matrices_external.npz", allow_pickle=True)
    df_ext = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_p_primary.parquet")
    feats, X_mean, shap_ext, inter_mat = list(npz["features"]), npz["X_mean"], npz["shap_ext"], npz["inter_mean_abs"]
    xai_df = pd.DataFrame(s6["feature_attributions"])
    conc = s6["trimodal_concordance"]

    fig = plt.figure(figsize=(15.4, 12.0))
    gs = gridspec.GridSpec(2, 3, left=0.09, right=0.96, top=0.93, bottom=0.07, width_ratios=[1.16, 1.04, 1.04], wspace=0.40, hspace=0.42)

    # Panel A: TreeSHAP Beeswarm
    axA = fig.add_subplot(gs[0, 0])
    top14 = xai_df.head(14)["feature"].tolist()[::-1]
    rng_j = np.random.default_rng(2026)
    axA.axvline(0.0, color=NPG_DARK["slate"], lw=0.8, ls="--")
    for yi, f in enumerate(top14):
        idx = feats.index(f)
        sv, xv = shap_ext[:, idx], X_mean[:, idx]
        xv_norm = np.clip((xv - np.percentile(xv, 5)) / max(np.percentile(xv, 95) - np.percentile(xv, 5), 1e-6), 0, 1)
        sc = axA.scatter(sv, yi + rng_j.uniform(-0.28, 0.28, size=len(sv)), c=xv_norm, cmap=NPG_BEESWARM, s=4.0, alpha=0.58, rasterized=True)
    axA.set_yticks(np.arange(len(top14))); axA.set_yticklabels(top14, fontsize=7.0)
    axA.set_xlabel("Exact TreeSHAP Attribution (Log-Odds)")
    cbarA = fig.colorbar(sc, ax=axA, fraction=0.042, pad=0.025)
    cbarA.set_label(r"Feature Value (Low $\rightarrow$ High)", fontsize=6.5)

    # Panel B: Tri-Modal XAI Concordance with collision-free label placements and clean leaders
    axB = fig.add_subplot(gs[0, 1])
    for pname, grp in xai_df.groupby("pillar"):
        sz = np.clip(grp["perm_delta_auroc_mean"].to_numpy(), 0.0, None) * 4800.0 + 22.0
        axB.scatter(grp["mean_abs_treeshap"], grp["mean_abs_binn_ig"], s=sz, color=PILLAR_COLORS.get(pname, "#555"),
                    alpha=0.88, edgecolor="white", lw=0.5, label=PILLAR_SHORT.get(pname, pname), zorder=3)
    axB.set_xlim(-0.10, 1.38)
    axB.set_ylim(-0.06, 1.44)
    axB.set_xlabel("Mean abs(Exact TreeSHAP) [XGBoost]")
    axB.set_ylabel("Mean abs(256-pt Gauss-Legendre IG) [6-Pillar BINN]")
    fig5b_pillar_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=c,
                   markeredgecolor="white", markeredgewidth=0.5, markersize=5.0, label=PILLAR_SHORT.get(k, k))
        for k, c in PILLAR_COLORS.items() if k != "Other"
    ]
    axB.legend(
        handles=fig5b_pillar_handles,
        loc="upper left",
        fontsize=5.4,
        ncol=1,
        framealpha=0.95,
        edgecolor="#CBD5E1",
        borderpad=0.25,
        labelspacing=0.22,
        handletextpad=0.30,
    )

    # Explicitly positioned labels fanned into open whitespace clear of legend, points & spines
    fig5b_pos = {
        "Age": (0.93, 1.15),
        "BMXWAIST": (0.74, 0.87),
        "Family_History_T2D": (0.86, 0.67),
        "BUN": (0.66, 0.50),
        "TG_HDL": (0.74, 0.37),
        "GGT": (0.78, 0.25),
        "Gestational_DM": (0.64, 0.14),
        "AST_ALT": (0.68, 0.03),
    }
    for _, r in xai_df.head(8).iterrows():
        feat = str(r["feature"])
        px, py = float(r["mean_abs_treeshap"]), float(r["mean_abs_binn_ig"])
        tx, ty = fig5b_pos[feat]
        axB.annotate(
            feat,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.4,
            fontweight="bold",
            color="#1E293B",
            ha="left" if tx > px else "right",
            va="center",
            zorder=10,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CBD5E1", alpha=0.92, lw=0.5),
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.68, shrinkA=2, shrinkB=5, alpha=0.82),
        )

    # Panel C: 2nd-Order TreeSHAP Interaction Tensor
    axC = fig.add_subplot(gs[0, 2])
    top10 = xai_df.head(10)["feature"].tolist()
    idxs10 = [feats.index(f) for f in top10]
    sub_mat = inter_mat[np.ix_(idxs10, idxs10)].copy()
    np.fill_diagonal(sub_mat, 0.0)
    hmC = sns.heatmap(
        sub_mat, mask=np.tril(np.ones_like(sub_mat, dtype=bool)), ax=axC, cmap=NPG_SEQ_CRIMSON,
        xticklabels=top10, yticklabels=top10, square=True, annot=True, fmt=".3f", annot_kws={"size": 5.5},
        linewidths=0.45, linecolor="#CBD5E1",
        cbar_kws={"shrink": 0.76, "label": r"Mean $|\Phi_{j,m}|$"},
    )
    cbarC_ax = hmC.collections[0].colorbar.ax
    # Mask unused lower-left staircase cleanly in white so cell borders appear only on active upper cells
    n_c = sub_mat.shape[0]
    stair_pts = [(0.0, float(n_c)), (0.0, 0.0)]
    for k in range(n_c):
        stair_pts.append((float(k + 1), float(k)))
        stair_pts.append((float(k + 1), float(k + 1)))
    axC.add_patch(mpatches.Polygon(stair_pts, closed=True, facecolor="white", edgecolor="none", zorder=3))
    diag_x = [p[0] for p in stair_pts[2:]]
    diag_y = [p[1] for p in stair_pts[2:]]
    axC.plot(diag_x, diag_y, color="#CBD5E1", lw=0.55, zorder=4)
    axC.text(
        0.05,
        0.13,
        "Lower triangle omitted\n" + r"(Symmetric: $\Phi_{j,m} = \Phi_{m,j}$)",
        transform=axC.transAxes,
        fontsize=6.0,
        style="italic",
        color="#64748B",
        ha="left",
        va="bottom",
        zorder=6,
    )
    axC.set_xticklabels(axC.get_xticklabels(), rotation=45, ha="right", fontsize=6.4)
    axC.set_yticklabels(axC.get_yticklabels(), rotation=0, fontsize=6.4)

    # Panel D: Family History x WHtR (synergy box bottom-right, legend directly above)
    axD = fig.add_subplot(gs[1, 0:2])
    i_whtr = feats.index("WHtR")
    fh_ext, whtr_ext, shap_whtr = df_ext["Family_History_T2D"].to_numpy(), df_ext["WHtR"].to_numpy(), shap_ext[:, i_whtr]
    m0, m1 = (fh_ext == 0.0) & np.isfinite(whtr_ext), (fh_ext == 1.0) & np.isfinite(whtr_ext)
    axD.scatter(whtr_ext[m0], shap_whtr[m0], s=12, alpha=0.40, color=NPG_DARK["navy"], label="No Family History (MCQ300C=No)")
    axD.scatter(whtr_ext[m1], shap_whtr[m1], s=14, alpha=0.50, color=NPG_DARK["crimson"], label="First-Degree Family History (MCQ300C=Yes)")
    for mask_g, col_g in [(m0, NPG_DARK["navy"]), (m1, NPG_DARK["crimson"])]:
        xv, yv = whtr_ext[mask_g], shap_whtr[mask_g]
        qs = np.quantile(xv, np.linspace(0.03, 0.97, 12))
        bx, by = [], []
        for bi in range(len(qs) - 1):
            bm = (xv >= qs[bi]) & (xv < qs[bi + 1])
            if np.sum(bm) >= 10:
                bx.append(float(np.median(xv[bm]))); by.append(float(np.mean(yv[bm])))
        axD.plot(bx, by, color=col_g, lw=2.4)
    axD.axhline(0, color="#94A3B8", ls=":", lw=0.8)
    axD.axvline(0.55, color="#334155", ls="--", lw=0.9, label="Central Obesity Cutoff (WHtR=0.55)")
    ymin_d, ymax_d = axD.get_ylim()
    axD.set_ylim(ymin_d - 0.14 * (ymax_d - ymin_d), ymax_d + 0.06 * (ymax_d - ymin_d))
    syn_fh = next(r for r in s6["synergy_2x2"] if r["cohort"] == "External_P" and r["feat_b"] == "WHtR" and r["feat_a"] == "Family_History_T2D")
    syn_box_d = axD.text(
        0.985,
        0.025,
        f"$2 \\times 2$ Synergy (Ext P): OR(FamHx)={syn_fh['OR_A_only']:.2f}, OR(WHtR $\\geq$ 0.55)={syn_fh['OR_B_only']:.2f}\n"
        f"Joint OR={syn_fh['OR_Both']:.2f} ({syn_fh['OR_Both_ci'][0]:.2f}-{syn_fh['OR_Both_ci'][1]:.2f}) | "
        f"RERI={syn_fh['RERI']:+.2f} ({syn_fh['RERI_ci'][0]:+.2f} to {syn_fh['RERI_ci'][1]:+.2f})",
        transform=axD.transAxes,
        fontsize=6.6,
        va="bottom",
        ha="right",
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FDF2F2", ec=NPG_DARK["crimson"], lw=0.8),
    )
    leg_d = axD.legend(
        loc="lower right",
        bbox_to_anchor=(0.985, 0.14),
        fontsize=6.6,
        borderaxespad=0.0,
        framealpha=0.95,
    )

    def _align_fig5d_leg() -> None:
        fig.canvas.draw()
        syn_bb_d = syn_box_d.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(axD.transAxes.inverted())
        leg_d.set_bbox_to_anchor((float(syn_bb_d.x1), float(syn_bb_d.y1) + 0.018), transform=axD.transAxes)
    axD.set_xlabel("Waist-to-Height Ratio (WHtR)")
    axD.set_ylabel("Exact TreeSHAP Effect of WHtR (Log-Odds)")

    # Panel E: Dietary SFA/PUFA x TG (synergy box bottom-right corner)
    axE = fig.add_subplot(gs[1, 2])
    i_tg = feats.index("LBXTR")
    tg_ext, sfp_ext, shap_tg = df_ext["LBXTR"].to_numpy(), df_ext["SFA_PUFA"].to_numpy(), shap_ext[:, i_tg]
    valid_e = np.isfinite(tg_ext) & np.isfinite(sfp_ext) & (tg_ext <= 450)
    sc_e = axE.scatter(tg_ext[valid_e], shap_tg[valid_e], c=np.clip(sfp_ext[valid_e], 0.4, 3.0), cmap=NPG_TEAL_CRIMSON, s=12, alpha=0.58)
    axE.axhline(0, color="#94A3B8", ls=":", lw=0.8); axE.axvline(150.0, color="#334155", ls="--", lw=0.9)
    ymin_e, ymax_e = axE.get_ylim()
    axE.set_ylim(ymin_e - 0.14 * (ymax_e - ymin_e), ymax_e + 0.04 * (ymax_e - ymin_e))
    syn_nut = next(r for r in s6["synergy_2x2"] if r["cohort"] == "External_P" and r["feat_a"] == "SFA_PUFA")
    axE.text(
        0.97,
        0.03,
        f"Joint OR={syn_nut['OR_Both']:.2f} ({syn_nut['OR_Both_ci'][0]:.2f}-{syn_nut['OR_Both_ci'][1]:.2f})\nRERI={syn_nut['RERI']:+.2f}",
        transform=axE.transAxes,
        fontsize=6.7,
        va="bottom",
        ha="right",
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F1F8F6", ec=NPG_DARK["pine"], lw=0.8),
    )
    cbarE = fig.colorbar(sc_e, ax=axE, fraction=0.045, pad=0.025)
    cbarE.set_label("Dietary SFA/PUFA Ratio", fontsize=6.5)
    axE.set_xlabel("Fasting Triglycerides (mg/dL)"); axE.set_ylabel("TreeSHAP Effect of TG (Log-Odds)")

    panels = [
        {"tag": "A", "title": "Exact TreeSHAP Beeswarm (Locked External P)", "ax": axA, "cbar_ax": cbarA.ax, "rows": (0, 1), "cols": (0, 1)},
        {"tag": "B", "title": f"Tri-Modal XAI Concordance (r={conc['shap_vs_ig_pearson_r']:.3f}, $\\rho$={conc['shap_vs_ig_rho']:.3f})", "ax": axB, "rows": (0, 1), "cols": (1, 2)},
        {"tag": "C", "title": "2nd-Order TreeSHAP Tensor", "ax": axC, "cbar_ax": cbarC_ax, "rows": (0, 1), "cols": (2, 3)},
        {"tag": "D", "title": r"Epistatic Interaction: First-Degree Family History $\times$ Central Adiposity (WHtR)", "ax": axD, "rows": (1, 2), "cols": (0, 2), "post_fit": _align_fig5d_leg},
        {"tag": "E", "title": r"Dietary SFA/PUFA $\times$ Triglycerides Synergy", "ax": axE, "cbar_ax": cbarE.ax, "rows": (1, 2), "cols": (2, 3)},
    ]
    extra = _finalize_two_frame_figure(fig, panels, nrows=2, ncols=3, width_ratios=[1.08, 0.90, 1.02], height_ratios=[1.04, 0.96])
    return _save_fig(fig, "Fig5_TriModal_XAI_and_SecondOrder_Epistasis", extra_artists=extra)


def plot_figs3(ssot: Dict[str, Any]) -> Tuple[Path, Path]:
    topo = ssot["stages"]["stage4_binn_benchmark"]["binn_topology"]
    sub = ssot["stages"]["stage6_xai_subtyping"]["regime_b_subtyping"]
    t2d_ext = pd.read_parquet(DATA_PROC_DIR / "stage6_t2d_subtypes_external.parquet")

    fig = plt.figure(figsize=(15.0, 11.2))
    gs = gridspec.GridSpec(2, 2, left=0.14, right=0.95, top=0.93, bottom=0.08, wspace=0.38, hspace=0.44)

    axA = fig.add_subplot(gs[0, 0])
    p_lbls = [PILLAR_SHORT.get(p, p) for p in topo["pillar_names"]]
    p_w, p_sd = np.array(topo["pillar_weights_mean"]), np.array(topo["pillar_weights_sd"])
    short_map = {
        "P1_Central_Adiposity": "P1", "P2_Lipids_Hepatic": "P2", "P3_Familial_Obstetric": "P3",
        "P4_Nutrition_Lifestyle": "P4", "P5_Hemodynamic_Renal": "P5", "P6_WeightTraj_Sleep_Psych": "P6",
    }
    e_lbls = []
    for lbl in topo["epistatic_pair_labels"]:
        a, b = lbl.split("__x__")
        e_lbls.append(f"Gate: {short_map.get(a, a)} $\\times$ {short_map.get(b, b)}")
    e_w, e_sd = np.array(topo["epistatic_weights_mean"]), np.array(topo["epistatic_weights_sd"])
    top_e = np.argsort(np.abs(e_w))[::-1][:7]
    comb_lbls = p_lbls + [e_lbls[i] for i in top_e]
    comb_w, comb_sd = np.concatenate([p_w, e_w[top_e]]), np.concatenate([p_sd, e_sd[top_e]])
    comb_cols = [PILLAR_COLORS.get(p, NPG_DARK["slate"]) for p in topo["pillar_names"]] + ["#A8B5C4"] * len(top_e)
    ya = np.arange(len(comb_lbls))[::-1]
    axA.barh(ya, comb_w, xerr=comb_sd, color=comb_cols, alpha=0.90, capsize=2.5, edgecolor="white")
    axA.axvline(0, color="#334155", lw=0.8)
    axA.set_yticks(ya); axA.set_yticklabels(comb_lbls, fontsize=6.9)
    axA.set_xlabel(r"Learned 6-Pillar BINN Weight (Mean $\pm$ SD across 5 Folds)")

    axB = fig.add_subplot(gs[0, 1])
    kg = pd.DataFrame(sub["k_selection_grid"])
    axB2 = axB.twinx()
    l1 = axB.plot(kg["K"], kg["gmm_bic"], color=NPG_DARK["navy"], marker="o", lw=2.0, label="GMM BIC (Lower = Better)")
    l2 = axB2.plot(kg["K"], kg["ward_silhouette"], color=NPG_DARK["crimson"], marker="s", lw=1.8, ls="--", label="Ward Silhouette")
    l3 = axB.axvline(sub["k_selected"], color=NPG_DARK["pine"], ls="-.", lw=1.4, label=f"Selected $K^*$ = {sub['k_selected']}")
    axB.set_xlabel("Number of T2D Phenotypic Clusters (K)")
    axB.set_ylabel("Gaussian Mixture BIC", color=NPG_DARK["navy"])
    axB2.set_ylabel("Silhouette Score", color=NPG_DARK["crimson"])
    axB2.spines["top"].set_visible(False)
    lines = l1 + l2 + [l3]
    axB.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=6.8)

    axC = fig.add_subplot(gs[1, 0])
    cfeats = sub["clustering_features"]
    mat_rows, row_lbls = [], []
    for pd_c, pe_c in zip(sub["profiles_discovery"], sub["profiles_external"]):
        mat_rows.append([pd_c["z_centroid"][f] for f in cfeats]); row_lbls.append(f"G+H+I C{pd_c['cluster_id']} (n={pd_c['n']})")
        mat_rows.append([pe_c["z_centroid"][f] for f in cfeats]); row_lbls.append(f"Ext P C{pe_c['cluster_id']} (n={pe_c['n']})")
    hmC = sns.heatmap(
        np.array(mat_rows), ax=axC, cmap=NPG_DIVERGING, center=0.0, vmin=-1.3, vmax=1.3,
        xticklabels=cfeats, yticklabels=row_lbls, annot=True, fmt=".2f", annot_kws={"size": 6.3},
        cbar_kws={"shrink": 0.85, "label": "Standardized Z-Score"},
    )
    cbarC_ax = hmC.collections[0].colorbar.ax
    axC.set_xticklabels(axC.get_xticklabels(), rotation=35, ha="right", fontsize=6.9)
    axC.set_yticklabels(axC.get_yticklabels(), rotation=0, fontsize=7.0)

    axD = fig.add_subplot(gs[1, 1])
    plot_cols = ["HOMA_IR", "WHtR", "TG_HDL", "LBXGH", "Pct_Wt_Change_10yr"]
    plot_names = ["log(HOMA-IR)", "WHtR", "log(TG/HDL)", "HbA1c (%)", "10-Yr Wt%"]
    cl_ids = sorted(t2d_ext["Cluster"].unique())
    x_pos, w_bar = np.arange(len(plot_cols)), 0.72 / len(cl_ids)
    cl_pal = [NPG_DARK["crimson"], NPG_DARK["chambray"], NPG_DARK["pine"], NPG_DARK["plum"], NPG_DARK["charcoal"]]
    for idx_c, cid in enumerate(cl_ids):
        sub_c = t2d_ext.loc[t2d_ext["Cluster"] == cid]
        z_means, z_sems = [], []
        for col in plot_cols:
            all_v = np.log1p(t2d_ext[col].clip(lower=0)) if col in ("HOMA_IR", "TG_HDL") else t2d_ext[col]
            sub_v = np.log1p(sub_c[col].clip(lower=0)) if col in ("HOMA_IR", "TG_HDL") else sub_c[col]
            zv = (sub_v - all_v.mean()) / max(all_v.std(), 1e-6)
            z_means.append(float(zv.mean())); z_sems.append(float(zv.std() / math.sqrt(max(len(zv), 1))))
        lbl_c = next(p["phenotype_label"] for p in sub["profiles_external"] if p["cluster_id"] == cid)
        axD.bar(x_pos + (idx_c - (len(cl_ids) - 1) / 2) * w_bar, z_means, yerr=z_sems, width=w_bar,
                color=cl_pal[idx_c % len(cl_pal)], alpha=0.90, capsize=2.5, label=lbl_c)
    axD.axhline(0, color="#334155", lw=0.8)
    axD.set_xticks(x_pos); axD.set_xticklabels(plot_names, fontsize=7.5)
    axD.set_ylabel(r"Standardized Trait Deviation ($Z \pm$ SE)")
    axD.legend(loc="upper right", fontsize=6.3)

    panels = [
        {"tag": "A", "title": "6-Pillar PathwayAware_T2DM_BINN & Top-7 of 15 Epistatic Gates", "ax": axA, "rows": (0, 1), "cols": (0, 1)},
        {"tag": "B", "title": "Regime B Unsupervised Subtype Validation (Discovery G+H+I T2D)", "ax": axB, "extra_axes": [axB2], "rows": (0, 1), "cols": (1, 2)},
        {"tag": "C", "title": f"Cross-Cohort T2D Subtype Replication (Centroid r = {sub['external_centroid_replication_r']:.4f})", "ax": axC, "cbar_ax": cbarC_ax, "rows": (1, 2), "cols": (0, 1)},
        {"tag": "D", "title": "External P T2D Subtype Phenotypic Profiles (N=866)", "ax": axD, "rows": (1, 2), "cols": (1, 2)},
    ]
    extra = _finalize_two_frame_figure(fig, panels, nrows=2, ncols=2, width_ratios=[1.02, 0.98])
    return _save_fig(fig, "FigS3_BINN_Pathway_Topology_and_T2D_Phenotypic_Subtypes", extra_artists=extra)


def plot_fig6(ssot: Dict[str, Any]) -> Tuple[Path, Path]:
    s7 = ssot["stages"]["stage7_omics_mr"]
    g16, g15, irep, adip = s7["islet_gse164416"], s7["islet_gse159984"], s7["islet_cross_cohort_replication"], s7["adipose_gse70353"]

    # More horizontally compact footprint leveraging angled y-axis labels in Panels C and D
    fig = plt.figure(figsize=(12.4, 10.6))
    gs = gridspec.GridSpec(2, 2, left=0.14, right=0.95, top=0.93, bottom=0.09, wspace=0.38, hspace=0.42)

    axA = fig.add_subplot(gs[0, 0])
    pw_cols = [NPG_DARK["navy"], NPG_DARK["crimson"], NPG_DARK["pine"], NPG_DARK["plum"]]
    for i, p in enumerate(g16["ssgsea_pathways"]):
        axA.errorbar(np.arange(3), [p["nd_mean"], p["igt_mean"], p["t2d_mean"]], yerr=[p["nd_sem"], p["igt_sem"], p["t2d_sem"]],
                     marker="o", ms=6.2, lw=2.0, capsize=3.5, color=pw_cols[i % len(pw_cols)],
                     label=f"{p['pathway']} (g={p['t2d_vs_nd_hedges_g']:+.2f}, $\\log_{{10}}\\mathrm{{BF}}$={p['t2d_vs_nd_log10_bf10']:.1f})")
    axA.axhline(0, color="#94A3B8", ls=":", lw=0.8)
    axA.set_xticks(np.arange(3)); axA.set_xticklabels([f"ND\n(n={g16['n_nd']})", f"IFG/IGT\n(n={g16['n_igt_ifg']})", f"T2D\n(n={g16['n_t2d']})"], fontsize=8.0)
    axA.set_ylim(-1.14, 0.56)
    axA.set_ylabel(r"Standardized Islet Pathway Activity (ssGSEA $Z \pm$ SE)")
    axA.legend(loc="lower left", fontsize=5.8, framealpha=0.95, borderpad=0.30, labelspacing=0.25)

    axB = fig.add_subplot(gs[0, 1])
    de_rep = pd.read_parquet(DATA_PROC_DIR / "stage7_islet_cross_cohort_de.parquet")
    axB.axhline(0, color="#CBD5E1", lw=0.7, zorder=1); axB.axvline(0, color="#CBD5E1", lw=0.7, zorder=1)
    axB.scatter(de_rep["g_gse164416"], de_rep["g_gse159984"], s=5, color="#8A99AD", alpha=0.58, rasterized=True, zorder=2)
    sig_g16 = de_rep.loc[de_rep["q_gse164416"] < 0.05]
    axB.scatter(sig_g16["g_gse164416"], sig_g16["g_gse159984"], s=18, color=NPG_DARK["cinnabar"], alpha=0.84, edgecolor="white", lw=0.3, zorder=3)
    hk_df = de_rep.loc[de_rep["symbol"].isin({"ACTB", "GAPDH", "B2M", "RPL13A", "PPIA", "HPRT1", "TBP", "YWHAZ"})]
    axB.scatter(hk_df["g_gse164416"], hk_df["g_gse159984"], s=45, color=NPG_DARK["pine"], marker="s", edgecolor="#0F172A", lw=0.6, zorder=5)

    # Distinct 10-color qualitative circular markers for canonical islet genes (s=5 preserved)
    canonical_gene_palette = [
        ("IAPP", "#1D4ED8"),
        ("INS", "#9E2A2B"),
        ("SLC30A8", "#7E22CE"),
        ("SLC2A2", "#D97706"),
        ("PCSK1", "#DB2777"),
        ("PDX1", "#7F4F24"),
        ("MAFA", "#0284C7"),
        ("DDIT3", "#111827"),
        ("TXNIP", "#65A30D"),
        ("IL1B", "#0D9488"),
    ]
    gene_handles = []
    for sym, gcol in canonical_gene_palette:
        m_row = de_rep.loc[de_rep["symbol"] == sym]
        if len(m_row) > 0:
            gx, gy = float(m_row["g_gse164416"].iloc[0]), float(m_row["g_gse159984"].iloc[0])
            axB.scatter([gx], [gy], s=5, marker="o", color=gcol, edgecolor="none", zorder=7)
            gene_handles.append(
                plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=gcol,
                           markeredgecolor="#0F172A", markeredgewidth=0.65, markersize=6.2, label=sym)
            )

    axB.set_xlim(-1.90, 1.75)
    axB.set_ylim(-0.90, 1.32)
    axB.set_xlabel("GSE164416 Human Islet T2D vs ND (Hedges' g)")
    axB.set_ylabel("GSE159984 Human Islet T2D vs ND (Hedges' g)")
    main_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#7B8A9E", markeredgecolor="none",
                   markersize=4.8, label=f"All Shared Genes (n={len(de_rep):,})"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=NPG_DARK["cinnabar"], markeredgecolor="white",
                   markeredgewidth=0.4, markersize=5.4, label=f"GSE164416 FDR<0.05 (n={len(sig_g16)}, {100*irep['sign_concordance_fdr_sig']:.1f}% same dir)"),
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=NPG_DARK["pine"], markeredgecolor="#0F172A",
                   markeredgewidth=0.6, markersize=5.6, label="8 Housekeeping Controls (0/8 FP)"),
    ]
    leg_main = axB.legend(handles=main_handles, loc="upper left", fontsize=6.1, framealpha=0.95)
    axB.add_artist(leg_main)
    axB.legend(
        handles=gene_handles,
        loc="lower right",
        bbox_to_anchor=(0.985, 0.018),
        ncol=2,
        fontsize=7.0,
        title="Canonical Islet Genes",
        title_fontsize=6.9,
        columnspacing=0.85,
        handletextpad=0.32,
        borderpad=0.35,
        labelspacing=0.28,
        borderaxespad=0.0,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#CBD5E1",
    )

    # Panel C: Angled downward y-axis labels (36 deg) matching Panel D x/y axes
    axC = fig.add_subplot(gs[1, 0])
    pw_names = [p["pathway"] for p in g16["ssgsea_pathways"]]
    g1_vals = [p["t2d_vs_nd_hedges_g"] for p in g16["ssgsea_pathways"]]
    g2_map = {p["pathway"]: p for p in g15["ssgsea_pathways"]}
    g2_vals = [g2_map[n]["t2d_vs_nd_hedges_g"] for n in pw_names]
    yc, h = np.arange(len(pw_names)), 0.34
    axC.barh(yc + h / 2, g1_vals, height=h, color=NPG_DARK["navy"], label=f"GSE164416 (T2D={g16['n_t2d']} vs ND={g16['n_nd']})")
    axC.barh(yc - h / 2, g2_vals, height=h, color=NPG_DARK["crimson"], label=f"GSE159984 (T2D={g15['n_t2d']} vs ND={g15['n_nd']})")
    axC.axvline(0, color="#334155", lw=0.8)
    axC.set_yticks(yc)
    axC.set_yticklabels(pw_names, fontsize=7.0, rotation=36, ha="right", va="top")
    axC.set_xlim(min(min(g1_vals), min(g2_vals)) - 0.08, max(max(g1_vals), max(g2_vals)) + 0.36)
    axC.set_xlabel("Islet Pathway Dysregulation in T2D vs ND (Hedges' g)")
    axC.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.015),
        fontsize=5.7,
        handlelength=1.15,
        borderpad=0.28,
        labelspacing=0.24,
        framealpha=0.95,
    )

    # Panel D: Matched 36 deg diagonal y-axis and x-axis labels
    axD = fig.add_subplot(gs[1, 1])
    cdf = pd.DataFrame(adip["correlation_matrix"])
    piv_r, piv_q = cdf.pivot(index="pathway", columns="trait", values="spearman_rho"), cdf.pivot(index="pathway", columns="trait", values="fdr_q")
    annot_mat = np.empty(piv_r.shape, dtype=object)
    for i in range(piv_r.shape[0]):
        for j in range(piv_r.shape[1]):
            rv, qv = piv_r.iloc[i, j], piv_q.iloc[i, j]
            st = "***" if qv < 1e-3 else ("**" if qv < 1e-2 else ("*" if qv < 0.05 else ""))
            annot_mat[i, j] = f"{rv:+.2f}\n{st}" if st else f"{rv:+.2f}"
    hmD = sns.heatmap(
        piv_r, ax=axD, cmap=NPG_DIVERGING, center=0.0, vmin=-0.55, vmax=0.55, annot=annot_mat, fmt="",
        annot_kws={"size": 5.0, "linespacing": 0.88}, cbar_kws={"shrink": 0.82, "label": r"Spearman $\rho$"},
    )
    cbarD_ax = hmD.collections[0].colorbar.ax
    axD.set_xticklabels(axD.get_xticklabels(), rotation=36, ha="right", fontsize=6.8)
    axD.set_yticklabels(axD.get_yticklabels(), rotation=36, ha="right", va="top", fontsize=7.0)
    axD.set_xlabel("METSIM Donor Cardiometabolic Phenotype"); axD.set_ylabel("")

    panels = [
        {"tag": "A", "title": "Human Pancreatic Islet Progression (GSE164416)", "ax": axA, "rows": (0, 1), "cols": (0, 1)},
        {"tag": "B", "title": f"Cross-Cohort Islet DE Replication (r={irep['pearson_r']:.3f}, Concord={100*irep['sign_concordance_fdr_sig']:.1f}%)", "ax": axB, "rows": (0, 1), "cols": (1, 2)},
        {"tag": "C", "title": "Independent Replication of Islet Pathway Dysregulation", "ax": axC, "rows": (1, 2), "cols": (0, 1)},
        {"tag": "D", "title": f"Subcutaneous Adipose Programs vs Clinical Traits (GSE70353, N={adip['n_donors']})", "ax": axD, "cbar_ax": cbarD_ax, "rows": (1, 2), "cols": (1, 2)},
    ]
    extra = _finalize_two_frame_figure(fig, panels, nrows=2, ncols=2, width_ratios=[0.95, 1.05])
    return _save_fig(fig, "Fig6_Pancreatic_Islet_and_Adipose_Transcriptomics", extra_artists=extra)


def plot_fig7(ssot: Dict[str, Any]) -> Tuple[Path, Path]:
    mr = ssot["stages"]["stage7_omics_mr"]["mendelian_randomization"]
    uni_df = pd.DataFrame(mr["univariable_mr"]).sort_values("ivw_beta", ascending=True).reset_index(drop=True)
    mvmr_df = pd.DataFrame(mr["multivariable_mr"]).sort_values("mvmr_beta", ascending=True).reset_index(drop=True)
    diag = pd.read_parquet(DATA_PROC_DIR / "stage7_mr_top_driver_instruments.parquet")

    fig = plt.figure(figsize=(14.8, 11.2))
    gs = gridspec.GridSpec(2, 2, left=0.12, right=0.97, top=0.93, bottom=0.07, wspace=0.35, hspace=0.40)

    # Panel A: Angled exposure y-labels and expanded log-scale x-limit for unclipped right labels
    axA = fig.add_subplot(gs[0, 0])
    y_u = np.arange(len(uni_df))
    axA.axvline(1.0, color="#334155", ls="--", lw=1.0)
    max_text_anchor = 1.0
    for i, r in uni_df.iterrows():
        axA.errorbar(r["ivw_or"], i + 0.20, xerr=[[r["ivw_or"] - r["ivw_or_ci_low"]], [r["ivw_or_ci_high"] - r["ivw_or"]]],
                     fmt="o", color=NPG_DARK["crimson"], ms=5.4, capsize=2.4, lw=1.5, label="IVW (Random Effects)" if i == 0 else None)
        axA.errorbar(r["outlier_trimmed_ivw_or"], i, xerr=[[r["outlier_trimmed_ivw_or"] - r["outlier_trimmed_ivw_or_ci_low"]], [r["outlier_trimmed_ivw_or_ci_high"] - r["outlier_trimmed_ivw_or"]]],
                     fmt="^", color=NPG_DARK["pine"], ms=5.0, capsize=2.2, lw=1.3, label="Outlier-Trimmed Radial IVW" if i == 0 else None)
        wm_lo, wm_hi = math.exp(r["wm_beta"] - 1.96 * r["wm_se"]), math.exp(r["wm_beta"] + 1.96 * r["wm_se"])
        axA.errorbar(r["wm_or"], i - 0.20, xerr=[[r["wm_or"] - wm_lo], [wm_hi - r["wm_or"]]],
                     fmt="s", color=NPG_DARK["navy"], ms=4.2, capsize=2.0, lw=1.1, label="Weighted Median" if i == 0 else None)
        anchor_x = max(r["ivw_or_ci_high"], r["outlier_trimmed_ivw_or_ci_high"], wm_hi) * 1.06
        max_text_anchor = max(max_text_anchor, anchor_x)
        axA.text(anchor_x, i,
                 f"OR={r['ivw_or']:.2f} | Trim={r['outlier_trimmed_ivw_or']:.2f} ($I^2_{{\\mathrm{{GX}}}}$={r['i2_gx_pct']:.0f}%)",
                 va="center", fontsize=5.8, color="#0F172A")
    axA.set_xscale("log"); axA.set_yticks(y_u)
    axA.set_yticklabels([lbl.split("(")[0].strip() for lbl in uni_df["label"]], fontsize=7.0, rotation=32, ha="right", va="top")
    axA.set_xlim(0.42, max_text_anchor * 45.0)
    axA.set_xlabel("Causal Odds Ratio for Type 2 Diabetes (Log Scale, 95% CI)")
    axA.legend(loc="lower right", fontsize=6.2)

    axB = fig.add_subplot(gs[0, 1])
    top_exp_id = str(diag["exposure_id"].iloc[0])
    top_rec = next(r for r in mr["univariable_mr"] if r["exposure_id"] == top_exp_id)
    bx_raw, by_raw = diag["bx"].to_numpy(dtype=np.float64), diag["by"].to_numpy(dtype=np.float64)
    sign_o = np.where(bx_raw < 0, -1.0, 1.0)
    bx, by, se_y = np.abs(bx_raw), by_raw * sign_o, diag["se_y"].to_numpy(dtype=np.float64)
    axB.errorbar(bx, by, yerr=1.96 * se_y, fmt="o", ms=3.5, color=NPG_DARK["chambray"], ecolor="#CBD5E1", alpha=0.72, lw=0.7)
    xg = np.linspace(0, max(bx) * 1.06, 100)
    axB.plot(xg, top_rec["ivw_beta"] * xg, color=NPG_DARK["crimson"], lw=2.0, label=f"IVW (OR={top_rec['ivw_or']:.2f})")
    axB.plot(xg, top_rec["outlier_trimmed_ivw_beta"] * xg, color=NPG_DARK["pine"], lw=1.9, ls="--", label=f"Outlier-Trimmed IVW (OR={top_rec['outlier_trimmed_ivw_or']:.2f}, -{top_rec['n_radial_outliers']} SNPs)")
    axB.plot(xg, top_rec["egger_intercept"] + top_rec["egger_beta"] * xg, color=NPG_DARK["plum"], lw=1.5, ls="-.", label=f"MR-Egger (Int p={top_rec['egger_intercept_p']:.2f}, $I^2_{{\\mathrm{{GX}}}}$={top_rec['i2_gx_pct']:.1f}%)")
    axB.axhline(0, color="#94A3B8", lw=0.7, ls=":")
    axB.set_xlabel(f"SNP Effect on {top_rec['label'].split('(')[0].strip()} (Exposure-Increasing Allele)")
    axB.set_ylabel("SNP Effect on Type 2 Diabetes (Log-OR)")
    axB.legend(loc="upper left", fontsize=6.5)

    axC = fig.add_subplot(gs[1, 0])
    wald, prec = by / np.clip(bx, 1e-6, None), bx / np.clip(se_y, 1e-6, None)
    axC.scatter(wald, prec, s=20, color=NPG_DARK["chambray"], alpha=0.68, edgecolor="white", lw=0.4)
    axC.axvline(top_rec["ivw_beta"], color=NPG_DARK["crimson"], lw=2.0, label=f"IVW $\\beta$ = {top_rec['ivw_beta']:.3f}")
    axC.axvline(top_rec["outlier_trimmed_ivw_beta"], color=NPG_DARK["pine"], lw=1.7, ls="--", label=f"Trimmed $\\beta$ = {top_rec['outlier_trimmed_ivw_beta']:.3f}")
    axC.axvspan(top_rec["loo_min_beta"], top_rec["loo_max_beta"], color=NPG_DARK["apricot"], alpha=0.35, label=f"LOO Range [{top_rec['loo_min_beta']:.3f}, {top_rec['loo_max_beta']:.3f}]")
    axC.set_xlim(np.percentile(wald, 2) - 0.5, np.percentile(wald, 98) + 0.5)
    axC.set_xlabel(r"Per-Instrument Wald Ratio ($\beta_Y / \beta_X$)")
    axC.set_ylabel(r"Instrument Precision ($|\beta_X| / \mathrm{SE}_Y$)")
    axC.legend(loc="upper right", fontsize=6.6)

    # Panel D: Angled exposure y-labels matching Panel A
    axD = fig.add_subplot(gs[1, 1])
    ym = np.arange(len(mvmr_df))
    axD.axvline(1.0, color="#334155", ls="--", lw=1.0)
    for i, r in mvmr_df.iterrows():
        axD.errorbar(r["mvmr_or"], i, xerr=[[r["mvmr_or"] - r["mvmr_or_ci_low"]], [r["mvmr_or_ci_high"] - r["mvmr_or"]]],
                     fmt="D", color=NPG_DARK["crimson"] if r["mvmr_p"] < 0.05 else NPG_DARK["slate"], ms=6.8, capsize=3.5, lw=1.9)
        p_txt = f"{r['mvmr_p']:.1e}" if r["mvmr_p"] < 1e-3 else f"{r['mvmr_p']:.3f}"
        txt_x = max(float(r["mvmr_or_ci_high"]) * 1.07, 1.05)
        axD.text(
            txt_x,
            i,
            f"OR={r['mvmr_or']:.2f} ({r['mvmr_or_ci_low']:.2f}-{r['mvmr_or_ci_high']:.2f}, p={p_txt})",
            va="center",
            fontsize=6.5,
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.8),
        )
    axD.set_xscale("log"); axD.set_yticks(ym)
    axD.set_yticklabels([lbl.split("(")[0].strip() for lbl in mvmr_df["label"]], fontsize=7.2, rotation=32, ha="right", va="top")
    axD.set_xlim(min(0.45, min(mvmr_df["mvmr_or_ci_low"]) * 0.8), max(mvmr_df["mvmr_or_ci_high"]) * 6.0)
    axD.set_xlabel("Direct Conditional Causal Odds Ratio for T2D (MVMR, 95% CI)")

    panels = [
        {"tag": "A", "title": "Two-Sample & Outlier-Robust MR on Type 2 Diabetes", "ax": axA, "rows": (0, 1), "cols": (0, 1)},
        {"tag": "B", "title": f"MR Slope Diagnostics: {top_rec['label'].split('(')[0].strip()} $\\rightarrow$ T2D", "ax": axB, "rows": (0, 1), "cols": (1, 2)},
        {"tag": "C", "title": f"Funnel Symmetry & LOO Sensitivity ({int(top_rec['n_ivs_1000kb'])} IVs, Steiger={top_rec['steiger_pass_pct']:.1f}%)", "ax": axC, "rows": (1, 2), "cols": (0, 1)},
        {"tag": "D", "title": f"Multivariable MR Direct Effects ({int(mvmr_df['n_joint_ivs'].iloc[0])} Joint Independent IVs)", "ax": axD, "rows": (1, 2), "cols": (1, 2)},
    ]
    extra = _finalize_two_frame_figure(fig, panels, nrows=2, ncols=2, width_ratios=[1.04, 0.96])
    return _save_fig(fig, "Fig7_Mendelian_Randomization_Causal_Forest_and_MVMR", extra_artists=extra)


def plot_fig4(ssot: Dict[str, Any]) -> Tuple[Path, Path]:
    s4 = ssot["stages"]["stage4_binn_benchmark"]
    s5 = ssot["stages"]["stage5_clinical_utility"]
    arms = s4["sensitivity_arms"]
    bench_p = {r["model"]: r["AUROC"] for r in s5["benchmark_metrics"] if r["cohort"] == "External_P_Locked"}

    fig = plt.figure(figsize=(15.0, 11.2))
    gs = gridspec.GridSpec(2, 2, left=0.13, right=0.97, top=0.93, bottom=0.07, wspace=0.38, hspace=0.40)

    # Panel A: Legend moved cleanly to top-left with extra upper headroom
    axA = fig.add_subplot(gs[0, 0])
    show_m = ["Traditional_Clinical_Baseline", "Occam_ElasticNet_Core", "XGBoost_CUDA_Hist", "PathwayAware_T2DM_BINN", "Cardiometabolic_SuperLearner"]
    xm = np.arange(len(show_m))
    w = 0.25
    v_prim = [bench_p[m] for m in show_m]
    v_undiag = [arms["arm2_undiagnosed_t2d"]["frozen_primary_models"][m]["external_p_auroc"] for m in show_m]
    v_medn = [arms["arm3_medication_naive"]["frozen_primary_models"][m]["external_p_auroc"] for m in show_m]
    b1 = axA.bar(xm - w, v_prim, width=w, color=NPG_DARK["navy"], label="Arm 1: All T2D (External P, N=1,990)")
    b2 = axA.bar(xm, v_undiag, width=w, color=NPG_DARK["crimson"], label=f"Arm 2: Undiagnosed-Only (N={arms['arm2_undiagnosed_t2d']['n_external_p']}, {arms['arm2_undiagnosed_t2d']['n_external_p_undiag_t2d']} cases)")
    b3 = axA.bar(xm + w, v_medn, width=w, color=NPG_DARK["pine"], label=f"Arm 3: Rx Med-Naive (N={arms['arm3_medication_naive']['n_external_p']}, {arms['arm3_medication_naive']['n_external_p_t2d']} cases)")
    for bars in (b1, b2, b3):
        for b in bars:
            axA.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.003, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=5.8, rotation=45)
    axA.set_xticks(xm)
    axA.set_xticklabels(["Trad\nBase", "Occam\nCore", "XGBoost\nCUDA", "6-Pillar\nBINN", "Super-\nLearner"], fontsize=7.5)
    axA.set_ylim(0.76, 1.075)
    axA.set_ylabel("Locked External P AUROC")
    axA.legend(loc="upper left", fontsize=6.2)

    # Panel B: Reduced bar height & internal bottom whitespace so legend sits cleanly INSIDE Frame 2
    axB = fig.add_subplot(gs[0, 1])
    confs = s5["conformal_triage"]
    yl = np.arange(len(confs))
    bar_h = 0.54
    lbls_c = [
        f"{r['cohort'].replace('External_P_Primary', 'External P').replace('External_L_PostPandemic', 'External L (Post-Pand)')}\n"
        f"$\\alpha$={r['alpha']:.2f} (Cov={100*r['empirical_coverage_overall']:.1f}%)"
        for r in confs
    ]
    ro_p = np.array([r["zone_rule_out_pct"] for r in confs])
    def_p = np.array([r["zone_defer_lab_pct"] for r in confs])
    ri_p = np.array([r["zone_rule_in_pct"] for r in confs])
    axB.barh(yl, ro_p, height=bar_h, color=NPG_DARK["pine"], alpha=0.92, label="Confident Rule-Out {0}")
    axB.barh(yl, def_p, left=ro_p, height=bar_h, color="#CBD5E1", alpha=0.95, edgecolor=NPG_DARK["slate"], lw=0.5, label="Ambiguous Defer-to-Lab {0,1}")
    axB.barh(yl, ri_p, left=ro_p + def_p, height=bar_h, color=NPG_DARK["crimson"], alpha=0.92, label="Confident Rule-In {1}")
    for i, r in enumerate(confs):
        if ro_p[i] > 10:
            axB.text(ro_p[i] / 2, i, f"{ro_p[i]:.1f}%\nNPV={r['zone_rule_out_npv']:.3f}", ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
        if def_p[i] > 8:
            axB.text(ro_p[i] + def_p[i] / 2, i, f"{def_p[i]:.1f}%\nDefer", ha="center", va="center", fontsize=5.7, color="#1E293B", fontweight="bold")
        if ri_p[i] > 10:
            axB.text(ro_p[i] + def_p[i] + ri_p[i] / 2, i, f"{ri_p[i]:.1f}%\nPPV={r['zone_rule_in_ppv']:.2f}", ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
        axB.text(101.5, i, f"-{r['lab_testing_reduction_pct']:.0f}% Labs", va="center", fontsize=6.4, fontweight="bold", color=NPG_DARK["navy"])
    axB.set_yticks(yl); axB.set_yticklabels(lbls_c, fontsize=6.8)
    axB.set_xlim(0, 126)
    axB.set_ylim(-1.12, len(confs) - 0.35)
    axB.set_xlabel("Proportion of Screened Adults (%)")
    axB.legend(loc="lower center", bbox_to_anchor=(0.50, 0.015), ncol=3, fontsize=5.7, columnspacing=0.8, handlelength=1.1, borderaxespad=0.0)

    # Panel C: Temporal Covariate Shift with generous left margin inside Frame 2
    axC = fig.add_subplot(gs[1, 0])
    sh_df = pd.DataFrame(s5["temporal_covariate_shift"]).head(14).iloc[::-1].reset_index(drop=True)
    ys = np.arange(len(sh_df))
    h = 0.36
    axC.barh(ys + h / 2, sh_df["psi_ghi_to_p"], height=h, color=NPG_DARK["chambray"], label=r"Pre-Pandemic Shift (G+H+I $\rightarrow$ P)")
    axC.barh(ys - h / 2, sh_df["psi_ghi_to_l"], height=h, color=NPG_DARK["crimson"], label=r"Post-Pandemic Shift (G+H+I $\rightarrow$ L)")
    axC.axvline(0.10, color=NPG_DARK["slate"], ls="--", lw=1.0, label="Moderate Shift (PSI=0.10)")
    axC.axvline(0.25, color=NPG_DARK["burgundy_dark"], ls="-.", lw=1.05, label="Major Shift (PSI=0.25)")
    axC.set_yticks(ys); axC.set_yticklabels(sh_df["feature"], fontsize=7.0)
    axC.set_xlabel("Population Stability Index (PSI, 10 Discovery Quantile Bins)")
    axC.legend(loc="lower right", fontsize=6.3)

    # Panel D: Recalibration-in-the-Large
    axD = fig.add_subplot(gs[1, 1])
    rec_df = pd.DataFrame(s5["recalibration_in_the_large"])
    xr = np.arange(len(rec_df))
    wr = 0.34
    b_fr = axD.bar(xr - wr / 2, rec_df["frozen_ece"], width=wr, color=NPG_DARK["cinnabar"], label="Frozen Discovery Calibration (ECE)")
    b_rc = axD.bar(xr + wr / 2, rec_df["recal_ece"], width=wr, color=NPG_DARK["pine"], label="Intercept-Only Recalibration-in-the-Large (ECE)")
    for b in list(b_fr) + list(b_rc):
        axD.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.001, f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    axD.set_xticks(xr)
    axD.set_xticklabels([c.replace("_", "\n") for c in rec_df["cohort"]], fontsize=6.8)
    axD.set_ylabel("Expected Calibration Error (ECE)")
    axD.set_ylim(0, max(rec_df["frozen_ece"]) * 1.34)
    axD.legend(loc="upper left", fontsize=6.6)

    panels = [
        {"tag": "A", "title": "Awareness & Medication Sensitivity Audit (External P)", "ax": axA, "rows": (0, 1), "cols": (0, 1)},
        {"tag": "B", "title": "Mondrian Split Conformal 3-Zone Clinical Triage Policy", "ax": axB, "rows": (0, 1), "cols": (1, 2)},
        {"tag": "C", "title": r"Temporal Covariate Shift (2011-2016 $\rightarrow$ 2017-2020 $\rightarrow$ 2021-2023)", "ax": axC, "rows": (1, 2), "cols": (0, 1)},
        {"tag": "D", "title": "Calibration Maintenance: Frozen vs. Intercept-Only Recalibration", "ax": axD, "rows": (1, 2), "cols": (1, 2)},
    ]
    extra = _finalize_two_frame_figure(fig, panels, nrows=2, ncols=2, width_ratios=[0.96, 1.04])
    return _save_fig(fig, "Fig4_Undiagnosed_MedNaive_Conformal_Triage_and_Temporal_Shift", extra_artists=extra)


def plot_fig8(ssot: Dict[str, Any]) -> Tuple[Path, Path]:
    s8 = ssot["stages"]["stage8_layer5_survival"]
    cn = s8["cohort_5a_china_211k"]
    ir = s8["cohort_5b_iran_tlgs"]
    us = s8["cohort_5c_us_nhanes_linked_mortality"]

    fig = plt.figure(figsize=(15.0, 11.2))
    gs = gridspec.GridSpec(2, 2, left=0.11, right=0.97, top=0.93, bottom=0.07, wspace=0.30, hspace=0.40)

    # Panel A: Cross-Continent Prospective C-Index Benchmark
    axA = fig.add_subplot(gs[0, 0])
    cn_map = {r["model"]: r for r in cn["native_5fold_cv"]}
    ir_map = {r["model"]: r for r in ir["native_5fold_cv"]}
    us_dm = next(r for r in us["endpoints"] if r["endpoint"] == "Diabetes_Attributed_Mortality_FullCohort")
    us_all = next(r for r in us["endpoints"] if r["endpoint"] == "All_Cause_Mortality_FullCohort")

    lbls_a = [
        "US " + r"$\rightarrow$" + " China 211k\nZero-Shot (21f)", "China 211k\nCoxNet", "China 211k\nXGBoost-Cox",
        "China 211k\nDeepSurv", "China 211k\nLeave-Sites-Out", "China Complete\nCase (13f)",
        "US " + r"$\rightarrow$" + " Iran TLGS\nZero-Shot (10y)", "Iran TLGS 10y\nDeepSurv", "US NHANES 9y\nAll-Cause Mort",
        "US NHANES 9y\nDM-Flag Mort",
    ]
    vals_a = [
        cn["zeroshot_us_transfer"]["us_to_china211k_full"]["harrell_c"],
        cn_map["CoxNet_Penalized"]["harrell_c"],
        cn_map["XGBoost_Cox_CUDA"]["harrell_c"],
        cn_map["PathwayAware_T2DM_DeepSurv"]["harrell_c"],
        cn["leave_sites_out_geographic_cv"]["deepsurv_leave_sites_out_c"],
        cn["complete_case_core_sensitivity"]["deepsurv_c"],
        ir["zeroshot_us_transfer"]["harrell_c"],
        ir_map["PathwayAware_T2DM_DeepSurv"]["harrell_c"],
        us_all["harrell_c"],
        us_dm["harrell_c"],
    ]
    cols_a = [
        NPG_DARK["shakespeare"], NPG_DARK["slate"], NPG_DARK["chambray"], NPG_DARK["crimson"],
        NPG_DARK["plum"], NPG_DARK["bronze"], NPG_DARK["persian_green"], NPG_DARK["pine"],
        NPG_DARK["navy"], NPG_DARK["ochre"],
    ]
    ya = np.arange(len(lbls_a))[::-1]
    bars = axA.barh(ya, vals_a, color=cols_a, height=0.66, alpha=0.92, edgecolor="white")
    for b, v in zip(bars, vals_a):
        axA.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=6.5, fontweight="bold")
    axA.set_yticks(ya); axA.set_yticklabels(lbls_a, fontsize=6.8)
    axA.set_xlim(0.65, min(0.96, max(vals_a) + 0.065))
    axA.set_xlabel("Prospective Harrell's C-Index (Non-Glycemic Predictors)")

    q_cols = [NPG_DARK["shakespeare"], NPG_DARK["persian_green"], NPG_DARK["chambray"], NPG_DARK["crimson"]]

    def _plot_km_quartiles(
        ax: plt.Axes,
        q_obj: Dict[str, Any],
        xmax: float,
        ylabel: str,
        ymax_mult: float = 1.18,
        extra_box_text: Optional[str] = None,
    ) -> Any:
        max_y = 0.0
        for qi, qd in enumerate(q_obj["quartiles"]):
            y_vals = np.array(qd["km_cum_inc"]) * 100.0
            max_y = max(max_y, float(np.max(y_vals)) if len(y_vals) else 0.0)
            ax.step(qd["km_times"], y_vals, where="post", color=q_cols[qi], lw=2.0,
                    label=f"{qd['quartile']} (n={qd['n']:,}, ev={qd['n_events']:,}, {qd['event_rate_pct']:.1f}%)")
        p_txt = "<1e-300" if q_obj["logrank_p"] == 0.0 else f"{q_obj['logrank_p']:.2e}"
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.02 * max_y, max_y * ymax_mult)
        ax.set_xlabel("Prospective Follow-Up Time (Years)")
        ax.set_ylabel(ylabel)

        t_hr = ax.text(
            0.025, 0.965,
            f"Q4 vs Q1 HR = {q_obj['hr_q4_vs_q1']:.2f} ({q_obj['hr_q4_vs_q1_ci'][0]:.2f}-{q_obj['hr_q4_vs_q1_ci'][1]:.2f})\n"
            f"Log-rank $\\chi^2$ = {q_obj['logrank_chi2']:.1f} (p = {p_txt})",
            transform=ax.transAxes, fontsize=6.6, va="top", ha="left", zorder=9,
            bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#334155", lw=0.8),
        )
        leg_q = ax.legend(loc="upper left", bbox_to_anchor=(0.025, 0.80), fontsize=6.2, borderaxespad=0.0, framealpha=0.95)
        stack_items: List[Tuple[str, Any]] = [("text", t_hr), ("legend", leg_q)]
        if extra_box_text is not None:
            t_adj = ax.text(
                0.025, 0.54,
                extra_box_text,
                transform=ax.transAxes, fontsize=6.4, va="top", ha="left", zorder=9,
                bbox=dict(boxstyle="round,pad=0.28", fc="#F1F5F9", ec=NPG_DARK["navy"], lw=0.8),
            )
            stack_items.append(("text", t_adj))
        return lambda: _align_vertical_boxes_left(ax, stack_items, x_left=0.025, y_top=0.965, v_gap=0.022)

    axB = fig.add_subplot(gs[0, 1])
    hook_b = _plot_km_quartiles(axB, cn_map["PathwayAware_T2DM_DeepSurv"]["quartile_stratification"], xmax=6.5, ylabel="Cumulative Incident T2D (%)", ymax_mult=1.18)

    axC = fig.add_subplot(gs[1, 0])
    hook_c = _plot_km_quartiles(axC, ir_map["PathwayAware_T2DM_DeepSurv"]["quartile_stratification"], xmax=12.0, ylabel="Cumulative Incident T2D (%)", ymax_mult=1.18)

    axD = fig.add_subplot(gs[1, 1])
    adj_txt = (
        f"Age/Sex-Adjusted HR per SD:\n"
        f"- All-Cause: {us_all['age_sex_adj_hr_per_sd']:.2f} (p={us_all['age_sex_adj_p']:.1e})\n"
        f"- Diabetes-Flagged: {us_dm['age_sex_adj_hr_per_sd']:.2f} (p={us_dm['age_sex_adj_p']:.1e})"
    )
    hook_d = _plot_km_quartiles(axD, us_all["quartile_stratification"], xmax=9.0, ylabel="Cumulative All-Cause Mortality (%)", ymax_mult=1.30, extra_box_text=adj_txt)

    panels = [
        {"tag": "A", "title": "Layer 5 Multi-Continent Prospective Survival Benchmark (N=231,920)", "ax": axA, "rows": (0, 1), "cols": (0, 1)},
        {"tag": "B", "title": f"East Asia: China Rich Healthcare (N=211,833, DeepSurv C={cn_map['PathwayAware_T2DM_DeepSurv']['harrell_c']:.4f})", "ax": axB, "rows": (0, 1), "cols": (1, 2), "post_fit": hook_b},
        {"tag": "C", "title": f"West Asia: Iran TLGS 10-Yr Cohort (N=3,981, DeepSurv C={ir_map['PathwayAware_T2DM_DeepSurv']['harrell_c']:.4f})", "ax": axC, "rows": (1, 2), "cols": (0, 1), "post_fit": hook_c},
        {"tag": "D", "title": f"North America: US NHANES 9-Yr Mortality (N={us['n']:,}, Frozen Non-Glycemic SL)", "ax": axD, "rows": (1, 2), "cols": (1, 2), "post_fit": hook_d},
    ]
    extra = _finalize_two_frame_figure(fig, panels, nrows=2, ncols=2, width_ratios=[1.02, 0.98])
    return _save_fig(fig, "Fig8_Prospective_CrossAncestry_DeepSurv_and_US_Mortality", extra_artists=extra)


def plot_figs4(ssot: Dict[str, Any]) -> Tuple[Path, Path]:
    s6 = ssot["stages"]["stage6_xai_subtyping"]
    sub = s6["regime_b_subtyping"]
    comp = sub["complication_enrichment"]
    npz = np.load(DATA_PROC_DIR / "stage6_xai_matrices_external.npz", allow_pickle=True)
    df_ext = pd.read_parquet(DATA_PROC_DIR / "nhanes_external_p_primary.parquet")
    feats, shap_ext = list(npz["features"]), npz["shap_ext"]

    fig = plt.figure(figsize=(15.2, 11.2))
    gs = gridspec.GridSpec(2, 2, left=0.16, right=0.97, top=0.93, bottom=0.07, wspace=0.34, hspace=0.40)

    # Panel A: Insulin-Dependency & CKD Complication Enrichment
    axA = fig.add_subplot(gs[0, 0])
    pd_profs, pe_profs = sub["profiles_discovery"], sub["profiles_external"]
    xc = np.arange(len(pd_profs))
    w = 0.20
    axA.bar(xc - 1.5 * w, [p["pct_Insulin_Dependent"] for p in pd_profs], width=w, color=NPG_DARK["crimson"], label=f"Insulin Use: G+H+I (p={comp['Discovery_GHI']['insulin_p']:.1e})")
    axA.bar(xc - 0.5 * w, [p["pct_Insulin_Dependent"] for p in pe_profs], width=w, color=NPG_DARK["apricot"], label=f"Insulin Use: Ext P (p={comp['External_P']['insulin_p']:.1e})")
    axA.bar(xc + 0.5 * w, [p["pct_CKD_History"] for p in pd_profs], width=w, color=NPG_DARK["navy"], label=f"CKD History: G+H+I (p={comp['Discovery_GHI']['ckd_p']:.2f})")
    axA.bar(xc + 1.5 * w, [p["pct_CKD_History"] for p in pe_profs], width=w, color=NPG_DARK["shakespeare"], label=f"CKD History: Ext P (p={comp['External_P']['ckd_p']:.2f})")
    for i in range(len(pd_profs)):
        axA.text(i - 1.5 * w, pd_profs[i]["pct_Insulin_Dependent"] + 0.8, f"{pd_profs[i]['pct_Insulin_Dependent']:.1f}%", ha="center", fontsize=5.8, fontweight="bold")
        axA.text(i - 0.5 * w, pe_profs[i]["pct_Insulin_Dependent"] + 0.8, f"{pe_profs[i]['pct_Insulin_Dependent']:.1f}%", ha="center", fontsize=5.8, fontweight="bold")
    axA.set_xticks(xc)

    def _wrap_sub(lbl: str) -> str:
        parts = lbl.split(": ", 1)
        if len(parts) == 2:
            words = parts[1].split(" ")
            mid = max(1, len(words) // 2)
            return f"{parts[0]}:\n{' '.join(words[:mid])}\n{' '.join(words[mid:])}"
        return lbl

    axA.set_xticklabels([_wrap_sub(p["phenotype_label"]) for p in pd_profs], fontsize=6.8)
    axA.set_ylabel("Prevalence Within T2D Subtype (%)")
    axA.set_ylim(0, max(max(p["pct_Insulin_Dependent"] for p in pe_profs), max(p["pct_Insulin_Dependent"] for p in pd_profs)) * 1.40)
    axA.legend(loc="upper right", fontsize=6.1)

    # Panel B: Synergy callout box moved cleanly to top-right corner clear of scatter & U-curve
    axB = fig.add_subplot(gs[0, 1])
    i_wt10 = feats.index("Pct_Wt_Change_10yr")
    wt10, fh = df_ext["Pct_Wt_Change_10yr"].to_numpy(), df_ext["Family_History_T2D"].to_numpy()
    sh_wt10 = shap_ext[:, i_wt10]
    m0 = (fh == 0.0) & np.isfinite(wt10) & (wt10 >= -40) & (wt10 <= 80)
    m1 = (fh == 1.0) & np.isfinite(wt10) & (wt10 >= -40) & (wt10 <= 80)
    axB.scatter(wt10[m0], sh_wt10[m0], s=12, alpha=0.40, color=NPG_DARK["navy"], label="No Family History")
    axB.scatter(wt10[m1], sh_wt10[m1], s=14, alpha=0.50, color=NPG_DARK["crimson"], label="First-Degree Family History")
    for mg, cg in [(m0, NPG_DARK["navy"]), (m1, NPG_DARK["crimson"])]:
        xv, yv = wt10[mg], sh_wt10[mg]
        qs = np.quantile(xv, np.linspace(0.05, 0.95, 10))
        bx, by = [], []
        for bi in range(len(qs) - 1):
            bm = (xv >= qs[bi]) & (xv < qs[bi + 1])
            if np.sum(bm) >= 10:
                bx.append(float(np.median(xv[bm]))); by.append(float(np.mean(yv[bm])))
        axB.plot(bx, by, color=cg, lw=2.3)
    axB.axhline(0, color="#94A3B8", ls=":", lw=0.8); axB.axvline(10.0, color="#334155", ls="--", lw=0.9)
    ymin_b, ymax_b = axB.get_ylim()
    axB.set_ylim(ymin_b, ymax_b + 0.14 * (ymax_b - ymin_b))
    syn_w = next(r for r in s6["synergy_2x2"] if r["cohort"] == "External_P" and r["feat_b"] == "Pct_Wt_Change_10yr")
    axB.text(
        0.97,
        0.96,
        f"$2 \\times 2$ Synergy (Ext P, $\\geq$10% Gain):\nJoint OR={syn_w['OR_Both']:.2f} ({syn_w['OR_Both_ci'][0]:.2f}-{syn_w['OR_Both_ci'][1]:.2f})\nRERI={syn_w['RERI']:+.2f} | AP={100*syn_w['AP_due_to_interaction']:.1f}%",
        transform=axB.transAxes,
        fontsize=6.6,
        va="top",
        ha="right",
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.26", fc="#FDF2F2", ec=NPG_DARK["crimson"], lw=0.8),
    )
    axB.set_xlabel("10-Year Weight Change (%) [Pillar 6]"); axB.set_ylabel("TreeSHAP Attribution (Log-Odds)")
    axB.legend(loc="lower right", fontsize=6.7)

    # Panel C: Biological 2x2 Synergy Matrix with full left label padding & internal bottom legend
    axC = fig.add_subplot(gs[1, 0])
    ext_syns = [r for r in s6["synergy_2x2"] if r["cohort"] == "External_P"]
    ys = np.arange(len(ext_syns))[::-1]
    axC.axvline(1.0, color="#334155", ls="--", lw=0.9)
    for idx_s, r in enumerate(ext_syns):
        yi = ys[idx_s]
        axC.errorbar(r["OR_Both"], yi, xerr=[[r["OR_Both"] - r["OR_Both_ci"][0]], [r["OR_Both_ci"][1] - r["OR_Both"]]],
                     fmt="o", color=NPG_DARK["crimson"], ms=6.2, capsize=3.2, lw=1.7, label="Joint OR (Both Exposed)" if idx_s == 0 else None)
        axC.scatter([r["OR_A_only"]], [yi + 0.16], marker="s", s=28, color=NPG_DARK["navy"], label="OR (Exposure A Only)" if idx_s == 0 else None)
        axC.scatter([r["OR_B_only"]], [yi - 0.16], marker="^", s=28, color=NPG_DARK["pine"], label="OR (Exposure B Only)" if idx_s == 0 else None)
        axC.text(r["OR_Both_ci"][1] * 1.06, yi, f"OR={r['OR_Both']:.2f} | RERI={r['RERI']:+.2f}", va="center", fontsize=6.3)
    axC.set_xscale("log"); axC.set_yticks(ys)
    axC.set_yticklabels(
        [
            r["pair"].replace("_NativeP", "").replace(" x ", r" $\times$ ").replace(">=", r"$\geq$").replace("<=", r"$\leq$")
            for r in ext_syns
        ],
        fontsize=6.8,
    )
    axC.set_xlim(0.68, max(r["OR_Both_ci"][1] for r in ext_syns) * 6.5)
    axC.set_ylim(-1.45, len(ext_syns) - 0.35)
    axC.set_xlabel("Odds Ratio for Type 2 Diabetes (Log Scale, External P)")
    axC.legend(loc="lower center", bbox_to_anchor=(0.50, 0.015), ncol=3, fontsize=5.8, columnspacing=0.8, handletextpad=0.3, borderaxespad=0.0)

    # Panel D: 6-Pillar Aggregated Tri-Modal XAI Share
    axD = fig.add_subplot(gs[1, 1])
    p_df = pd.DataFrame(s6["pillar_aggregated_importance"])
    for col in ["treeshap_sum", "binn_ig_sum", "perm_sum"]:
        tot = max(float(p_df[col].sum()), 1e-9)
        p_df[col + "_pct"] = 100.0 * p_df[col] / tot
    xp = np.arange(len(p_df))
    wp = 0.26
    axD.bar(xp - wp, p_df["treeshap_sum_pct"], width=wp, color=NPG_DARK["crimson"], label="Exact TreeSHAP (%)")
    axD.bar(xp, p_df["binn_ig_sum_pct"], width=wp, color=NPG_DARK["navy"], label="256-pt BINN-IG (%)")
    axD.bar(xp + wp, p_df["perm_sum_pct"], width=wp, color=NPG_DARK["pine"], label="1,000-Rep GPU Perm (%)")
    pillar_3line = {
        "P1_Central_Adiposity": "P1:\nCentral\nAdiposity",
        "P2_Lipids_Hepatic": "P2:\nLipids &\nHepatic",
        "P3_Familial_Obstetric": "P3:\nFamilial &\nObstetric",
        "P4_Nutrition_Lifestyle": "P4:\nNutrition &\nLifestyle",
        "P5_Hemodynamic_Renal": "P5:\nHemodynamic\n& Renal",
        "P6_WeightTraj_Sleep_Psych": "P6:\nWeightTraj/\nSleep/Psych",
    }
    axD.set_xticks(xp)
    axD.set_xticklabels([pillar_3line.get(p, p) for p in p_df["pillar"]], fontsize=6.9)
    axD.set_ylabel("Share of Total Biological Pillar Attribution (%)")
    axD.legend(loc="upper right", fontsize=6.7)

    panels = [
        {"tag": "A", "title": "Complication & Insulin-Dependency Enrichment Across Subtypes", "ax": axA, "rows": (0, 1), "cols": (0, 1)},
        {"tag": "B", "title": r"Pillar 3 $\times$ Pillar 6: Family History $\times$ 10-Yr Weight Trajectory", "ax": axB, "rows": (0, 1), "cols": (1, 2)},
        {"tag": "C", "title": r"Biological $2 \times 2$ Synergy Matrix (Rothman RERI & Joint OR)", "ax": axC, "rows": (1, 2), "cols": (0, 1)},
        {"tag": "D", "title": "6-Pillar Pathophysiological Attribution Across All 3 XAI Modes", "ax": axD, "rows": (1, 2), "cols": (1, 2)},
    ]
    extra = _finalize_two_frame_figure(fig, panels, nrows=2, ncols=2, width_ratios=[1.04, 0.96])
    return _save_fig(fig, "FigS4_RegimeB_Subtypes_Complications_and_WeightTrajectory_Epistasis", extra_artists=extra)


def render_all_figures(update_ssot: bool = True, only: Optional[List[str]] = None) -> Dict[str, Any]:
    logger = get_logger()
    logger.info("Rendering figures (Fig1-Fig8 and FigS1-FigS4, 1200 DPI PNG + vector PDF)")
    ssot = load_ssot()

    builders = [
        ("Fig1", plot_fig1), ("Fig2", plot_fig2), ("Fig3", plot_fig3), ("Fig4", plot_fig4),
        ("Fig5", plot_fig5), ("Fig6", plot_fig6), ("Fig7", plot_fig7), ("Fig8", plot_fig8),
        ("FigS1", plot_figs1), ("FigS2", plot_figs2), ("FigS3", plot_figs3), ("FigS4", plot_figs4),
    ]
    if only:
        wanted = {t.strip().lower() for t in only}
        builders = [(tag, fn) for tag, fn in builders if tag.lower() in wanted]
    out_files: List[Dict[str, Any]] = []
    for tag, fn in builders:
        png_p, pdf_p = fn(ssot)
        logger.info(f"[FIGURE] {tag:<5}: {png_p.name} ({png_p.stat().st_size/1e6:.2f} MB) + {pdf_p.name} ({pdf_p.stat().st_size/1e3:.1f} KB)")
        out_files.append(
            {"tag": tag, "png": str(png_p.name), "pdf": str(pdf_p.name), "png_bytes": png_p.stat().st_size, "pdf_bytes": pdf_p.stat().st_size}
        )

    if update_ssot and not only:
        all_ok = len(out_files) == 12 and all(f["png_bytes"] > 10000 and f["pdf_bytes"] > 5000 for f in out_files)
        record_sanity_gate(
            ssot,
            "G44_ALL_12_FIGURES_1200DPI_PNG_AND_VECTOR_PDF",
            all_ok,
            f"Verified all {len(out_files)}/12 figures rendered non-empty in both 1200 DPI PNG and vector PDF (pdf.fonttype=42).",
            "Figures",
        )
        ssot["stages"]["figures"] = out_files
        save_ssot(ssot)
    logger.info("Figure rendering complete")
    return {"figures": out_files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render manuscript figures from saved results.")
    parser.add_argument("--no-ssot", action="store_true", help="Keep results/results.json untouched when regenerating figures.")
    parser.add_argument("--only", nargs="+", default=None, help="Optional subset of figure tags to render (e.g., Fig1 Fig5 FigS1).")
    args = parser.parse_args()
    render_all_figures(update_ssot=not args.no_ssot, only=args.only)

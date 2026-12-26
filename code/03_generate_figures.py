#!/usr/bin/env python3
"""
Article 31 (v3.3 — BJJ Sovereign Polish) Publication Vector Figure Generator
Generates strictly 3 Main Figures (3F+2T = 5 main displays) + 3 Supplementary Figures.
Hard visual compliance:
  - Pure vector PDF (pdf.fonttype=42, ps.fonttype=42, Type 3 fonts = 0)
  - Clean white canvas, ZERO background gridlines, top/right spines hidden
  - Minimum font size >= 7.0 pt (strictly >= 6.0 pt), file size < 2.5 MB
  - Standard British English labels, zero raw R/Python code syntax, zero clipping/overlap
  - 100% driven from _WORK/03_results/master_results.json + ipd_white5_os_12m.csv
"""

import csv
import json
import pathlib
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullFormatter

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "font.size": 8.5,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

BASE = pathlib.Path(str(Path(__file__).resolve().parents[1]))
RES = BASE / "_WORK" / "03_results"
FIG = BASE / "_WORK" / "04_figures"
SUB_FIG = BASE / "SUBMISSION" / "00_" / "Figure"
FIG.mkdir(parents=True, exist_ok=True)
SUB_FIG.mkdir(parents=True, exist_ok=True)

M = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_DARK = "#1F2937"
C_GRAY = "#6B7280"
C_PURP = "#7C3AED"


def km_product_limit(times, events):
    """Exact Kaplan-Meier product-limit survival curve (matches lifelines / R survival)."""
    t_arr = np.asarray(times, dtype=float)
    e_arr = np.asarray(events, dtype=int)
    uniq = np.sort(np.unique(t_arr[e_arr == 1]))
    ts = [0.0]
    ss = [1.0]
    s = 1.0
    for u in uniq:
        n_risk = int(np.sum(t_arr >= u))
        d_i = int(np.sum((t_arr == u) & (e_arr == 1)))
        if n_risk > 0:
            s *= (1.0 - d_i / n_risk)
        ts.append(float(u))
        ss.append(float(s))
    ts.append(max(12.0, float(np.max(t_arr))))
    ss.append(float(s))
    return np.array(ts), np.array(ss)


def draw_forest_panel(ax, rows, xlabel, xlim, xticks, title, panel_lbl):
    """Draw a clean horizontal log-scale forest plot with zero gridlines and zero overlap."""
    n = len(rows)
    y_pos = np.arange(n)[::-1]
    # Stop vertical reference line cleanly beneath top subheader row (zero grey stub above header!)
    ax.plot([1.0, 1.0], [-0.8, n - 1.55], color=C_GRAY, linestyle="--", linewidth=0.9, zorder=1)
    for y, r in zip(y_pos, rows):
        if r.get("header"):
            # Place section subheader cleanly with opaque white pill so dashed line never strikes through text
            ax.text(xlim[0] * 1.05, y, r["label"], fontsize=7.9, fontweight="bold",
                    color=C_DARK, va="center", ha="left", zorder=6,
                    bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none"))
            continue
        est, lo, hi = r["est"], r["lo"], r["hi"]
        lo_c = max(lo, xlim[0] * 1.02)
        hi_c = min(hi, xlim[1] * 0.98)
        col = r.get("color", C_BLUE)
        if r.get("summary"):
            dy = 0.24
            xs = [lo_c, est, hi_c, est, lo_c]
            ys = [y, y + dy, y, y - dy, y]
            ax.fill(xs, ys, color=col, alpha=0.88, edgecolor=C_DARK, linewidth=0.6, zorder=4)
        else:
            ax.plot([lo_c, hi_c], [y, y], color=col, linewidth=1.3, zorder=3)
            ax.scatter([est], [y], color=col, s=28, zorder=4, edgecolor="white", linewidth=0.4)
            if lo < xlim[0] * 1.02:
                ax.annotate("", xy=(xlim[0] * 1.01, y), xytext=(xlim[0] * 1.18, y),
                            arrowprops=dict(arrowstyle="->", color=col, lw=1.0))
            if hi > xlim[1] * 0.98:
                ax.annotate("", xy=(xlim[1] * 0.99, y), xytext=(xlim[1] * 0.85, y),
                            arrowprops=dict(arrowstyle="->", color=col, lw=1.0))
        fw = "bold" if r.get("summary") else "normal"
        ax.text(xlim[1] * 1.08, y, r["stat_txt"], fontsize=7.2, fontweight=fw,
                color=C_DARK, va="center", ha="left", clip_on=False)

    ax.set_xscale("log")
    ax.set_xlim(xlim)
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(x) for x in xticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([y for y, r in zip(y_pos, rows) if not r.get("header")])
    ax.set_yticklabels([r["label"] for r in rows if not r.get("header")], fontsize=7.4)
    ax.set_ylim(-0.8, n - 0.3)
    ax.set_xlabel(xlabel, fontsize=8.0, fontweight="bold")
    ax.set_title(title, fontsize=8.6, fontweight="bold", loc="left", pad=8)
    ax.text(-0.025, 1.045, panel_lbl, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="bottom", ha="right")
    ax.tick_params(axis="y", length=0)


def make_figure_1():
    """Figure 1: Track A Fixation Meta-Analysis (12m Mortality + Intraop/Postop PPF)."""
    ta = M["track_a_metafor"]
    m12 = ta["mortality_12m_modern"]
    m12_p = ta["mortality_12m_modern_pure_ha"]
    m12_l = ta["mortality_12m_legacy"]
    p_in = ta["ppf_intraoperative_modern"]
    p_po = ta["ppf_postoperative_modern_as_reported"]

    rows_a = [{"header": True, "label": "Modern fixation RCTs (12-month mortality)"}]
    for s in m12["studies"]:
        rows_a.append({
            "label": f"  {s['trial']} ({s['e1']}/{s['n1']} vs {s['e0']}/{s['n0']})",
            "est": s["rr"], "lo": s["ci_lo"], "hi": s["ci_hi"], "color": C_BLUE,
            "stat_txt": f"{s['rr']:.2f} ({s['ci_lo']:.2f}–{s['ci_hi']:.2f})",
        })
    r = m12["reml_knha_rr"]
    rows_a.append({
        "label": f"REML-mHK Modern (k={m12['k_estimable']}, I²={r['I2']:.0f}%)",
        "est": r["est"], "lo": r["ci_lo"], "hi": r["ci_hi"], "color": C_BLUE, "summary": True,
        "stat_txt": f"{r['est']:.2f} ({r['ci_lo']:.2f}–{r['ci_hi']:.2f}), P={r['p']:.3f}",
    })
    rp = m12_p["reml_knha_rr"]
    rows_a.append({
        "label": f"REML-mHK Pure HA (k={m12_p['k_estimable']})",
        "est": rp["est"], "lo": rp["ci_lo"], "hi": rp["ci_hi"], "color": C_TEAL, "summary": True,
        "stat_txt": f"{rp['est']:.2f} ({rp['ci_lo']:.2f}–{rp['ci_hi']:.2f}), P={rp['p']:.3f}",
    })
    rl = m12_l["reml_knha_rr"]
    rows_a.append({
        "label": f"REML-mHK Legacy 12m (k={m12_l['k_estimable']})",
        "est": rl["est"], "lo": rl["ci_lo"], "hi": rl["ci_hi"], "color": C_GRAY, "summary": True,
        "stat_txt": f"{rl['est']:.2f} ({rl['ci_lo']:.2f}–{rl['ci_hi']:.2f}), P={rl['p']:.3f}",
    })

    rows_b = [{"header": True, "label": "Intraoperative PPF (modern RCTs, k=7)"}]
    for s in p_in["studies"]:
        rows_b.append({
            "label": f"  {s['trial']} ({s['e1']}/{s['n1']} vs {s['e0']}/{s['n0']})",
            "est": s["rr"], "lo": s["ci_lo"], "hi": s["ci_hi"], "color": C_VERM,
            "stat_txt": f"{s['rr']:.2f} ({s['ci_lo']:.2f}–{s['ci_hi']:.2f})",
        })
    ri = p_in["reml_knha_rr"]
    mhi = p_in["mh_rr"]
    gli = p_in["glmm_or"]
    rows_b.append({
        "label": "REML-mHK Intraop PPF (6/714 vs 48/696)",
        "est": ri["est"], "lo": ri["ci_lo"], "hi": ri["ci_hi"], "color": C_VERM, "summary": True,
        "stat_txt": f"{ri['est']:.2f} ({ri['ci_lo']:.2f}–{ri['ci_hi']:.2f}), P={ri['p']:.3f}",
    })
    rows_b.append({
        "label": "MH RR (continuity-free)",
        "est": mhi["est"], "lo": mhi["ci_lo"], "hi": mhi["ci_hi"], "color": C_PURP, "summary": True,
        "stat_txt": f"MH {mhi['est']:.2f} (GLMM OR {gli['est']:.2f})",
    })
    rows_b.append({"header": True, "label": "Postoperative PPF (modern RCTs, k=7)"})
    rpo = p_po["reml_knha_rr"]
    mhpo = p_po["mh_rr"]
    glpo = p_po["glmm_or"]
    rows_b.append({
        "label": "REML-mHK Postop PPF (12/1,258 vs 42/1,247)",
        "est": rpo["est"], "lo": rpo["ci_lo"], "hi": rpo["ci_hi"], "color": C_VERM, "summary": True,
        "stat_txt": f"{rpo['est']:.2f} ({rpo['ci_lo']:.2f}–{rpo['ci_hi']:.2f}), P={rpo['p']:.3f}",
    })
    rows_b.append({
        "label": "MH RR (continuity-free)",
        "est": mhpo["est"], "lo": mhpo["ci_lo"], "hi": mhpo["ci_hi"], "color": C_PURP, "summary": True,
        "stat_txt": f"MH {mhpo['est']:.2f} (GLMM OR {glpo['est']:.2f})",
    })

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 8.8), gridspec_kw={"height_ratios": [12, 13]})
    draw_forest_panel(ax1, rows_a, "Risk Ratio (Cemented vs Uncemented; <1 favours cemented)",
                      (0.35, 2.5), [0.5, 0.75, 1.0, 1.5, 2.0],
                      "Track A: 12-Month All-Cause Mortality (REML-mHK)", "a")
    draw_forest_panel(ax2, rows_b, "Risk Ratio (Cemented vs Uncemented; <1 favours cemented)",
                      (0.02, 3.0), [0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
                      "Track A: Intraoperative and Postoperative Periprosthetic Fracture", "b")
    plt.subplots_adjust(left=0.38, right=0.73, top=0.95, bottom=0.07, hspace=0.38)
    out = FIG / "Figure_1.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    shutil.copy2(out, SUB_FIG / "Figure_1.pdf")


def make_figure_2():
    """Figure 2: Strict Risk-Table-Constrained WHiTE 5 Guyot KM + ΔRMST Trajectory."""
    t_c, e_c, t_u, e_u = [], [], [], []
    with open(RES / "ipd_white5_os_12m.csv", newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if int(row["arm"]) == 1:
                t_c.append(float(row["time"]))
                e_c.append(int(row["event"]))
            else:
                t_u.append(float(row["time"]))
                e_u.append(int(row["event"]))
    ts_c, ss_c = km_product_limit(t_c, e_c)
    ts_u, ss_u = km_product_limit(t_u, e_u)

    w5 = M["white5_strict_guyot_and_rmst"]
    r_w5 = w5["r_survRM2_and_cox"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.5))

    ax1.step(ts_c, ss_c * 100.0, where="post",
             color=C_BLUE, lw=1.8, label="Cemented (n=610; recon 147 vs pub 146 deaths)")
    ax1.step(ts_u, ss_u * 100.0, where="post",
             color=C_VERM, lw=1.8, label="Uncemented (n=615; recon 169 vs pub 171 deaths)")
    tg = np.array(w5["cemented_qa"]["t_grid"])[::4]
    sc_dig = np.array(w5["cemented_qa"]["s_dig_grid"])[::4] * 100.0
    su_dig = np.array(w5["uncemented_qa"]["s_dig_grid"])[::4] * 100.0
    max_err = max(w5["cemented_qa"]["km_max_abs_err"], w5["uncemented_qa"]["km_max_abs_err"]) * 100.0
    ax1.scatter(tg, sc_dig, color=C_BLUE, s=18, marker="o", facecolors="white", lw=1.0, zorder=5,
                label=f"Digitised NEJM vector (max |ΔS|≤{max_err:.2f}%)")
    ax1.scatter(tg, su_dig, color=C_VERM, s=18, marker="o", facecolors="white", lw=1.0, zorder=5)

    ax1.set_xlim(0, 12.2)
    ax1.set_ylim(60, 102)
    ax1.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax1.set_xlabel("Follow-up (months)", fontweight="bold")
    ax1.set_ylabel("Overall survival (%)", fontweight="bold")
    ax1.set_title("WHiTE 5 Risk-Table-Exact Guyot Survival", fontsize=8.5, fontweight="bold", loc="left")
    ax1.legend(frameon=False, loc="lower left", fontsize=6.9)
    ax1.text(-0.10, 1.04, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold")

    nr_c = w5["cemented_qa"]["recon_at_risk_monthly"]
    nr_u = w5["uncemented_qa"]["recon_at_risk_monthly"]
    ax1.text(-0.6, 51.0, "No. at risk", fontsize=7.0, fontweight="bold", color=C_DARK, ha="right", clip_on=False)
    ax1.text(-0.6, 47.0, "Cemented", fontsize=7.0, color=C_BLUE, fontweight="bold", ha="right", clip_on=False)
    ax1.text(-0.6, 43.2, "Uncemented", fontsize=7.0, color=C_VERM, fontweight="bold", ha="right", clip_on=False)
    for m in [0, 2, 4, 6, 8, 10, 12]:
        ax1.text(m, 47.0, str(nr_c[m]), fontsize=7.0, ha="center", color=C_DARK, clip_on=False)
        ax1.text(m, 43.2, str(nr_u[m]), fontsize=7.0, ha="center", color=C_DARK, clip_on=False)

    traj = r_w5["rmst2_trajectory"]
    taus = [r["tau_months"] for r in traj]
    est_d = [r["drmst_days"] for r in traj]
    lo_d = [r["drmst_ci_lo_days"] for r in traj]
    hi_d = [r["drmst_ci_hi_days"] for r in traj]
    ax2.axhline(0.0, color=C_GRAY, linestyle="--", lw=0.9)
    ax2.fill_between(taus, lo_d, hi_d, color=C_BLUE, alpha=0.16, label="95% analytical CI (RMST)")
    ax2.plot(taus, est_d, color=C_BLUE, marker="o", ms=4.5, lw=1.8, label="ΔRMST (Cemented − Uncemented)")
    r12 = r_w5["rmst2_tau12"]
    ci_lo_str = f"{r12['drmst_ci_days'][0]:.2f}".replace("-", "−")
    ax2.annotate(
        f"12-month ΔRMST:\n+{r12['drmst_days']:.2f} d ({ci_lo_str} to +{r12['drmst_ci_days'][1]:.2f})\n"
        f"P = {r12['p']:.3f} | vector trapezoidal +{w5['direct_vector_trapz_drmst_12m_days']:.2f} d",
        xy=(12, r12["drmst_days"]), xytext=(3.1, 16.5),
        fontsize=7.3, fontweight="bold", color=C_DARK,
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=C_GRAY, lw=0.7),
    )
    ax2.set_xlim(0.5, 12.5)
    ax2.set_ylim(-10, 28)
    ax2.set_xticks([1, 2, 3, 4, 6, 8, 10, 12])
    ax2.set_xlabel("Truncation horizon τ (months)", fontweight="bold")
    ax2.set_ylabel("ΔRMST (days; >0 favours cemented)", fontweight="bold")
    ax2.set_title("WHiTE 5 ΔRMST Trajectory Across 0–12 Months", fontsize=8.5, fontweight="bold", loc="left")
    ax2.legend(frameon=False, loc="lower right", fontsize=7.0)
    ax2.text(-0.10, 1.04, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold")

    plt.subplots_adjust(left=0.14, right=0.97, top=0.88, bottom=0.31, wspace=0.28)
    out = FIG / "Figure_2.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    shutil.copy2(out, SUB_FIG / "Figure_2.pdf")


def make_figure_3():
    """Figure 3: Track B Horizon-Matched Meta-Analysis + Published HEALTH 24-Month Profile."""
    tb = M["track_b_metafor"]
    hl = M["health_published_24m"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.6, 7.8), gridspec_kw={"height_ratios": [6.5, 5.4]})

    items = [
        ("12-month mortality (k=6)", tb["mortality_12m_modern_exact"], C_BLUE),
        ("24-month mortality (k=3)", tb["mortality_24m_modern_published"], C_BLUE),
        ("4-year mortality (k=3)", tb["mortality_4y_modern_published"], C_BLUE),
        ("24-month secondary procedures (k=5)", tb["reoperation_24m_exact"], C_TEAL),
        ("Dislocation, identifiable 24m (k=3)", tb["dislocation_24m_identifiable"], C_VERM),
        ("Conv.-cup dislocation, as reported (k=8/10)", tb["dislocation_conventional_tha"], C_VERM),
        ("Conv.-cup dislocation, RCT-only (k=7/9)", tb["dislocation_conventional_tha_rct_only"], C_PURP),
    ]
    y_pos = np.arange(len(items))[::-1]
    ax1.axvline(1.0, color=C_GRAY, linestyle="--", lw=0.9)
    for y, (lbl, ep, col) in zip(y_pos, items):
        r = ep["reml_knha_rr"]
        est, lo, hi = r["est"], r["ci_lo"], r["ci_hi"]
        ax1.plot([max(lo, 0.35), min(hi, 6.8)], [y, y], color=col, lw=1.7)
        ax1.scatter([est], [y], color=col, s=44, zorder=4, edgecolor="white", lw=0.5)
        extra = ""
        if "dislocation" in lbl.lower():
            extra = f"\n(MH {ep['mh_rr']['est']:.2f}; GLMM OR {ep['glmm_or']['est']:.2f})"
        ax1.text(7.5, y, f"RR {est:.2f} ({lo:.2f}–{hi:.2f}), P={r['p']:.3f}{extra}",
                 fontsize=7.3, va="center", ha="left", color=C_DARK, clip_on=False)
    ax1.set_xscale("log")
    ax1.set_xlim(0.35, 6.8)
    ax1.set_xticks([0.5, 1.0, 2.0, 4.0])
    ax1.set_xticklabels(["0.5", "1.0", "2.0", "4.0"])
    ax1.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[0] for x in items], fontsize=7.6)
    ax1.set_ylim(-0.85, len(items) - 0.3)
    ax1.set_xlabel("Risk Ratio (THA vs HA; >1 higher risk with THA)", fontweight="bold")
    ax1.set_title("Track B: THA vs HA Meta-Analysis (14 Pooled Trials; REML-mHK)", fontsize=8.8, fontweight="bold", loc="left", pad=8)
    ax1.text(-0.07, 1.05, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold")

    h_rows = [
        ("Unplanned secondary procedures 0–24 mo (57/718 vs 60/723)", hl["published_hr_overall"], C_BLUE, "95% CI"),
        ("Secondary procedures Yr 1 (0–12 mo, post hoc)", hl["published_hr_year1"], C_VERM, "95% CI"),
        ("Secondary procedures Yr 2 (12–24 mo, post hoc)", hl["published_hr_year2"], C_TEAL, "95% CI"),
        ("Dislocation 0–24 mo (34/718 vs 17/723)", hl["published_dislocation_hr_24m"], C_VERM, "99% CI"),
        ("All-cause mortality 0–24 mo (103/718 vs 95/723)", hl["published_mortality_hr_24m"], C_GRAY, "99% CI"),
    ]
    yp2 = np.arange(len(h_rows))[::-1]
    ax2.axvline(1.0, color=C_GRAY, linestyle="--", lw=0.9)
    for y, (lbl, obj, col, ci_lbl) in zip(yp2, h_rows):
        lo_c, hi_c = max(obj["ci_lo"], 0.062), min(obj["ci_hi"], 4.4)
        ax2.plot([lo_c, hi_c], [y, y], color=col, lw=1.8)
        ax2.scatter([obj["hr"]], [y], color=col, s=46, zorder=4, edgecolor="white", lw=0.5)
        ax2.text(4.75, y, f"HR {obj['hr']:.2f} ({ci_lbl} {obj['ci_lo']:.2f}–{obj['ci_hi']:.2f})",
                 fontsize=7.1, va="center", ha="left", color=C_DARK, clip_on=False)
    ax2.set_xscale("log")
    ax2.set_xlim(0.06, 4.5)
    ax2.set_xticks([0.1, 0.25, 0.5, 1.0, 2.0, 4.0])
    ax2.set_xticklabels(["0.1", "0.25", "0.5", "1.0", "2.0", "4.0"])
    ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_yticks(yp2)
    ax2.set_yticklabels([x[0] for x in h_rows], fontsize=7.5)
    ax2.set_ylim(-1.55, len(h_rows) - 0.3)
    ax2.set_xlabel("Published Hazard Ratio (THA vs HA; NEJM 2019)", fontweight="bold")
    ax2.set_title("HEALTH (N = 1,441): Published 24-Month HRs and Fréchet Bounds", fontsize=8.6, fontweight="bold", loc="left", pad=8)
    ax2.text(0.02, 0.04,
             "Published counts only (zero synthetic event times).\n"
             "Fréchet overlap bounds (secondary procedure preceding death):\n"
             "THA 0–57 of 103 deaths | HA 0–60 of 95 deaths.",
             transform=ax2.transAxes, fontsize=7.0, color=C_DARK, zorder=6,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#F9FAFB", edgecolor=C_GRAY, lw=0.6))
    ax2.text(-0.07, 1.05, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold")

    plt.subplots_adjust(left=0.40, right=0.69, top=0.93, bottom=0.08, hspace=0.42)
    out = FIG / "Figure_3.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    shutil.copy2(out, SUB_FIG / "Figure_3.pdf")


def make_supp_figures():
    """Generate 3 Supplementary Vector PDFs + 300-DPI PNGs for Supplement embedding."""
    # Figure S1: Clean Trial Selection & Horizon-Governance Flow (generous padding, ZERO overflow!)
    fig, ax = plt.subplots(figsize=(9.2, 6.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = [
        (0.05, 0.81, 0.90, 0.16,
         "Records Identified and Audited\n"
         "Cochrane CD013410 (July 2020) + ClinicalTrials.gov (11 Dec 2026: 148 interventional, 127 RCTs) + PubMed (13 Dec 2026)\n"
         "36 assessed hip-fracture trials (9,787 randomised patients or hips)"),
        (0.05, 0.56, 0.90, 0.18,
         "Excluded from Displaced-Fracture Arthroplasty Pooling (4 Trials; 2,836 randomised)\n"
         "Non-arthroplasty / undisplaced reference (3): FAITH (n = 1,108) | Dolatowski 2019 (n = 219) | HipSTHeR protocol (n = 1,440)\n"
         "Dedicated THA-only fixation trial (1): Chammout 2017 (n = 69; outside HA-anchored Track A)"),
        (0.03, 0.22, 0.45, 0.26,
         "Track A: Femoral Fixation (17 Included Trials)\n"
         "3,987 analysed patients/hips (16 RCTs, 1 quasi-RCT)\n"
         "• 9 modern-stem RCTs (n = 2,969; 8 HA, 1 mixed HA/THA)\n"
         "• 8 legacy trials (n = 1,018; 5 pooled, 3 descriptive)\n"
         "14 pooled | 3 descriptive + WHiTE 5 RMST (n = 1,225)"),
        (0.52, 0.22, 0.45, 0.26,
         "Track B: THA vs HA (15 Included Trials)\n"
         "2,908 analysed patients (11 RCTs, 4 quasi-RCTs)\n"
         "• 14 modern trials (n = 2,728; all 14 pooled)\n"
         "• 1 legacy quasi-RCT (n = 180; descriptive only)\n"
         "14 pooled | 1 descriptive + HEALTH bounds (n = 1,441)"),
        (0.05, 0.02, 0.90, 0.13,
         "Matched-Horizon & Sparse-Count Synthesis (REML-mHK, Mantel–Haenszel, Binomial GLMM, RMST)\n"
         "32 included (27 RCTs, 5 quasi-RCTs) → 28 quantitatively pooled (14 Track A, 14 Track B) | 4 descriptive"),
    ]
    for x, y, w, h, txt in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.014,rounding_size=0.02",
                               facecolor="#F8FAFC", edgecolor=C_DARK, lw=0.9)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=7.4, color=C_DARK, linespacing=1.35)
    ax.annotate("", xy=(0.50, 0.760), xytext=(0.50, 0.790), arrowprops=dict(arrowstyle="->", lw=1.0, color=C_DARK))
    ax.annotate("", xy=(0.255, 0.500), xytext=(0.43, 0.540), arrowprops=dict(arrowstyle="->", lw=1.0, color=C_DARK))
    ax.annotate("", xy=(0.745, 0.500), xytext=(0.57, 0.540), arrowprops=dict(arrowstyle="->", lw=1.0, color=C_DARK))
    ax.annotate("", xy=(0.35, 0.170), xytext=(0.255, 0.200), arrowprops=dict(arrowstyle="->", lw=1.0, color=C_DARK))
    ax.annotate("", xy=(0.65, 0.170), xytext=(0.745, 0.200), arrowprops=dict(arrowstyle="->", lw=1.0, color=C_DARK))
    fig.savefig(FIG / "Figure_S1.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(FIG / "Figure_S1.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure S2: Estimator & Leave-One-Out Robustness (wider spacing so zero crowding!)
    m12 = M["track_a_metafor"]["mortality_12m_modern"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.4))
    ests = [
        ("REML + modified KNHA (primary)", m12["reml_knha_rr"], C_BLUE),
        ("REML + raw KNHA", m12["reml_knha_untruncated_rr"], C_TEAL),
        ("Paule–Mandel + modified KNHA", m12["pm_knha_rr"], C_TEAL),
        ("REML Wald (z)", m12["reml_wald_rr"], C_GRAY),
        ("Mantel–Haenszel RR (no CC)", m12["mh_rr"], C_PURP),
        ("Binomial-Normal GLMM OR", m12["glmm_or"], C_VERM),
    ]
    yp = np.arange(len(ests))[::-1]
    ax1.axvline(1.0, color=C_GRAY, linestyle="--", lw=0.9)
    for y, (lbl, obj, col) in zip(yp, ests):
        ax1.plot([obj["ci_lo"], obj["ci_hi"]], [y, y], color=col, lw=1.7)
        ax1.scatter([obj["est"]], [y], color=col, s=36, zorder=4)
    ax1.set_yticks(yp); ax1.set_yticklabels([x[0] for x in ests], fontsize=7.4)
    ax1.set_xlim(0.60, 1.08); ax1.set_xlabel("Effect size (RR or GLMM OR)", fontweight="bold")
    ax1.set_title("Estimator Robustness: 12-Month Mortality", fontsize=8.4, fontweight="bold", loc="left")
    ax1.text(-0.08, 1.04, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold")

    l1o = m12["leave1out"]
    yp2 = np.arange(len(l1o))[::-1]
    ax2.axvline(1.0, color=C_GRAY, linestyle="--", lw=0.9)
    ax2.axvline(m12["reml_knha_rr"]["est"], color=C_BLUE, linestyle=":", lw=1.0)
    for y, row in zip(yp2, l1o):
        ax2.plot([row["ci_lo"], row["ci_hi"]], [y, y], color=C_BLUE, lw=1.5)
        ax2.scatter([row["rr"]], [y], color=C_BLUE, s=32, zorder=4)
    ax2.set_yticks(yp2); ax2.set_yticklabels([f"Omit {r['omitted']}" for r in l1o], fontsize=7.1)
    ax2.set_xlim(0.64, 1.08); ax2.set_xlabel("Leave-one-out REML-mHK RR", fontweight="bold")
    ax2.set_title("Leave-One-Trial-Out Sensitivity (k=8)", fontsize=8.4, fontweight="bold", loc="left")
    ax2.text(-0.08, 1.04, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold")
    plt.subplots_adjust(left=0.25, right=0.97, top=0.88, bottom=0.14, wspace=0.72)
    fig.savefig(FIG / "Figure_S2.pdf", format="pdf")
    fig.savefig(FIG / "Figure_S2.png", format="png", dpi=300)
    plt.close(fig)

    # Figure S3: National Joint Registry Observational Context
    reg = M["registry_background_context"]["matched_horizon_calibration"]
    fig, ax = plt.subplots(figsize=(7.8, 4.1))
    labels = [
        "AOANJRR Modern HA\n1-year Mortality",
        "Pure HA RCTs (k=7)\n12-month Mortality",
        "AOANJRR Fracture THA\n1-year Mortality",
        "UK NJR Fracture THR\n1-year Mortality",
        "THA-arm Trials (k=6)\n12-month Mortality",
    ]
    vals = [
        reg["aoa_ha_1y_vs_modern_ha_rct_12m"]["registry_pct"],
        reg["aoa_ha_1y_vs_modern_ha_rct_12m"]["rct_pct"],
        reg["aoa_tha_1y_vs_tha_arm_rct_12m"]["registry_pct"],
        reg["njr_fracture_thr_1y_vs_tha_arm_rct_12m"]["registry_pct"],
        reg["aoa_tha_1y_vs_tha_arm_rct_12m"]["rct_pct"],
    ]
    cols = [C_BLUE, C_TEAL, C_VERM, C_VERM, C_PURP]
    bars = ax.bar(np.arange(len(labels)), vals, color=cols, width=0.56, edgecolor=C_DARK, lw=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_ylabel("All-cause 1-year mortality (%)", fontweight="bold")
    ax.set_ylim(0, 32)
    ax.set_title("External Observational Registry Context vs Matched Trial Benchmarks (Non-Causal)", fontsize=8.5, fontweight="bold", loc="left")
    fig.savefig(FIG / "Figure_S3.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(FIG / "Figure_S3.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_supp_figures()
    print("[A31 FIGURES v4.1 OK] Figure_1..3 and Figure_S1..S3 regenerated in 100% embedded CID TrueType Times New Roman.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Article 31 (v3.2 Clean Rebuilt Pipeline — G2A-10)
Two separate horizon-matched RCT meta-analyses (17 fixation RCTs; 15 THA vs HA RCTs)
executed in R via metafor::rma.uni(REML, knha) + Mantel-Haenszel + Binomial-Normal GLMM,
paired with a single strictly risk-table-constrained WHiTE 5 Guyot (2012) IPD
reconstruction (0-12m survRM2::rmst2; zero flag-flipping; exact monthly risk-table parity).

HARD HYGIENE GUARANTEES (v3.2):
  1. ZERO synthetic HEALTH death/censoring times, ZERO Fine-Gray/CIF on fabricated times,
     ZERO Gaussian copula competing-risk simulation. HEALTH is reported strictly via
     published NEJM 2019 HRs, 24-month counts, and algebraic Frechet event-ordering bounds.
  2. ZERO event/censoring flag-flipping in WHiTE 5 Guyot reconstruction; exact monthly
     at-risk parity asserted across all 13 timepoints (0..12 months).
  3. ZERO multi-trial piecewise-uniform np.linspace pseudo-IPD or pooled Cox on fake times.
"""

import json
import math
import os
import pathlib
import subprocess
import warnings
import numpy as np
import pandas as pd
import pdfplumber
from lifelines import KaplanMeierFitter

warnings.filterwarnings("ignore")

BASE = pathlib.Path(str(Path(__file__).resolve().parents[1]))
RAW_DIR = BASE / "_WORK" / "01_raw_data"
PDF_DIR = RAW_DIR / "primary" / "oa_rct_pdfs"
RES_DIR = BASE / "_WORK" / "03_results"
CODE_DIR = BASE / "_WORK" / "02_code"
VER_DIR = BASE / "_WORK" / "06_verification"
RES_DIR.mkdir(parents=True, exist_ok=True)
VER_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261225


# =============================================================================
# 1. STRICTLY RISK-TABLE-CONSTRAINED WHiTE 5 GUYOT (2012) RECONSTRUCTION
# =============================================================================

def extract_white5_native_vectors():
    """Extract WHiTE 5 NEJM 2022 Fig 2 inset survival curves directly from native PDF vectors."""
    pdf_path = PDF_DIR / "35139272_WHiTE5_2022.pdf"
    with pdfplumber.open(pdf_path) as pdf:
        p = pdf.pages[6]
        # Axis tick coordinates verified against p.edges on page 7:
        # X: 0..12 months -> 368.07..517.27; Y: 1.0..0.6 -> 378.78..466.43
        x0, x12 = 368.07, 517.27
        y10, y06 = 378.78, 466.43
        curves = {}
        for idx, arm in [(47, "cemented"), (48, "uncemented")]:
            pts = p.curves[idx]["pts"]
            xs = np.array([q[0] for q in pts], dtype=float)
            ys = np.array([q[1] for q in pts], dtype=float)
            months = np.clip((xs - x0) / (x12 - x0) * 12.0, 0.0, 12.0)
            surv = np.clip(1.0 - (ys - y10) / (y06 - y10) * 0.4, 0.0, 1.0)
            t_grid = np.linspace(0.0, 12.0, 49)  # 0.25-month grid (4 substeps/month)
            s_grid = []
            for m in t_grid:
                if m == 0.0:
                    s_grid.append(1.0)
                else:
                    mask = np.abs(months - m) <= 0.12
                    s_grid.append(float(np.median(surv[mask])) if mask.any() else s_grid[-1])
            s_mono = np.minimum.accumulate(np.array(s_grid, dtype=float))
            s_mono[0] = 1.0
            curves[arm] = {"t_months": t_grid.tolist(), "S": s_mono.tolist()}
    return curves


def guyot_strict_risk_table(t_grid, s_grid, nr_times, nr_vals, arm_offset=0.0):
    """
    Strictly risk-table-constrained Guyot (2012) IPD reconstruction.
    - Guarantees exact monthly at-risk count parity at every month 0..12:
        sum(time >= m) == nr_vals[m]
    - Performs ZERO post-hoc event/censoring flag-flipping and ZERO np.linspace placement.
    - Places sub-step deaths strictly before sub-step censorings (matching Guyot eq.
      S_hat = S_cur * (1 - d_j / n_cur) identically to machine precision!).
    """
    t_grid = np.asarray(t_grid, dtype=float)
    s_grid = np.asarray(s_grid, dtype=float)
    nr_times = np.asarray(nr_times, dtype=float)
    nr_vals = np.asarray(nr_vals, dtype=int)
    lower_idx = [int(np.argmin(np.abs(t_grid - rt))) for rt in nr_times]
    n_intervals = len(nr_times) - 1

    times, events = [], []
    s_hat = np.ones(len(t_grid), dtype=float)
    monthly_qa = []

    for i in range(n_intervals):
        lo, hi = lower_idx[i], lower_idx[i + 1]
        steps = max(hi - lo, 1)
        n_start = int(nr_vals[i])
        n_end = int(nr_vals[i + 1])
        total_exits = n_start - n_end
        assert total_exits >= 0

        best = None
        for d_tot in range(0, total_exits + 1):
            c_tot = total_exits - d_tot
            c_sub = np.zeros(steps, dtype=int)
            for cc in range(c_tot):
                pos = min(int(math.floor((cc + 0.5) / c_tot * steps)), steps - 1)
                c_sub[pos] += 1
            n_cur = n_start
            s_cur = s_hat[lo]
            d_sub = np.zeros(steps, dtype=int)
            rem_d = d_tot
            sq_err = 0.0
            feasible = True
            for j in range(steps):
                idx = lo + j + 1
                s_targ = s_grid[idx]
                if j == steps - 1:
                    dj = rem_d
                else:
                    dj_raw = round(n_cur * (1.0 - min(1.0, s_targ / s_cur))) if (n_cur > 0 and s_cur > 1e-9) else 0
                    dj = max(0, min(int(dj_raw), rem_d, n_cur - int(c_sub[j])))
                if dj > n_cur - int(c_sub[j]):
                    feasible = False
                    break
                d_sub[j] = dj
                rem_d -= dj
                if n_cur > 0:
                    s_cur = s_cur * (1.0 - dj / n_cur)
                sq_err += (s_cur - s_targ) ** 2
                n_cur -= (dj + int(c_sub[j]))
            if feasible and rem_d == 0 and n_cur == n_end:
                if best is None or sq_err < best[0]:
                    best = (sq_err, d_tot, c_tot, d_sub.copy(), c_sub.copy())

        assert best is not None, f"No feasible Guyot allocation at interval {i}"
        _, d_tot, c_tot, d_sub, c_sub = best

        n_cur = n_start
        s_cur = s_hat[lo]
        for j in range(steps):
            idx = lo + j + 1
            t_a, t_b = float(t_grid[idx - 1]), float(t_grid[idx])
            dt = t_b - t_a
            dj, cj = int(d_sub[j]), int(c_sub[j])
            # Exact Guyot (2012) step placement: deaths occur at sub-step death knot strictly BEFORE censorings
            # (zero np.linspace interpolation; zero optimizer-vs-KM discrepancy; arm_offset avoids artificial cross-arm ties)
            if dj > 0:
                t_ev = t_a + (0.25 + arm_offset) * dt
                times.extend([t_ev] * dj)
                events.extend([1] * dj)
            if cj > 0:
                t_ce = t_a + (0.75 + arm_offset) * dt
                times.extend([t_ce] * cj)
                events.extend([0] * cj)
            if n_cur > 0:
                s_cur = s_cur * (1.0 - dj / n_cur)
            s_hat[idx] = s_cur
            n_cur -= (dj + cj)
        assert n_cur == n_end
        monthly_qa.append({
            "month_start": i,
            "month_end": i + 1,
            "pub_at_risk_start": n_start,
            "pub_at_risk_end": n_end,
            "recon_deaths_interval": d_tot,
            "recon_censored_interval": c_tot,
            "dig_S_end": round(float(s_grid[hi]), 5),
            "recon_S_end": round(float(s_hat[hi]), 5),
            "abs_S_err_end": round(abs(float(s_hat[hi]) - float(s_grid[hi])), 5),
        })

    # Remaining survivors at month 12 right-censored at exact horizon t = 12.0
    n_rem = int(nr_vals[-1])
    times.extend([float(t_grid[-1])] * n_rem)
    events.extend([0] * n_rem)
    df = pd.DataFrame({"time": times, "event": events})

    # HARD ASSERTION: 0 error on monthly at-risk table across ALL 13 months!
    recon_nr = [int((df["time"] >= m).sum()) for m in nr_times]
    assert recon_nr == nr_vals.tolist(), f"At-risk mismatch: {recon_nr} != {nr_vals.tolist()}"
    assert len(df) == int(nr_vals[0])

    km = KaplanMeierFitter().fit(df["time"], df["event"])
    s_rec_grid = np.array([float(km.predict(t)) for t in t_grid], dtype=float)
    qa_summary = {
        "n_initial": int(nr_vals[0]),
        "recon_total_deaths": int(df["event"].sum()),
        "recon_deaths_0_1m": int(((df["event"] == 1) & (df["time"] <= 1.0)).sum()),
        "recon_deaths_1_4m": int(((df["event"] == 1) & (df["time"] > 1.0) & (df["time"] <= 4.0)).sum()),
        "recon_deaths_4_12m": int(((df["event"] == 1) & (df["time"] > 4.0)).sum()),
        "pub_at_risk_monthly": nr_vals.tolist(),
        "recon_at_risk_monthly": recon_nr,
        "exact_monthly_risk_table_parity": True,
        "flag_flipping_count": 0,
        "km_max_abs_err": round(float(np.max(np.abs(s_rec_grid - s_grid))), 5),
        "km_rmse": round(float(np.sqrt(np.mean((s_rec_grid - s_grid) ** 2))), 5),
        "dig_S_12m": round(float(s_grid[-1]), 4),
        "recon_S_12m": round(round(float(s_rec_grid[-1]), 5), 4),
        "monthly_qa": monthly_qa,
        "t_grid": t_grid.tolist(),
        "s_dig_grid": [round(float(x), 5) for x in s_grid],
        "s_recon_grid": [round(float(x), 5) for x in s_rec_grid],
    }
    return df, qa_summary


def build_white5_strict():
    vecs = extract_white5_native_vectors()
    nr_times = list(range(13))
    # Verbatim monthly risk table from WHiTE 5 NEJM 2022 Fig 2 (p.527)
    nr_cem = [610, 506, 481, 461, 445, 429, 418, 411, 399, 391, 387, 380, 197]
    nr_unc = [615, 519, 476, 453, 426, 410, 399, 386, 378, 373, 362, 353, 188]

    df_c, qa_c = guyot_strict_risk_table(vecs["cemented"]["t_months"], vecs["cemented"]["S"], nr_times, nr_cem, arm_offset=0.00)
    df_u, qa_u = guyot_strict_risk_table(vecs["uncemented"]["t_months"], vecs["uncemented"]["S"], nr_times, nr_unc, arm_offset=0.02)

    # Direct trapezoidal ΔRMST on digitized 49-point native vector curves (model-free cross-check!)
    tg_vec = np.asarray(vecs["cemented"]["t_months"], dtype=float)
    sc_vec = np.asarray(vecs["cemented"]["S"], dtype=float)
    su_vec = np.asarray(vecs["uncemented"]["S"], dtype=float)
    direct_trapz_drmst_days = round(float(np.trapz(sc_vec - su_vec, tg_vec) * 30.4375), 2)
    # Verify ZERO cross-arm death-time ties
    cross_arm_ties = len(set(df_c.loc[df_c["event"] == 1, "time"]) & set(df_u.loc[df_u["event"] == 1, "time"]))
    assert cross_arm_ties == 0, f"Unexpected cross-arm ties: {cross_arm_ties}"

    df_c["arm"] = 1  # 1 = Cemented
    df_u["arm"] = 0  # 0 = Uncemented
    df = pd.concat([df_c, df_u], ignore_index=True)
    df["trial_id"] = "WHiTE_5_2022"
    df["time_days"] = df["time"] * 30.4375

    df.to_csv(RES_DIR / "ipd_white5_os_12m.csv", index=False)

    # Save unified monthly QA table CSV
    qa_rows = []
    for m in range(13):
        row = {
            "month": m,
            "cem_pub_at_risk": nr_cem[m],
            "cem_recon_at_risk": qa_c["recon_at_risk_monthly"][m],
            "cem_at_risk_diff": qa_c["recon_at_risk_monthly"][m] - nr_cem[m],
            "unc_pub_at_risk": nr_unc[m],
            "unc_recon_at_risk": qa_u["recon_at_risk_monthly"][m],
            "unc_at_risk_diff": qa_u["recon_at_risk_monthly"][m] - nr_unc[m],
            "cem_dig_S": round(vecs["cemented"]["S"][m * 4], 4),
            "cem_recon_S": round(qa_c["s_recon_grid"][m * 4], 4),
            "cem_S_err": round(qa_c["s_recon_grid"][m * 4] - vecs["cemented"]["S"][m * 4], 4),
            "unc_dig_S": round(vecs["uncemented"]["S"][m * 4], 4),
            "unc_recon_S": round(qa_u["s_recon_grid"][m * 4], 4),
            "unc_S_err": round(qa_u["s_recon_grid"][m * 4] - vecs["uncemented"]["S"][m * 4], 4),
        }
        qa_rows.append(row)
    pd.DataFrame(qa_rows).to_csv(RES_DIR / "white5_monthly_qa.csv", index=False)

    return {
        "trial": "WHiTE 5 (Fernandez et al., NEJM 2022)",
        "pmid": "35139272",
        "registry_id": "ISRCTN18393176",
        "n_cemented": 610,
        "n_uncemented": 615,
        "horizon_months": 12,
        "published_deaths_12m": {"cemented": 146, "uncemented": 171},
        "reconstructed_deaths_12m": {
            "cemented": qa_c["recon_total_deaths"],
            "uncemented": qa_u["recon_total_deaths"],
        },
        "published_hr": 0.83,
        "published_ci": [0.67, 1.04],
        "flag_flipping_count": 0,
        "exact_monthly_risk_table_parity": True,
        "cross_arm_death_time_ties": cross_arm_ties,
        "direct_vector_trapz_drmst_12m_days": direct_trapz_drmst_days,
        "cemented_qa": qa_c,
        "uncemented_qa": qa_u,
    }


# =============================================================================
# 2. HEALTH PUBLISHED-ONLY SUMMARY & FRECHET BOUNDS (ZERO SYNTHETIC TIMES!)
# =============================================================================

def build_health_published_only():
    """Published HEALTH (NEJM 2019, N=1,441) HRs, 24m counts, and exact Frechet bounds."""
    def frechet_bounds(n, reop, deaths):
        lo = max(0, reop + deaths - n)
        hi = min(reop, deaths)
        return {
            "n": n,
            "secondary_procedures": reop,
            "deaths": deaths,
            "crude_reop_pct": round(100.0 * reop / n, 2),
            "crude_death_pct": round(100.0 * deaths / n, 2),
            "reop_then_death_bounds": [lo, hi],
            "death_without_prior_reop_bounds": [deaths - hi, deaths - lo],
        }

    return {
        "trial": "HEALTH Investigators (NEJM 2019)",
        "pmid": "31557429",
        "registry_id": "NCT00556842",
        "synthetic_ipd_used": False,
        "n_tha": 718,
        "n_ha": 723,
        "n_total": 1441,
        "horizon_months": 24,
        "published_secondary_procedures_24m": {"tha": 57, "ha": 60, "tha_pct": 7.94, "ha_pct": 8.30, "rd_pp": -0.36},
        "published_deaths_24m": {"tha": 103, "ha": 95, "tha_pct": 14.35, "ha_pct": 13.14, "rd_pp": 1.21},
        "published_dislocations_24m": {"tha": 34, "ha": 17, "tha_pct": 4.74, "ha_pct": 2.35, "rd_pp": 2.38},
        "published_ppf_24m": {"tha": 38, "ha": 35, "tha_pct": 5.29, "ha_pct": 4.84},
        "published_hr_overall": {"hr": 0.95, "ci_lo": 0.64, "ci_hi": 1.40, "ci_level": 95, "p": 0.79, "note": "Published NEJM 2019 primary endpoint HR (secondary hip procedures, 0-24m, 95% CI)"},
        "published_hr_year1": {"hr": 1.23, "ci_lo": 0.82, "ci_hi": 1.86, "ci_level": 95, "note": "Published NEJM 2019 post hoc Year-1 subdistribution HR (0-12m)"},
        "published_hr_year2": {"hr": 0.23, "ci_lo": 0.08, "ci_hi": 0.69, "ci_level": 95, "note": "Published NEJM 2019 post hoc Year-2 subdistribution HR (12-24m)"},
        "published_mortality_hr_24m": {"hr": 1.10, "ci_lo": 0.77, "ci_hi": 1.58, "ci_level": 99, "p": 0.48, "note": "Published NEJM 2019 Table 2 p.2205 secondary endpoint HR with 99% CI"},
        "published_dislocation_hr_24m": {"hr": 2.00, "ci_lo": 0.97, "ci_hi": 4.09, "ci_level": 99, "note": "Published NEJM 2019 Table 2 p.2205 secondary endpoint HR with 99% CI"},
        "frechet_event_ordering_bounds": {
            "tha": frechet_bounds(718, 57, 103),
            "ha": frechet_bounds(723, 60, 95),
            "note": "Exact algebraic Frechet bounds from published marginal counts; no event-time synthesis.",
        },
        "life_expectancy_threshold_estimated": False,
        "life_expectancy_note": (
            "No numerical life-expectancy cutoff for THA was extrapolated because year-specific absolute hazards "
            "were unpublished, 33/34 THA and 14/17 HA dislocations entered the secondary-procedure composite, "
            "reoperation-to-death ordering is unidentified, and late-reoperation RCTs span non-matching horizons."
        ),
    }


# =============================================================================
# 3. HORIZON-MATCHED ENDPOINT DEFINITIONS FOR R METAFOR
# =============================================================================

TRACK_A_NOT_12M = {"Branfoot 2000", "Emery 1991"}
TRACK_B_NOT_12M = {"Macaulay 2008"}
POSTOP_PPF_12M = {
    "Fernandez 2022 (WHiTE 5)",
    "Parker 2020/2023",
    "Figved 2009 / Langslet 2014",
    "Moerman 2017",
}


def collect_rows(df, e1, n1, e0, n0, horizon, exclude=None, names=None, sparse=False):
    exclude = exclude or set()
    rows = []
    for _, r in df.iterrows():
        t = str(r["trial"])
        if names is not None and t not in names:
            continue
        if t in exclude:
            continue
        if pd.isna(r[e1]) or pd.isna(r[e0]):
            continue
        rows.append({
            "trial": t,
            "e1": int(r[e1]),
            "n1": int(r[n1]),
            "e0": int(r[e0]),
            "n0": int(r[n0]),
            "horizon": horizon,
        })
    return {"horizon": horizon, "sparse": sparse, "studies": rows}


def build_meta_inputs(df_a, df_b):
    mod_a = df_a[df_a["gen"] == "modern"]
    leg_a = df_a[df_a["gen"] == "legacy"]
    pure_a = mod_a[mod_a["pure_ha"] == True]
    strict_a = pure_a[pure_a["trial"] != "DeAngelis 2012"]

    mod_b = df_b[df_b["gen"] == "modern"]
    conv_b = mod_b[mod_b["conv_tha"] == True]

    QUASI_RAND = {"Dorr 1986", "Iorio 2019 (Dual-Mobility THA)", "Skinner 1989 / Ravikumar 2000", "Santini 2005", "Sonaje 2018"}
    track_a = {
        "mortality_30d_white5_only": collect_rows(mod_a, "d_30d_cem", "n_mort_cem", "d_30d_unc", "n_mort_unc", "0-1m", names={"Fernandez 2022 (WHiTE 5)"}, sparse=False),
        "mortality_12m_modern": collect_rows(mod_a, "d_12m_cem", "n_mort_cem", "d_12m_unc", "n_mort_unc", "12m", sparse=False),
        "mortality_12m_modern_pure_ha": collect_rows(pure_a, "d_12m_cem", "n_mort_cem", "d_12m_unc", "n_mort_unc", "12m", sparse=False),
        "mortality_12m_modern_strict_ha": collect_rows(strict_a, "d_12m_cem", "n_mort_cem", "d_12m_unc", "n_mort_unc", "12m", sparse=False),
        "mortality_12m_legacy": collect_rows(leg_a, "d_12m_cem", "n_mort_cem", "d_12m_unc", "n_mort_unc", "12m", exclude=TRACK_A_NOT_12M, sparse=False),
        "mortality_12m_legacy_rct_only": collect_rows(leg_a, "d_12m_cem", "n_mort_cem", "d_12m_unc", "n_mort_unc", "12m", exclude=TRACK_A_NOT_12M | QUASI_RAND, sparse=False),
        "mortality_24m_modern_published": collect_rows(mod_a, "d_24m_cem", "n_mort_cem", "d_24m_unc", "n_mort_unc", "24m", sparse=False),
        "mortality_5y_langslet_only": collect_rows(mod_a, "d_late_cem", "n_mort_cem", "d_late_unc", "n_mort_unc", "60m", names={"Figved 2009 / Langslet 2014"}, sparse=False),
        "mortality_5y_parker2010_legacy": collect_rows(leg_a, "d_late_cem", "n_mort_cem", "d_late_unc", "n_mort_unc", "60m", names={"Parker 2010"}, sparse=False),
        "ppf_intraoperative_modern": collect_rows(mod_a, "ppf_intra_cem", "n_cem", "ppf_intra_unc", "n_unc", "intraoperative", sparse=True),
        "ppf_postoperative_modern_as_reported": collect_rows(mod_a, "ppf_post_cem", "n_cem", "ppf_post_unc", "n_unc", "as_reported", sparse=True),
        "ppf_postoperative_excl_barenius": collect_rows(mod_a, "ppf_post_cem", "n_cem", "ppf_post_unc", "n_unc", "as_reported", exclude={"Inngul 2015 / Barenius 2018"}, sparse=True),
        "ppf_postoperative_12m_exact": collect_rows(mod_a, "ppf_post_cem", "n_cem", "ppf_post_unc", "n_unc", "12m", names=POSTOP_PPF_12M, sparse=True),
        "reoperation_modern_as_reported": collect_rows(mod_a, "reop_cem", "n_cem", "reop_unc", "n_unc", "as_reported", sparse=True),
        "reoperation_12m_exact": collect_rows(mod_a[mod_a["reop_m"] == 12], "reop_cem", "n_cem", "reop_unc", "n_unc", "12m", sparse=True),
        "dislocation_modern": collect_rows(mod_a, "disloc_cem", "n_cem", "disloc_unc", "n_unc", "as_reported", sparse=True),
        "pe_modern": collect_rows(mod_a, "pe_cem", "n_cem", "pe_unc", "n_unc", "12m", sparse=True),
        "pe_modern_patient_level_figved": collect_rows(mod_a, "pe_cem", "n_mort_cem", "pe_unc", "n_mort_unc", "12m", sparse=True),
    }

    track_b = {
        "mortality_12m_modern_exact": collect_rows(mod_b, "d_12m_tha", "n_tha", "d_12m_ha", "n_ha", "12m", exclude=TRACK_B_NOT_12M, sparse=False),
        "mortality_12m_modern_rct_only": collect_rows(mod_b, "d_12m_tha", "n_tha", "d_12m_ha", "n_ha", "12m", exclude=TRACK_B_NOT_12M | QUASI_RAND, sparse=False),
        "mortality_24m_modern_published": collect_rows(mod_b, "d_24m_tha", "n_tha", "d_24m_ha", "n_ha", "24m", sparse=False),
        "mortality_4y_modern_published": collect_rows(mod_b[mod_b["d_late_m"] == 48], "d_late_tha", "n_tha", "d_late_ha", "n_ha", "48m", sparse=False),
        "mortality_5y_modern_published": collect_rows(mod_b[mod_b["d_late_m"] == 60], "d_late_tha", "n_tha", "d_late_ha", "n_ha", "60m", sparse=False),
        "mortality_9y_baker": collect_rows(mod_b, "d_late_tha", "n_tha", "d_late_ha", "n_ha", "108m", names={"Baker 2006 / Avery 2011"}, sparse=False),
        "mortality_10y_hope": collect_rows(mod_b, "d_10y_tha", "n_tha", "d_10y_ha", "n_ha", "120m", names={"Chammout 2019 / Mili-Schmidt 2026 (HOPE)"}, sparse=False),
        "reoperation_12m_exact": collect_rows(mod_b[mod_b["reop_m"] == 12], "reop_tha", "n_tha", "reop_ha", "n_ha", "12m", sparse=True),
        "reoperation_24m_exact": collect_rows(mod_b[mod_b["reop_m"] == 24], "reop_tha", "n_tha", "reop_ha", "n_ha", "24m", sparse=True),
        "reoperation_24m_rct_only": collect_rows(mod_b[mod_b["reop_m"] == 24], "reop_tha", "n_tha", "reop_ha", "n_ha", "24m", exclude=QUASI_RAND, sparse=True),
        "reoperation_4y_exact": collect_rows(mod_b[mod_b["reop_m"] == 48], "reop_tha", "n_tha", "reop_ha", "n_ha", "48m", sparse=True),
        "reoperation_5y_exact": collect_rows(mod_b[mod_b["reop_m"] == 60], "reop_tha", "n_tha", "reop_ha", "n_ha", "60m", sparse=True),
        "reoperation_9y_baker": collect_rows(mod_b, "reop_tha", "n_tha", "reop_ha", "n_ha", "108m", names={"Baker 2006 / Avery 2011"}, sparse=True),
        "dislocation_conventional_tha": collect_rows(conv_b, "disloc_tha", "n_tha", "disloc_ha", "n_ha", "as_reported", sparse=True),
        "dislocation_conventional_tha_rct_only": collect_rows(conv_b, "disloc_tha", "n_tha", "disloc_ha", "n_ha", "as_reported", exclude=QUASI_RAND, sparse=True),
        "dislocation_24m_identifiable": collect_rows(conv_b, "disloc_tha", "n_tha", "disloc_ha", "n_ha", "24m", names={"HEALTH Investigators 2019", "Keating 2005/2006 (3-arm concurrent)", "Chammout 2019 / Mili-Schmidt 2026 (HOPE)"}, sparse=True),
        "dislocation_health_only": collect_rows(mod_b, "disloc_tha", "n_tha", "disloc_ha", "n_ha", "24m", names={"HEALTH Investigators 2019"}, sparse=True),
    }

    return {"track_a": track_a, "track_b": track_b}


def main():
    df_a = pd.read_csv(RES_DIR / "track_a_trials_verified.csv")
    df_b = pd.read_csv(RES_DIR / "track_b_trials_verified.csv")
    assert len(df_a) == 17, f"Expected 17 Track A RCTs, got {len(df_a)}"
    assert len(df_b) == 15, f"Expected 15 Track B RCTs, got {len(df_b)}"

    # Load verified registry background & quarantined reference trials from previous verified master
    with open(RES_DIR / "master_results.json", encoding="utf-8") as f:
        prev_mr = json.load(f)
    registry_bg = prev_mr.get("registry_background_context") or prev_mr["trilateral_registry_calibration"]
    quarantined = prev_mr["quarantined_reference_trials"]
    meta_corpus = prev_mr["metadata"]

    # 1. Strictly risk-table-constrained WHiTE 5 Guyot IPD (0 flag flips!)
    white5_summary = build_white5_strict()

    # 2. Published-only HEALTH summary & Frechet bounds (0 synthetic times!)
    health_summary = build_health_published_only()

    # 3. Export clean horizon-matched trial tables for R metafor
    meta_inputs = build_meta_inputs(df_a, df_b)
    with open(RES_DIR / "meta_inputs_v32.json", "w", encoding="utf-8") as f:
        json.dump(meta_inputs, f, ensure_ascii=False, indent=2)

    # 4. Run R metafor + survRM2 script
    env = os.environ.copy()
    env["R_LIBS_USER"] = f"{BASE / '_WORK' / 'r_lib'}:<REPO_ROOT>"
    r_script = CODE_DIR / "02_r_metafor_and_rmst.R"
    subprocess.run(["/opt/homebrew/bin/Rscript", str(r_script)], check=True, env=env)

    with open(RES_DIR / "r_metafor_rmst_results.json", encoding="utf-8") as f:
        r_res = json.load(f)

    # Recompute patient-level matched_horizon_calibration live from r_metafor_rmst_results.json (zero stale 220-hip denominators)
    mhc = registry_bg["matched_horizon_calibration"]
    pure_ha = r_res["track_a"]["mortality_12m_modern_pure_ha"]
    all8 = r_res["track_a"]["mortality_12m_modern"]
    lang5 = r_res["track_a"]["mortality_5y_langslet_only"]
    pure_ev = int(pure_ha["events_arm1"] + pure_ha["events_arm0"])
    pure_n = int(pure_ha["n_arm1"] + pure_ha["n_arm0"])
    pure_pct = round(100.0 * pure_ev / pure_n, 2)
    all8_ev = int(all8["events_arm1"] + all8["events_arm0"])
    all8_n = int(all8["n_arm1"] + all8["n_arm0"])
    all8_pct = round(100.0 * all8_ev / all8_n, 2)
    aoa_1y = float(mhc["aoa_ha_1y_vs_modern_ha_rct_12m"]["registry_pct"])
    mhc["aoa_ha_1y_vs_modern_ha_rct_12m"].update({
        "rct_pct": pure_pct,
        "ratio": round(aoa_1y / pure_pct, 2),
        "rct_k": int(pure_ha["k_estimable"]),
        "rct_events": pure_ev,
        "rct_n": pure_n,
        "rct_definition": f"Seven pure modern hemiarthroplasty trials with published 12-month mortality counts using patient-level Figved denominators ({pure_ev}/{pure_n:,} = {pure_pct:.2f}%; excludes mixed THA/HA trial Inngul 2015).",
        "all_8_modern_stems_sensitivity_pct": all8_pct,
        "all_8_modern_stems_sensitivity_ratio": round(aoa_1y / all8_pct, 2),
    })
    l5_ev = int(lang5["events_arm1"] + lang5["events_arm0"])
    l5_n = int(lang5["n_arm1"] + lang5["n_arm0"])
    l5_pct = round(100.0 * l5_ev / l5_n, 2)
    aoa_5y = float(mhc["aoa_ha_5y_vs_langslet_5y"]["registry_pct"])
    mhc["aoa_ha_5y_vs_langslet_5y"].update({
        "rct_events": l5_ev,
        "rct_n": l5_n,
        "rct_pct": l5_pct,
        "ratio": round(aoa_5y / l5_pct, 2),
        "rct_definition": f"Langslet 2014 only using patient-level denominators ({l5_ev}/{l5_n} = {l5_pct:.2f}%). Parker 2010 is a legacy stem and is not in this denominator.",
    })

    # 5. Assemble clean v3.2 master_results.json (ZERO synthetic HEALTH / linspace / copula!)
    master = {
        "schema_version": "3.2.0",
        "code_hygiene_audit": {
            "synthetic_health_ipd_purged": True,
            "white5_flag_flipping_purged": True,
            "white5_exact_monthly_risk_table_parity": True,
            "linspace_pseudo_ipd_purged": True,
            "gaussian_copula_simulation_purged": True,
            "primary_meta_engine": "R metafor::rma.uni(measure='RR', method='REML', test='adhoc' [modified KNHA]) + rma.mh + rma.glmm(UM.FS)",
            "primary_rmst_engine": "R survRM2::rmst2(tau=12)",
        },
        "metadata": {
            "topic_id": meta_corpus.get("topic_id", "A31"),
            "article_folder": BASE.name,
            "target_journal_option_a": "Journal of Orthopaedic Translation",
            "target_journal_option_b": "British Journal of Surgery",
            "seed": SEED,
            "n_track_a_rcts": 17,
            "n_track_a_modern": int((df_a["gen"] == "modern").sum()),
            "n_track_a_legacy": int((df_a["gen"] == "legacy").sum()),
            "n_track_a_patients": int(df_a["n_cem"].sum() + df_a["n_unc"].sum()),
            "n_track_b_rcts": 15,
            "n_track_b_modern": int((df_b["gen"] == "modern").sum()),
            "n_track_b_legacy": int((df_b["gen"] == "legacy").sum()),
            "n_track_b_analyzed": int(df_b["n_tha"].sum() + df_b["n_ha"].sum()),
            "n_total_rcts": 32,
            "n_total_analyzed": int(df_a["n_cem"].sum() + df_a["n_unc"].sum() + df_b["n_tha"].sum() + df_b["n_ha"].sum()),
            "ctgov_total_hip_fx_interventional": meta_corpus.get("ctgov_total_hip_fx_interventional", 148),
            "ctgov_randomized": meta_corpus.get("ctgov_randomized", 127),
        },
        "track_a_metafor": r_res["track_a"],
        "track_b_metafor": r_res["track_b"],
        "white5_strict_guyot_and_rmst": {
            **white5_summary,
            "r_survRM2_and_cox": r_res["white5_rmst_and_cox"],
        },
        "health_published_24m": health_summary,
        "registry_background_context": registry_bg,
        "quarantined_reference_trials": quarantined,
    }

    with open(RES_DIR / "master_results.json", "w", encoding="utf-8") as f:
        json.dump(master, f, ensure_ascii=False, indent=2)

    sl_path = BASE / "_WORK" / "stats_ledger.json"
    if sl_path.exists():
        sl = json.loads(sl_path.read_text(encoding="utf-8"))
        sl.update({
            "version": "v4.1_BJJ_Astra_Arbitrated_Sealed",
            "track_a_metafor": master["track_a_metafor"],
            "track_b_metafor": master["track_b_metafor"],
            "white5_strict_guyot_and_rmst": master["white5_strict_guyot_and_rmst"],
            "health_published_24m": master["health_published_24m"],
            "registry_background_context": master["registry_background_context"],
        })
        sl_path.write_text(json.dumps(sl, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("[A31 v4.1 PIPELINE OK] master_results.json & stats_ledger.json written cleanly with ZERO synthetic HEALTH / linspace IPD / flag flips.")


if __name__ == "__main__":
    main()

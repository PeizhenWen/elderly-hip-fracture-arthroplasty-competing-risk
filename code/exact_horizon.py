#!/usr/bin/env python3
"""Exact-horizon primary estimands for displaced femoral neck fracture arthroplasty.

Counts enter an analysis only at the follow-up the source trial published.
Pooling uses the Paule–Mandel estimator and modified Hartung–Knapp t intervals.
"""

import math


TRACK_A_NOT_12_MONTH = {
    "Branfoot 2000": "The stored mortality count is at 16 months.",
    "Emery 1991": "The stored mortality count is at 17 months.",
}
TRACK_B_NOT_12_MONTH = {
    "Macaulay 2008": "The stored mortality count is at 6 months.",
}
TRUE_30_DAY = {"Fernandez 2022 (WHiTE 5)"}
POSTOP_PPF_12_MONTH = {
    "Fernandez 2022 (WHiTE 5)",
    "Parker 2020/2023",
    "Figved 2009 / Langslet 2014",
    "Moerman 2017",
}


def _study_rr(e1, n1, e0, n0):
    zero = e1 == 0 or e0 == 0 or e1 == n1 or e0 == n0
    a = e1 + 0.5 if zero else e1
    b = (n1 - e1) + 0.5 if zero else (n1 - e1)
    c = e0 + 0.5 if zero else e0
    d = (n0 - e0) + 0.5 if zero else (n0 - e0)
    log_rr = math.log((a / (a + b)) / (c / (c + d)))
    se = math.sqrt((1.0 / a - 1.0 / (a + b)) + (1.0 / c - 1.0 / (c + d)))
    return {
        "rr": round(math.exp(log_rr), 3),
        "ci_lo": round(math.exp(log_rr - 1.959964 * se), 3),
        "ci_hi": round(math.exp(log_rr + 1.959964 * se), 3),
        "continuity_correction": bool(zero),
    }


def _collect(trials, e1, n1, e0, n0, horizon, exclude=None, names=None):
    exclude = exclude or {}
    rows = []
    for t in trials:
        if names is not None and t["trial"] not in names:
            continue
        if t["trial"] in exclude:
            continue
        if t.get(e1) is None or t.get(e0) is None:
            continue
        ev1, nn1, ev0, nn0 = int(t[e1]), int(t[n1]), int(t[e0]), int(t[n0])
        row = {
            "trial": t["trial"],
            "horizon": horizon,
            "events_arm1": ev1,
            "n_arm1": nn1,
            "events_arm0": ev0,
            "n_arm0": nn0,
        }
        row.update(_study_rr(ev1, nn1, ev0, nn0))
        rows.append(row)
    return rows


def _pool(rows, meta_fn):
    if not rows:
        return None
    pooled = meta_fn(
        [r["events_arm1"] for r in rows],
        [r["n_arm1"] for r in rows],
        [r["events_arm0"] for r in rows],
        [r["n_arm0"] for r in rows],
        [r["trial"] for r in rows],
    )
    if pooled is None:
        return None
    pooled = dict(pooled)
    pooled["studies"] = rows
    pooled["primary_interval"] = "Paule-Mandel point estimate with modified Hartung-Knapp t interval"
    return pooled


def _pack(rows, meta_fn, note):
    pooled = _pool(rows, meta_fn)
    return {"note": note, "pooled": pooled}


def decision_sensitivity():
    """HEALTH 24-month counts only. No extrapolated life-expectancy threshold."""
    n_tha, n_ha = 718, 723
    reop_tha, reop_ha = 57, 60
    dis_tha, dis_ha = 34, 17
    rd_reop_pp = (reop_tha / n_tha - reop_ha / n_ha) * 100.0
    rd_dis_pp = (dis_tha / n_tha - dis_ha / n_ha) * 100.0
    scenarios = []
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        # Charging dislocation on top of secondary procedures double-counts any
        # dislocation that was already the secondary procedure. The scenario is an
        # upper bound on the penalty, not an identified net benefit.
        net = (-rd_reop_pp) - w * rd_dis_pp
        scenarios.append({
            "dislocation_weight": w,
            "net_percentage_points_if_dislocation_is_added": round(net, 2),
        })
    long_term = [
        {"trial": "van den Bekerom 2010", "horizon_months": 60, "reop_tha": 2, "n_tha": 115, "reop_ha": 6, "n_ha": 137},
        {"trial": "Baker 2006 / Avery 2011", "horizon_months": 108, "reop_tha": 1, "n_tha": 40, "reop_ha": 4, "n_ha": 41},
        {"trial": "HOPE 2019", "horizon_months": 24, "reop_tha": 1, "n_tha": 60, "reop_ha": 2, "n_ha": 60,
         "note": "24-month reoperations. Not a 5-year or 10-year count."},
    ]
    for row in long_term:
        row["risk_difference_pp"] = round((row["reop_tha"] / row["n_tha"] - row["reop_ha"] / row["n_ha"]) * 100.0, 2)
    return {
        "threshold_estimated": False,
        "reason": (
            "A single life-expectancy threshold was not estimated. Year-specific absolute hazards were not published, "
            "33 of 34 THA and 14 of 17 HA dislocations already entered the secondary-procedure endpoint as closed or open "
            "reductions, secondary-procedure-to-death event ordering is unidentified, and late reoperation trials do not "
            "share a common follow-up horizon."
        ),
        "health_24m_reoperation_risk_difference_pp": round(rd_reop_pp, 2),
        "health_24m_dislocation_risk_difference_pp": round(rd_dis_pp, 2),
        "health_published_hr_overall": 0.95,
        "health_published_hr_year1": 1.23,
        "health_published_hr_year2": 0.23,
        "additive_weight_scenarios_upper_bound_only": scenarios,
        "long_horizon_reoperation_not_pooled": long_term,
        "tha_reop_breakeven_le_yr": None,
        "tha_disloc_adjusted_breakeven_le_yr": None,
    }


def conventional_dislocation(trials, meta_fn):
    """Use one trial set for the displayed RR, event rates and companion RD."""
    eligible = [t for t in trials if t["gen"] == "modern" and t["conv_tha"]]
    rows = _collect(eligible, "disloc_tha", "n_tha", "disloc_ha", "n_ha", "as reported")
    estimable = [r for r in rows if r["events_arm1"] + r["events_arm0"] > 0]
    excluded = [{k: r[k] for k in ("trial", "events_arm1", "n_arm1", "events_arm0", "n_arm0")}
                for r in rows if r not in estimable]
    result = _pack(estimable, meta_fn,
                   "Conventional cups at reported follow-up. Counts, RR and RD use the same estimable trials.")
    result["excluded_double_zero"] = excluded
    all_trials = _pool(rows, meta_fn)
    assert all_trials["RR"] == result["pooled"]["RR"]
    assert all_trials["RR_MH"] == result["pooled"]["RR_MH"]
    result["rd_including_double_zero"] = {
        "k": len(rows), "RD_pct": all_trials["RD_pct"],
        "note": "Absolute-risk sensitivity including trials without dislocations in either arm.",
    }
    return result


def build_exact_horizon_primary(track_a, track_b, meta_fn):
    modern = [t for t in track_a if t["gen"] == "modern"]
    legacy = [t for t in track_a if t["gen"] == "legacy"]
    pure = [t for t in modern if t["pure_ha"]]
    strict = [t for t in pure if t["trial"] != "DeAngelis 2012"]
    modern_b = [t for t in track_b if t["gen"] == "modern"]
    conv = [t for t in modern_b if t["conv_tha"]]

    exclusions = []
    for name, why in TRACK_A_NOT_12_MONTH.items():
        exclusions.append({"trial": name, "analysis": "12-month mortality", "reason": why})
    for name, why in TRACK_B_NOT_12_MONTH.items():
        exclusions.append({"trial": name, "analysis": "12-month mortality", "reason": why})
    exclusions.append({
        "trial": "Parker 2020/2023; Moerman 2017; Movrin 2020",
        "analysis": "30-day mortality",
        "reason": "Perioperative, intraoperative, and seven-day deaths were not treated as 30-day deaths.",
    })
    exclusions.append({
        "trial": "HOPE; Baker / Avery",
        "analysis": "five-year reoperation",
        "reason": "HOPE reoperations are at 24 months and Baker reoperations are at 9 years.",
    })

    early_incompatible = [
        {"trial": "Parker 2020/2023", "window": "perioperative", "events_cemented": 4, "n_cemented": 200, "events_uncemented": 0, "n_uncemented": 200},
        {"trial": "Moerman 2017", "window": "intraoperative", "events_cemented": 1, "n_cemented": 110, "events_uncemented": 0, "n_uncemented": 91},
        {"trial": "Movrin 2020", "window": "7-day", "events_cemented": 7, "n_cemented": 79, "events_uncemented": 3, "n_uncemented": 79},
    ]

    out = {
        "exclusions": exclusions,
        "early_mortality_not_pooled": early_incompatible,
        "track_a": {
            "mortality_30d_white5_only": _pack(
                _collect(modern, "d_30d_cem", "n_cem", "d_30d_unc", "n_unc", "0 to 1 month", names=TRUE_30_DAY),
                meta_fn,
                "Published 0 to 1 month milestone in WHiTE 5. Not a multi-trial 30-day meta-analysis.",
            ),
            "mortality_12m_modern": _pack(
                _collect(modern, "d_12m_cem", "n_cem", "d_12m_unc", "n_unc", "12 months"),
                meta_fn,
                "Modern stems with a published 12-month mortality count.",
            ),
            "mortality_12m_modern_pure_ha": _pack(
                _collect(pure, "d_12m_cem", "n_cem", "d_12m_unc", "n_unc", "12 months"),
                meta_fn,
                "Excludes the mixed hemiarthroplasty and total hip arthroplasty trial.",
            ),
            "mortality_12m_modern_strict_hydroxyapatite": _pack(
                _collect(strict, "d_12m_cem", "n_cem", "d_12m_unc", "n_unc", "12 months"),
                meta_fn,
                "Pure hemiarthroplasty trials excluding DeAngelis 2012 (beaded full-coat stem). The historical key does not specify a coating eligibility criterion.",
            ),
            "mortality_12m_legacy": _pack(
                _collect(legacy, "d_12m_cem", "n_cem", "d_12m_unc", "n_unc", "12 months", exclude=TRACK_A_NOT_12_MONTH),
                meta_fn,
                "Legacy stems. Sixteen-month and 17-month counts are excluded.",
            ),
            "mortality_24m_modern_published": _pack(
                _collect(modern, "d_24m_cem", "n_cem", "d_24m_unc", "n_unc", "24 months"),
                meta_fn,
                "Only trials that published a 24-month mortality count. No interpolated deaths.",
            ),
            "mortality_5y_langslet_only": _pack(
                _collect(modern, "d_late_cem", "n_cem", "d_late_unc", "n_unc", "60 months", names={"Figved 2009 / Langslet 2014"}),
                meta_fn,
                "Modern 5-year mortality is Langslet 2014 alone. The legacy 5-year trial is not pooled with it.",
            ),
            "mortality_5y_parker2010_legacy": _pack(
                _collect(legacy, "d_late_cem", "n_cem", "d_late_unc", "n_unc", "60 months", names={"Parker 2010"}),
                meta_fn,
                "Legacy 5-year mortality, reported separately.",
            ),
            "ppf_intraoperative_modern": _pack(
                _collect(modern, "ppf_intra_cem", "n_cem", "ppf_intra_unc", "n_unc", "intraoperative"),
                meta_fn,
                "Intraoperative fracture shares an operative window across trials.",
            ),
            "ppf_postoperative_modern_as_reported": _pack(
                _collect(modern, "ppf_post_cem", "n_cem", "ppf_post_unc", "n_unc", "as reported"),
                meta_fn,
                "Postoperative fracture follow-up is not the same in every trial. The risk ratio is for the count each trial reported.",
            ),
            "ppf_postoperative_12m_where_identified": _pack(
                _collect(modern, "ppf_post_cem", "n_cem", "ppf_post_unc", "n_unc", "12 months", names=POSTOP_PPF_12_MONTH),
                meta_fn,
                "Trials whose postoperative fracture count is the 12-month count.",
            ),
        },
        "track_b": {
            "mortality_12m_modern_exact": _pack(
                _collect(modern_b, "d_12m_tha", "n_tha", "d_12m_ha", "n_ha", "12 months", exclude=TRACK_B_NOT_12_MONTH),
                meta_fn,
                "Published 12-month mortality. The 6-month count is excluded.",
            ),
            "mortality_24m_published": _pack(
                _collect(modern_b, "d_24m_tha", "n_tha", "d_24m_ha", "n_ha", "24 months"),
                meta_fn,
                "Published 24-month mortality only. Twelve-month counts are not carried forward.",
            ),
            "mortality_4y_published": _pack(
                _collect([t for t in modern_b if t.get("d_late_m") == 48], "d_late_tha", "n_tha", "d_late_ha", "n_ha", "48 months"),
                meta_fn,
                "Four-year mortality. Not combined with five-year mortality.",
            ),
            "mortality_5y_published": _pack(
                _collect([t for t in modern_b if t.get("d_late_m") == 60], "d_late_tha", "n_tha", "d_late_ha", "n_ha", "60 months"),
                meta_fn,
                "Five-year mortality only.",
            ),
            "mortality_9y_baker": _pack(
                _collect(modern_b, "d_late_tha", "n_tha", "d_late_ha", "n_ha", "108 months", names={"Baker 2006 / Avery 2011"}),
                meta_fn,
                "Nine-year mortality. Not analysed as a five-year outcome.",
            ),
            "mortality_10y_hope": _pack(
                _collect(modern_b, "d_10y_tha", "n_tha", "d_10y_ha", "n_ha", "120 months", names={"Chammout 2019 / Mili-Schmidt 2026 (HOPE)"}),
                meta_fn,
                "Ten-year mortality.",
            ),
            "reoperation_12m": _pack(
                _collect([t for t in modern_b if t.get("reop_m") == 12], "reop_tha", "n_tha", "reop_ha", "n_ha", "12 months"),
                meta_fn,
                "Secondary procedures at 12 months.",
            ),
            "reoperation_24m": _pack(
                _collect([t for t in modern_b if t.get("reop_m") == 24], "reop_tha", "n_tha", "reop_ha", "n_ha", "24 months"),
                meta_fn,
                "Secondary procedures at 24 months, including HEALTH and the HOPE two-year count.",
            ),
            "reoperation_5y": _pack(
                _collect([t for t in modern_b if t.get("reop_m") == 60], "reop_tha", "n_tha", "reop_ha", "n_ha", "60 months"),
                meta_fn,
                "Five-year reoperation. Nine-year and 24-month counts are not included.",
            ),
            "reoperation_9y_baker": _pack(
                _collect(modern_b, "reop_tha", "n_tha", "reop_ha", "n_ha", "108 months", names={"Baker 2006 / Avery 2011"}),
                meta_fn,
                "Nine-year revision count.",
            ),
            "dislocation_conventional_tha": conventional_dislocation(conv, meta_fn),
            "dislocation_health_only": _pack(
                _collect(modern_b, "disloc_tha", "n_tha", "disloc_ha", "n_ha", "24 months", names={"HEALTH Investigators 2019"}),
                meta_fn,
                "HEALTH dislocation count at the two-year horizon.",
            ),
        },
    }
    return out


def matched_registry_calibration(registries, exact):
    """Procedure-matched and horizon-matched ratios. Mismatched pools are not used."""
    aoa = registries["AOANJRR_2026"]
    njr = registries["UK_NJR_2026"]["vector_calibrated_km"]
    ha_1 = aoa["partial_hip_mortality_pct"]["weighted_modern_ha"]["1y"]
    ha_5 = aoa["partial_hip_mortality_pct"]["weighted_modern_ha"]["5y"]
    tha_1 = aoa["tha_fnf"]["mortality_pct"]["1y"]
    tha_5 = aoa["tha_fnf"]["mortality_pct"]["5y"]
    a12_pure_ha = exact["track_a"]["mortality_12m_modern_pure_ha"]["pooled"]
    a12_all_mod = exact["track_a"]["mortality_12m_modern"]["pooled"]
    a5 = exact["track_a"]["mortality_5y_langslet_only"]["pooled"]
    b12 = exact["track_b"]["mortality_12m_modern_exact"]["pooled"]
    b5 = exact["track_b"]["mortality_5y_published"]["pooled"]

    def ratio(reg, rct):
        if rct is None or rct == 0:
            return None
        return round(reg / rct, 2)

    rct_ha_12 = a12_pure_ha["overall_prevalence_pct"]
    rct_ha_5_langslet = a5["overall_prevalence_pct"]
    rct_tha_arm_12 = b12["rate_arm1_pct"]
    rct_ha_arm_12 = b12["rate_arm0_pct"]
    rct_tha_arm_5 = b5["rate_arm1_pct"]
    rct_both_5 = b5["overall_prevalence_pct"]

    return {
        "rules": [
            "Hemiarthroplasty registry mortality is compared strictly with pure modern hemiarthroplasty trials (excluding mixed THA/HA trial Inngul 2015).",
            "Total hip arthroplasty registry mortality is compared with the total hip arthroplasty arm, not with both arms combined.",
            "A 6-month count is not used as a 12-month count.",
            "Four-year, nine-year, and ten-year counts are not used in a five-year ratio.",
            "The within-registry ratio of hemiarthroplasty to total hip arthroplasty mortality describes selection, not a treatment effect.",
        ],
        "within_registry_ha_versus_tha_1y_mortality_ratio": round(ha_1 / tha_1, 2),
        "aoa_ha_1y_vs_modern_ha_rct_12m": {
            "registry_pct": ha_1,
            "rct_pct": rct_ha_12,
            "ratio": ratio(ha_1, rct_ha_12),
            "rct_k": a12_pure_ha["k_estimable"],
            "rct_events": a12_pure_ha["events_arm1"] + a12_pure_ha["events_arm0"],
            "rct_n": a12_pure_ha["n_arm1"] + a12_pure_ha["n_arm0"],
            "rct_definition": "Seven pure modern hemiarthroplasty trials with published 12-month mortality counts, both arms combined (689/2,670 = 25.81%; excludes mixed THA/HA trial Inngul 2015).",
            "all_8_modern_stems_sensitivity_pct": a12_all_mod["overall_prevalence_pct"],
            "all_8_modern_stems_sensitivity_ratio": ratio(ha_1, a12_all_mod["overall_prevalence_pct"]),
        },
        "aoa_ha_5y_vs_langslet_5y": {
            "registry_pct": ha_5,
            "rct_pct": rct_ha_5_langslet,
            "ratio": ratio(ha_5, rct_ha_5_langslet),
            "rct_definition": "Langslet 2014 only. Parker 2010 is a legacy stem and is not in this denominator.",
        },
        "aoa_tha_1y_vs_tha_arm_rct_12m": {
            "registry_pct": tha_1,
            "rct_pct": rct_tha_arm_12,
            "ratio": ratio(tha_1, rct_tha_arm_12),
            "rct_definition": "Total hip arthroplasty arm of modern trials with a published 12-month mortality count. Macaulay 2008 is excluded.",
        },
        "njr_fracture_thr_1y_vs_tha_arm_rct_12m": {
            "registry_pct": njr["mortality"]["fractured_nof"]["1y"],
            "rct_pct": rct_tha_arm_12,
            "ratio": ratio(njr["mortality"]["fractured_nof"]["1y"], rct_tha_arm_12),
        },
        "aoa_tha_5y_vs_tha_arm_rct_5y": {
            "registry_pct": tha_5,
            "rct_pct": rct_tha_arm_5,
            "ratio": None,
            "primary_ratio_withheld": True,
            "exploratory_ratio_not_tabulated": ratio(tha_5, rct_tha_arm_5),
            "rct_definition": "Total hip arthroplasty arm of two discordant 5-year trials (van den Bekerom 61.7% vs Xu 13.2%); primary summary ratio withheld from Table 3.",
            "rct_both_arms_pct_not_used_for_the_ratio": rct_both_5,
        },
        "njr_fracture_thr_5y_vs_tha_arm_rct_5y": {
            "registry_pct": njr["mortality"]["fractured_nof"]["5y"],
            "rct_pct": rct_tha_arm_5,
            "ratio": None,
            "primary_ratio_withheld": True,
            "exploratory_ratio_not_tabulated": ratio(njr["mortality"]["fractured_nof"]["5y"], rct_tha_arm_5),
            "rct_definition": "Total hip arthroplasty arm of two discordant 5-year trials; primary summary ratio withheld from Table 3.",
        },
        "aoa_ha_fixation_revision_ratio_uncemented_over_cemented": {
            "at_1y": round(
                aoa["partial_hip_revision_by_fixation_pct"]["pooled_ha_cementless"]["1y"]
                / aoa["partial_hip_revision_by_fixation_pct"]["pooled_ha_cemented"]["1y"],
                2,
            ),
            "at_5y": round(
                aoa["partial_hip_revision_by_fixation_pct"]["pooled_ha_cementless"]["5y"]
                / aoa["partial_hip_revision_by_fixation_pct"]["pooled_ha_cemented"]["5y"],
                2,
            ),
        },
        "comparator_not_used_as_primary": {
            "track_b_12m_ha_arm_pct": rct_ha_arm_12,
            "note": "The hemiarthroplasty arm of total hip arthroplasty trials is not the denominator for a total hip arthroplasty registry mortality ratio.",
        },
    }

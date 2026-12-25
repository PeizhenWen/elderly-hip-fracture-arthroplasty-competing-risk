#!/usr/bin/env Rscript
# Article 31 (Clean Analysis Engine)
# Primary meta-analyses via metafor::rma.uni(method="REML", test="knha")
# + continuity-free Mantel-Haenszel (metafor::rma.mh)
# + exact Binomial-Normal GLMM (metafor::rma.glmm, model="UM.RS") for sparse counts
# + Paule-Mandel & leave-one-out sensitivity
# + strictly risk-table-constrained WHiTE 5 RMST via survRM2::rmst2(tau=12)
# + auxiliary survival::coxph (overall, piecewise 0-1m vs 1-12m, cox.zph).

suppressPackageStartupMessages({
  library(metafor)
  library(survRM2)
  library(survival)
  library(jsonlite)
})

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg) > 0) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else getwd()
base_dir <- normalizePath(file.path(script_dir, ".."), mustWork = FALSE)
res_dir  <- file.path(base_dir, "_WORK", "03_results")
ver_dir  <- file.path(base_dir, "_WORK", "06_verification")

inputs <- fromJSON(file.path(res_dir, "meta_inputs_v32.json"), simplifyDataFrame = TRUE)

rnd <- function(x, d = 4) {
  if (is.null(x) || length(x) == 0 || is.na(x) || is.nan(x) || is.infinite(x)) return(NULL)
  round(as.numeric(x), d)
}

run_endpoint_meta <- function(ep_obj, ep_name) {
  df <- ep_obj$studies
  if (is.null(df) || nrow(df) == 0) {
    return(list(k_total = 0, k_estimable = 0))
  }
  df$ai <- as.numeric(df$e1)
  df$bi <- as.numeric(df$n1 - df$e1)
  df$ci <- as.numeric(df$e0)
  df$di <- as.numeric(df$n0 - df$e0)

  is_dzero <- (df$ai == 0 & df$ci == 0)
  df_est <- df[!is_dzero, , drop = FALSE]
  df_dzero <- df[is_dzero, , drop = FALSE]

  # Study-level RRs (only single-zero gets 0.5 continuity correction for display/log-RR)
  es_rr <- escalc(measure = "RR", ai = ai, bi = bi, ci = ci, di = di,
                  data = df_est, add = 0.5, to = "only0")
  es_rd_all <- escalc(measure = "RD", ai = ai, bi = bi, ci = ci, di = di,
                      data = df, add = 0, to = "none")
  es_rd_est <- escalc(measure = "RD", ai = ai, bi = bi, ci = ci, di = di,
                      data = df_est, add = 0, to = "none")

  k_tot <- nrow(df)
  k_est <- nrow(df_est)

  # Study-level list
  study_rows <- list()
  for (i in seq_len(k_est)) {
    yi <- es_rr$yi[i]
    sei <- sqrt(es_rr$vi[i])
    study_rows[[i]] <- list(
      trial = as.character(df_est$trial[i]),
      e1 = as.integer(df_est$ai[i]),
      n1 = as.integer(df_est$n1[i]),
      e0 = as.integer(df_est$ci[i]),
      n0 = as.integer(df_est$n0[i]),
      rr = rnd(exp(yi), 3),
      ci_lo = rnd(exp(yi - 1.959964 * sei), 3),
      ci_hi = rnd(exp(yi + 1.959964 * sei), 3),
      single_zero_cc = (df_est$ai[i] == 0 || df_est$ci[i] == 0)
    )
  }

  out <- list(
    endpoint = ep_name,
    horizon = as.character(ep_obj$horizon),
    sparse = isTRUE(ep_obj$sparse),
    k_total = k_tot,
    k_estimable = k_est,
    excluded_double_zero = if (nrow(df_dzero) > 0) as.list(as.character(df_dzero$trial)) else list(),
    events_arm1 = as.integer(sum(df_est$ai)),
    n_arm1 = as.integer(sum(df_est$n1)),
    events_arm0 = as.integer(sum(df_est$ci)),
    n_arm0 = as.integer(sum(df_est$n0)),
    rate_arm1_pct = rnd(100 * sum(df_est$ai) / sum(df_est$n1), 2),
    rate_arm0_pct = rnd(100 * sum(df_est$ci) / sum(df_est$n0), 2),
    events_arm1_all = as.integer(sum(df$ai)),
    n_arm1_all = as.integer(sum(df$n1)),
    events_arm0_all = as.integer(sum(df$ci)),
    n_arm0_all = as.integer(sum(df$n0)),
    studies = study_rows
  )

  if (k_est == 1) {
    yi <- es_rr$yi[1]; sei <- sqrt(es_rr$vi[1])
    z <- yi / sei; p <- 2 * pnorm(-abs(z))
    rd_y <- es_rd_est$yi[1]; rd_se <- sqrt(es_rd_est$vi[1])
    out$reml_knha_rr <- list(
      est = rnd(exp(yi), 4), ci_lo = rnd(exp(yi - 1.959964 * sei), 4),
      ci_hi = rnd(exp(yi + 1.959964 * sei), 4), p = rnd(p, 5),
      tau2 = 0, I2 = 0, Q = 0, Q_p = 1, test = "single_trial_wald"
    )
    out$reml_knha_rd_pp <- list(
      est = rnd(100 * rd_y, 2),
      ci_lo = rnd(100 * (rd_y - 1.959964 * rd_se), 2),
      ci_hi = rnd(100 * (rd_y + 1.959964 * rd_se), 2),
      p = rnd(2 * pnorm(-abs(rd_y / rd_se)), 5)
    )
    out$mh_rr <- list(
      est = rnd(exp(yi), 4), ci_lo = rnd(exp(yi - 1.959964 * sei), 4),
      ci_hi = rnd(exp(yi + 1.959964 * sei), 4), p = rnd(p, 5)
    )
    return(out)
  }

  # 1. Primary: REML + modified Knapp-Hartung (test="adhoc": truncates variance factor at >=1, Rover et al. 2015)
  #    plus unmodified test="knha" sensitivity
  fit_reml <- rma.uni(yi, vi, data = es_rr, method = "REML", test = "adhoc")
  out$reml_knha_rr <- list(
    est = rnd(exp(fit_reml$b[1]), 4),
    ci_lo = rnd(exp(fit_reml$ci.lb), 4),
    ci_hi = rnd(exp(fit_reml$ci.ub), 4),
    p = rnd(fit_reml$pval, 5),
    tau2 = rnd(fit_reml$tau2, 5),
    I2 = rnd(fit_reml$I2, 2),
    Q = rnd(fit_reml$QE, 3),
    Q_p = rnd(fit_reml$QEp, 5),
    df = as.integer(fit_reml$dfs),
    test = "adhoc_modified_knha"
  )
  fit_reml_raw_knha <- rma.uni(yi, vi, data = es_rr, method = "REML", test = "knha")
  out$reml_knha_untruncated_rr <- list(
    est = rnd(exp(fit_reml_raw_knha$b[1]), 4),
    ci_lo = rnd(exp(fit_reml_raw_knha$ci.lb), 4),
    ci_hi = rnd(exp(fit_reml_raw_knha$ci.ub), 4),
    p = rnd(fit_reml_raw_knha$pval, 5),
    test = "knha_untruncated"
  )

  # 1b. Sensitivity: REML Wald (z) & PM + modified KNHA
  fit_reml_z <- rma.uni(yi, vi, data = es_rr, method = "REML", test = "z")
  out$reml_wald_rr <- list(
    est = rnd(exp(fit_reml_z$b[1]), 4),
    ci_lo = rnd(exp(fit_reml_z$ci.lb), 4),
    ci_hi = rnd(exp(fit_reml_z$ci.ub), 4),
    p = rnd(fit_reml_z$pval, 5)
  )
  fit_pm <- rma.uni(yi, vi, data = es_rr, method = "PM", test = "adhoc")
  out$pm_knha_rr <- list(
    est = rnd(exp(fit_pm$b[1]), 4),
    ci_lo = rnd(exp(fit_pm$ci.lb), 4),
    ci_hi = rnd(exp(fit_pm$ci.ub), 4),
    p = rnd(fit_pm$pval, 5),
    tau2 = rnd(fit_pm$tau2, 5),
    I2 = rnd(fit_pm$I2, 2)
  )

  # 2. Risk Difference (percentage points) via REML + modified KNHA
  fit_rd <- rma.uni(yi, vi, data = es_rd_est, method = "REML", test = "adhoc")
  out$reml_knha_rd_pp <- list(
    est = rnd(100 * fit_rd$b[1], 2),
    ci_lo = rnd(100 * fit_rd$ci.lb, 2),
    ci_hi = rnd(100 * fit_rd$ci.ub, 2),
    p = rnd(fit_rd$pval, 5)
  )
  if (k_tot > k_est) {
    fit_rd_all <- rma.uni(yi, vi, data = es_rd_all, method = "REML", test = "adhoc")
    out$reml_knha_rd_all_pp <- list(
      k = k_tot,
      est = rnd(100 * fit_rd_all$b[1], 2),
      ci_lo = rnd(100 * fit_rd_all$ci.lb, 2),
      ci_hi = rnd(100 * fit_rd_all$ci.ub, 2),
      p = rnd(fit_rd_all$pval, 5)
    )
  }

  # 3. Continuity-free Mantel-Haenszel RR
  fit_mh <- tryCatch(
    rma.mh(measure = "RR", ai = ai, bi = bi, ci = ci, di = di,
           data = df_est, add = 0, to = "none"),
    error = function(e) NULL
  )
  if (!is.null(fit_mh)) {
    out$mh_rr <- list(
      est = rnd(exp(fit_mh$b[1]), 4),
      ci_lo = rnd(exp(fit_mh$ci.lb), 4),
      ci_hi = rnd(exp(fit_mh$ci.ub), 4),
      p = rnd(fit_mh$pval, 5)
    )
  }

  # 4. Exact Binomial-Normal GLMM (OR, UM.FS: fixed study intercepts, random treatment effect)
  # Avoids singular random-intercept Hessian in sparse-count lme4 fits; zero continuity correction!
  fit_glmm <- tryCatch(
    suppressWarnings(
      rma.glmm(measure = "OR", ai = ai, bi = bi, ci = ci, di = di,
               data = df, model = "UM.FS")
    ),
    error = function(e) NULL
  )
  if (!is.null(fit_glmm)) {
    out$glmm_or <- list(
      model = as.character(fit_glmm$model),
      k_used = as.integer(fit_glmm$k),
      est = rnd(exp(fit_glmm$b[1]), 4),
      ci_lo = rnd(exp(fit_glmm$ci.lb), 4),
      ci_hi = rnd(exp(fit_glmm$ci.ub), 4),
      p = rnd(fit_glmm$pval, 5),
      tau2 = rnd(fit_glmm$tau2, 5)
    )
  }

  # 5. Leave-one-out sensitivity if k_est >= 3
  if (k_est >= 3) {
    l1o <- leave1out(fit_reml)
    l1o_list <- list()
    for (i in seq_len(k_est)) {
      l1o_list[[i]] <- list(
        omitted = as.character(df_est$trial[i]),
        rr = rnd(exp(l1o$estimate[i]), 4),
        ci_lo = rnd(exp(l1o$ci.lb[i]), 4),
        ci_hi = rnd(exp(l1o$ci.ub[i]), 4),
        p = rnd(l1o$pval[i], 5)
      )
    }
    out$leave1out <- l1o_list
  }

  out
}

res_a <- list()
for (nm in names(inputs$track_a)) {
  res_a[[nm]] <- run_endpoint_meta(inputs$track_a[[nm]], nm)
}

res_b <- list()
for (nm in names(inputs$track_b)) {
  res_b[[nm]] <- run_endpoint_meta(inputs$track_b[[nm]], nm)
}

# =============================================================================
# WHiTE 5 STRICT GUYOT IPD: survRM2::rmst2 (0-12m primary + trajectory) + Cox
# =============================================================================
w5 <- read.csv(file.path(res_dir, "ipd_white5_os_12m.csv"))

# Primary 12-month RMST via survRM2::rmst2 (arm=1 cemented vs arm=0 uncemented)
r12 <- rmst2(time = w5$time, status = w5$event, arm = w5$arm, tau = 12.0)
diff_m <- r12$unadjusted.result[1, ] # RMST (arm=1)-(arm=0) in months
arm1_m <- r12$RMST.arm1$result[1, ]
arm0_m <- r12$RMST.arm0$result[1, ]

# Trajectory across monthly horizons tau = 1, 2, 3, 4, 6, 8, 10, 12 months
taus <- c(1, 2, 3, 4, 6, 8, 10, 12)
traj <- list()
for (idx in seq_along(taus)) {
  tt <- taus[idx]
  rt <- rmst2(time = w5$time, status = w5$event, arm = w5$arm, tau = tt)
  dm <- rt$unadjusted.result[1, ]
  traj[[idx]] <- list(
    tau_months = tt,
    rmst_cem_months = rnd(rt$RMST.arm1$result[1, "Est."], 4),
    rmst_unc_months = rnd(rt$RMST.arm0$result[1, "Est."], 4),
    drmst_months = rnd(dm["Est."], 4),
    drmst_ci_lo_months = rnd(dm["lower .95"], 4),
    drmst_ci_hi_months = rnd(dm["upper .95"], 4),
    drmst_days = rnd(dm["Est."] * 30.4375, 2),
    drmst_ci_lo_days = rnd(dm["lower .95"] * 30.4375, 2),
    drmst_ci_hi_days = rnd(dm["upper .95"] * 30.4375, 2),
    p = rnd(dm["p"], 5)
  )
}

# Auxiliary Cox checks (overall 0-12m, piecewise 0-1m vs 1-12m, Schoenfeld PH test)
fit_all <- coxph(Surv(time, event) ~ arm, data = w5)
s_all <- summary(fit_all)
zph <- cox.zph(fit_all)

w5_0_1 <- w5
w5_0_1$ev_w <- as.integer(w5_0_1$event == 1 & w5_0_1$time <= 1.0)
w5_0_1$t_w  <- pmin(w5_0_1$time, 1.0)
fit_0_1 <- coxph(Surv(t_w, ev_w) ~ arm, data = w5_0_1)
s_0_1 <- summary(fit_0_1)

w5_1_12 <- subset(w5, time > 1.0)
w5_1_12$t_w <- w5_1_12$time - 1.0
fit_1_12 <- coxph(Surv(t_w, event) ~ arm, data = w5_1_12)
s_1_12 <- summary(fit_1_12)

white5_out <- list(
  rmst2_tau12 = list(
    tau_months = 12,
    rmst_cem_months = rnd(arm1_m["Est."], 4),
    rmst_cem_ci_months = c(rnd(arm1_m["lower .95"], 4), rnd(arm1_m["upper .95"], 4)),
    rmst_unc_months = rnd(arm0_m["Est."], 4),
    rmst_unc_ci_months = c(rnd(arm0_m["lower .95"], 4), rnd(arm0_m["upper .95"], 4)),
    rmst_cem_days = rnd(arm1_m["Est."] * 30.4375, 2),
    rmst_unc_days = rnd(arm0_m["Est."] * 30.4375, 2),
    drmst_months = rnd(diff_m["Est."], 4),
    drmst_ci_months = c(rnd(diff_m["lower .95"], 4), rnd(diff_m["upper .95"], 4)),
    drmst_days = rnd(diff_m["Est."] * 30.4375, 2),
    drmst_ci_days = c(rnd(diff_m["lower .95"] * 30.4375, 2), rnd(diff_m["upper .95"] * 30.4375, 2)),
    p = rnd(diff_m["p"], 5)
  ),
  rmst2_trajectory = traj,
  cox_overall_0_12m = list(
    hr = rnd(s_all$conf.int[1, 1], 4),
    ci_lo = rnd(s_all$conf.int[1, 3], 4),
    ci_hi = rnd(s_all$conf.int[1, 4], 4),
    p = rnd(s_all$coefficients[1, 5], 5)
  ),
  schoenfeld_zph = list(
    chisq = rnd(zph$table["arm", "chisq"], 3),
    p = rnd(zph$table["arm", "p"], 5)
  ),
  cox_piecewise_0_1m = list(
    events_cem = as.integer(sum(w5_0_1$ev_w[w5_0_1$arm == 1])),
    events_unc = as.integer(sum(w5_0_1$ev_w[w5_0_1$arm == 0])),
    hr = rnd(s_0_1$conf.int[1, 1], 4),
    ci_lo = rnd(s_0_1$conf.int[1, 3], 4),
    ci_hi = rnd(s_0_1$conf.int[1, 4], 4),
    p = rnd(s_0_1$coefficients[1, 5], 5)
  ),
  cox_piecewise_1_12m = list(
    events_cem = as.integer(sum(w5_1_12$event[w5_1_12$arm == 1])),
    events_unc = as.integer(sum(w5_1_12$event[w5_1_12$arm == 0])),
    hr = rnd(s_1_12$conf.int[1, 1], 4),
    ci_lo = rnd(s_1_12$conf.int[1, 3], 4),
    ci_hi = rnd(s_1_12$conf.int[1, 4], 4),
    p = rnd(s_1_12$coefficients[1, 5], 5)
  )
)

final_out <- list(
  r_version = R.version.string,
  metafor_version = as.character(packageVersion("metafor")),
  survRM2_version = as.character(packageVersion("survRM2")),
  survival_version = as.character(packageVersion("survival")),
  track_a = res_a,
  track_b = res_b,
  white5_rmst_and_cox = white5_out
)

write_json(final_out, file.path(res_dir, "r_metafor_rmst_results.json"),
           auto_unbox = TRUE, pretty = TRUE, null = "null")
capture.output(sessionInfo(), file = file.path(ver_dir, "r_session_info.txt"))
cat("R metafor + survRM2 completed successfully.\n")

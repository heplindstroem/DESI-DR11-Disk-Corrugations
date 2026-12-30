import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr, norm
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
import pipeline_config as cfg

OUT_STATS_JSON = os.path.join(cfg.WORK_DIR, "revised_stats_bundle.json")
OUT_MC11_CSV = os.path.join(cfg.WORK_DIR, "MC11_narayanan_benchmark_8gals.csv")
OUT_MC8_BAL_CSV = os.path.join(cfg.WORK_DIR, "MC8_bpx_covariate_balance.csv")
OUT_MC7_BAL_CSV = os.path.join(cfg.WORK_DIR, "MC7_companion_covariate_balance.csv")
HELDOUT_CSV = os.path.join(cfg.WORK_DIR, "validation_heldout_test.csv")

def wilson_ci(k, n, z=1.959963984540054):
    """Exact Wilson score binomial 95% confidence interval (returned as fractions 0..1)."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))

def fit_logistic_or(df_sub, y_col, x_cols, target_col):
    """Fits L2-stabilized logistic regression and returns adjusted OR, 95% CI, p-value, and marginal risk diff."""
    sub = df_sub[[y_col] + x_cols].dropna().copy()
    y = sub[y_col].astype(float).values
    X_raw = sub[x_cols].astype(float).values
    means = X_raw.mean(axis=0)
    stds = np.where(X_raw.std(axis=0) > 1e-8, X_raw.std(axis=0), 1.0)
    t_idx = x_cols.index(target_col)
    means[t_idx] = 0.0
    stds[t_idx] = 1.0
    X = np.column_stack([np.ones(len(y)), (X_raw - means) / stds])
    b_idx = t_idx + 1
    def nll(beta):
        z = np.clip(X @ beta, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return -np.sum(y * np.log(np.maximum(p, 1e-12)) + (1.0 - y) * np.log(np.maximum(1.0 - p, 1e-12))) + 0.05 * np.sum(beta[1:] ** 2)
    res = minimize(nll, np.zeros(X.shape[1]), method="BFGS")
    beta = res.x
    z = np.clip(X @ beta, -25.0, 25.0)
    p = 1.0 / (1.0 + np.exp(-z))
    W = p * (1.0 - p)
    H = (X.T * W) @ X + 0.10 * np.diag([0.0] + [1.0] * (X.shape[1] - 1))
    cov = np.linalg.pinv(H)
    se = float(np.sqrt(max(cov[b_idx, b_idx], 1e-8)))
    b_val = float(beta[b_idx])
    or_val = float(np.exp(b_val))
    or_lo = float(np.exp(b_val - 1.96 * se))
    or_hi = float(np.exp(b_val + 1.96 * se))
    p_val = float(2.0 * (1.0 - norm.cdf(abs(b_val) / se)))
    x1 = np.zeros(X.shape[1]); x1[0] = 1.0; x1[b_idx] = 1.0
    x0 = np.zeros(X.shape[1]); x0[0] = 1.0; x0[b_idx] = 0.0
    rd = float(1.0 / (1.0 + np.exp(-x1 @ beta)) - 1.0 / (1.0 + np.exp(-x0 @ beta)))
    return {
        "N": int(len(y)),
        "events": int(y.sum()),
        "adjusted_OR": round(or_val, 3),
        "OR_95CI_lo": round(or_lo, 3),
        "OR_95CI_hi": round(or_hi, 3),
        "p_value": round(p_val, 4),
        "marginal_risk_diff_pp": round(100.0 * rd, 2),
    }

def matched_controls_effect(df_sub, treat_col, y_col, match_cols, k_nn=2):
    """1:k nearest-neighbor Mahalanobis caliper matching with SMD balance diagnostics."""
    sub = df_sub[[treat_col, y_col] + match_cols].dropna().reset_index(drop=True)
    tr = sub[sub[treat_col] == 1].reset_index(drop=True)
    ct = sub[sub[treat_col] == 0].reset_index(drop=True)
    if len(tr) < 5 or len(ct) < 5:
        return {}, pd.DataFrame()
    mu = sub[match_cols].mean().values
    sd = np.where(sub[match_cols].std().values > 1e-8, sub[match_cols].std().values, 1.0)
    Z_tr = (tr[match_cols].values - mu) / sd
    Z_ct = (ct[match_cols].values - mu) / sd
    dist_mat = cdist(Z_tr, Z_ct, metric="euclidean")
    matched_ct_idx, kept_tr_idx = [], []
    for i in range(len(tr)):
        order = np.argsort(dist_mat[i])
        valid = [j for j in order[:k_nn] if dist_mat[i, j] <= 3.5]
        if valid:
            kept_tr_idx.append(i)
            matched_ct_idx.extend(valid)
    tr_m = tr.iloc[kept_tr_idx]
    ct_m = ct.iloc[matched_ct_idx]
    bal_rows = []
    for c in match_cols:
        s_pool = np.sqrt(0.5 * (tr[c].var() + ct[c].var()))
        smd_pre = (tr[c].mean() - ct[c].mean()) / max(s_pool, 1e-8)
        smd_post = (tr_m[c].mean() - ct_m[c].mean()) / max(s_pool, 1e-8)
        bal_rows.append({"Covariate": c, "Treat_Med": round(float(tr[c].median()), 3), "Ctrl_Med": round(float(ct[c].median()), 3), "SMD_Pre": round(float(smd_pre), 3), "SMD_Post": round(float(smd_post), 3)})
    r_tr = float(tr_m[y_col].mean())
    r_ct = float(ct_m[y_col].mean())
    _, p_f = fisher_exact([[int(tr_m[y_col].sum()), int(len(tr_m) - tr_m[y_col].sum())],
                           [int(ct_m[y_col].sum()), int(len(ct_m) - ct_m[y_col].sum())]])
    return {
        "n_treat_matched": int(len(tr_m)),
        "n_ctrl_matched": int(len(ct_m)),
        "treat_det_rate_pct": round(100.0 * r_tr, 2),
        "ctrl_det_rate_pct": round(100.0 * r_ct, 2),
        "matched_diff_pp": round(100.0 * (r_tr - r_ct), 2),
        "fisher_p": round(float(p_f), 4),
    }, pd.DataFrame(bal_rows)

def partial_spearman(x, y, cov_df):
    """Rank-residual partial Spearman correlation with 1,000-sample bootstrap 95% CI."""
    valid = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(cov_df.values), axis=1)
    xv = pd.Series(x[valid]).rank().values
    yv = pd.Series(y[valid]).rank().values
    C = np.column_stack([np.ones(np.sum(valid)), cov_df.loc[valid].rank().values])
    rx = xv - C @ np.linalg.lstsq(C, xv, rcond=None)[0]
    ry = yv - C @ np.linalg.lstsq(C, yv, rcond=None)[0]
    rho, pval = spearmanr(rx, ry)
    rng = np.random.default_rng(42)
    boots = []
    n = len(rx)
    for _ in range(1000):
        idx = rng.integers(0, n, size=n)
        rb, _ = spearmanr(rx[idx], ry[idx])
        if np.isfinite(rb):
            boots.append(rb)
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) >= 20 else (np.nan, np.nan))
    return {"N": int(n), "rho": round(float(rho), 3), "CI95_lo": round(float(lo), 3), "CI95_hi": round(float(hi), 3), "p": round(float(pval), 4)}
def analyze_mc1_mc6(df, heldout_df):
    """MC1 & MC6: Sample flow, clean-QC rates with Wilson CIs, Grade_C 2x2 audit, QC-missingness, and inverse-completeness prevalence."""
    is_clean = (df["Step3_QC_Flag"] == "OK") & (df["Disk_SNR_z"] >= 10.0)
    clean_df = df[is_clean].copy()
    qc_fail_df = df[~is_clean].copy()
    n_tot = len(df)
    n_clean = len(clean_df)
    n_a = int((clean_df["Wave_Grade"] == "Grade_A").sum())
    n_b = int((clean_df["Wave_Grade"] == "Grade_B").sum())
    n_ab = n_a + n_b
    n_c = int((df["Wave_Grade"] == "Grade_C").sum())
    p_clean, lo_c, hi_c = wilson_ci(n_ab, n_clean)
    p_tot, lo_t, hi_t = wilson_ci(n_ab, n_tot)
    p_cand, lo_ca, hi_ca = wilson_ci(n_ab + n_c, n_tot)
    h_inj = heldout_df[~heldout_df["is_null"]]
    h_null = heldout_df[heldout_df["is_null"]]
    fpr_ab = float(h_null["Detected_AB"].mean())
    d_bins = [0.0, 35.0, 55.0, 100.0]
    c_by_bin = []
    for b0, b1 in zip(d_bins[:-1], d_bins[1:]):
        sub_h = h_inj[(h_inj["dist_mpc"] >= b0) & (h_inj["dist_mpc"] < b1) & (h_inj["Az_true_kpc"] >= 0.075)]
        c_val = float(sub_h["Detected_AB"].mean()) if len(sub_h) > 0 else 0.50
        c_by_bin.append(max(0.20, c_val))
    bin_idx = np.clip(np.digitize(clean_df["Dist_Mpc"].values, d_bins) - 1, 0, len(c_by_bin) - 1)
    comp_per_gal = np.array([c_by_bin[i] for i in bin_idx])
    det_vec = clean_df["Wave_Grade"].isin(["Grade_A", "Grade_B"]).astype(float).values
    rng = np.random.default_rng(2026)
    prev_boots = []
    for _ in range(1000):
        idx = rng.integers(0, n_clean, size=n_clean)
        num = np.sum(np.maximum(0.0, det_vec[idx] - fpr_ab) / comp_per_gal[idx])
        prev_boots.append(num / n_clean)
    prev_med = float(np.median(prev_boots))
    prev_lo, prev_hi = np.percentile(prev_boots, [2.5, 97.5])
    df_qc = df.copy()
    df_qc["qc_pass"] = is_clean.astype(int)
    df_qc["log_D"] = np.log10(np.maximum(df_qc["Dist_Mpc"], 1.0))
    df_qc["log_D25"] = np.log10(np.maximum(df_qc["09_D25_LEDA"], 0.1))
    df_qc["is_bpx"] = (df_qc["BPX_Class"] != "Other").astype(int)
    df_qc["has_comp"] = (df_qc["M6_Companions_100kpc"] > 0).astype(int)
    qc_or_bpx = fit_logistic_or(df_qc, "qc_pass", ["is_bpx", "log_D", "log_D25", "Disk_SNR_z", "has_comp"], "is_bpx")
    return {
        "N_selected": n_tot,
        "N_clean_QC": n_clean,
        "N_QC_flagged": int(len(qc_fail_df)),
        "Grade_A": n_a,
        "Grade_B": n_b,
        "Grade_AB_clean": n_ab,
        "Grade_C_QC_flagged_passing_thresh": n_c,
        "Null_clean": int(n_clean - n_ab),
        "Null_QC_flagged": int(len(qc_fail_df) - n_c),
        "primary_clean_QC_rate_pct": round(100.0 * p_clean, 2),
        "primary_clean_QC_Wilson95_pct": [round(100.0 * lo_c, 2), round(100.0 * hi_c, 2)],
        "full_sample_yield_pct": round(100.0 * p_tot, 2),
        "full_sample_Wilson95_pct": [round(100.0 * lo_t, 2), round(100.0 * hi_t, 2)],
        "candidate_ABC_fraction_pct": round(100.0 * p_cand, 2),
        "completeness_corrected_prevalence_pct": round(100.0 * prev_med, 2),
        "completeness_corrected_95CI_pct": [round(100.0 * prev_lo, 2), round(100.0 * prev_hi, 2)],
        "completeness_by_dist_bin_pct": [round(100.0 * x, 1) for x in c_by_bin],
        "qc_pass_vs_bpx_OR": qc_or_bpx,
    }

def analyze_mc8(df):
    """MC8: Common-aperture BPX vs Non-BPX rates, covariate balance, multivariable logistic OR, matched controls, and tipping point."""
    clean = df[(df["Step3_QC_Flag"] == "OK") & (df["Disk_SNR_z"] >= 10.0)].copy()
    clean["det"] = clean["Wave_Grade"].isin(["Grade_A", "Grade_B"]).astype(int)
    clean["is_bpx"] = (clean["BPX_Class"] != "Other").astype(int)
    clean["log_D"] = np.log10(np.maximum(clean["Dist_Mpc"], 1.0))
    clean["log_D25_kpc"] = np.log10(np.maximum(clean["09_D25_LEDA"] * 60.0 * clean["kpc_per_arcsec"], 0.5))
    clean["has_comp"] = (clean["M6_Companions_100kpc"] > 0).astype(int)
    clean["morph_num"] = pd.to_numeric(clean["06_EC_LEDA"], errors="coerce").fillna(3.0)
    clean["mag_B"] = pd.to_numeric(clean["13_MAG_LEDA"], errors="coerce").fillna(clean["13_MAG_LEDA"].median())
    bpx_sub = clean[clean["is_bpx"] == 1]
    non_sub = clean[clean["is_bpx"] == 0]
    k_b, n_b = int(bpx_sub["det"].sum()), len(bpx_sub)
    k_n, n_n = int(non_sub["det"].sum()), len(non_sub)
    pb, lob, hib = wilson_ci(k_b, n_b)
    pn, lon, hin = wilson_ci(k_n, n_n)
    or_unadj, p_fisher = fisher_exact([[k_b, n_b - k_b], [k_n, n_n - k_n]])
    sens_rin = {}
    for f_in, col_a, col_e in [
        (0.15, "M7_Amp_Rin015_px", "M7_Ext_Rin015"),
        (0.25, "M7_Amp_Rin025_px", "M7_Ext_Rin025"),
        (0.30, "M7_Amp_Rin030_px", "M7_Ext_Rin030"),
        (0.36, "M7_Tractor_Amp_px", "M7_N_Extrema"),
        (0.40, "M7_Amp_Rin040_px", "M7_Ext_Rin040"),
    ]:
        d_f = ((clean[col_a] >= 0.75) & (clean[col_e] >= 3) & (~clean["M7_Is_Warp_Like"].astype(bool))).astype(int)
        rb = float(d_f[clean["is_bpx"] == 1].mean())
        rn = float(d_f[clean["is_bpx"] == 0].mean())
        sens_rin[f"Rin_{f_in:.2f}"] = {"BPX_pct": round(100.0 * rb, 2), "NonBPX_pct": round(100.0 * rn, 2), "rate_ratio": round(rb / max(rn, 1e-5), 3)}
    covs_notype = ["is_bpx", "log_D", "log_D25_kpc", "mag_B", "Calculated_Inclination_deg", "Disk_SNR_z", "has_comp"]
    covs_full = covs_notype + ["morph_num"]
    lr_notype = fit_logistic_or(clean, "det", covs_notype, "is_bpx")
    lr_full = fit_logistic_or(clean, "det", covs_full, "is_bpx")
    match_res, bal_df = matched_controls_effect(clean, "is_bpx", "det", ["log_D", "log_D25_kpc", "mag_B", "morph_num", "Calculated_Inclination_deg", "Disk_SNR_z"], k_nn=2)
    bal_df.to_csv(OUT_MC8_BAL_CSV, index=False)
    tip_add = 0
    while tip_add < 20:
        _, pf = fisher_exact([[k_b + tip_add, n_b - (k_b + tip_add)], [k_n, n_n - k_n]])
        if pf > 0.05:
            break
        tip_add += 1
    rho_sh, p_sh = spearmanr(clean["BPX_Shoulder_Ratio"], clean["det"])
    return {
        "common_aperture_BPX": f"{k_b}/{n_b} ({100.0*pb:.2f}%, Wilson 95% CI {100.0*lob:.2f}-{100.0*hib:.2f}%)",
        "common_aperture_NonBPX": f"{k_n}/{n_n} ({100.0*pn:.2f}%, Wilson 95% CI {100.0*lon:.2f}-{100.0*hin:.2f}%)",
        "unadjusted_OR": round(float(or_unadj), 3),
        "unadjusted_fisher_p": round(float(p_fisher), 4),
        "sensitivity_by_Rin": sens_rin,
        "logistic_adjusted_no_type": lr_notype,
        "logistic_adjusted_with_type": lr_full,
        "matched_controls_1to2": match_res,
        "tipping_point_additional_BPX_detections_for_p_gt_005": int(tip_add),
        "shoulder_ratio_spearman_rho": round(float(rho_sh), 3),
        "shoulder_ratio_spearman_p": round(float(p_sh), 4),
    }
def analyze_mc7(df):
    """MC7: Companion audit, base-rate check, shifted-position contamination, bound/tidal dose-response, logistic OR, and matched controls."""
    clean = df[(df["Step3_QC_Flag"] == "OK") & (df["Disk_SNR_z"] >= 10.0)].copy()
    clean["det"] = clean["Wave_Grade"].isin(["Grade_A", "Grade_B"]).astype(int)
    clean["has_comp"] = (clean["M6_Companions_100kpc"] > 0).astype(int)
    clean["log_D"] = np.log10(np.maximum(clean["Dist_Mpc"], 1.0))
    clean["log_D25_kpc"] = np.log10(np.maximum(clean["09_D25_LEDA"] * 60.0 * clean["kpc_per_arcsec"], 0.5))
    clean["is_bpx"] = (clean["BPX_Class"] != "Other").astype(int)
    clean["morph_num"] = pd.to_numeric(clean["06_EC_LEDA"], errors="coerce").fillna(3.0)
    clean["mag_B"] = pd.to_numeric(clean["13_MAG_LEDA"], errors="coerce").fillna(clean["13_MAG_LEDA"].median())
    per_grade = {}
    for g in ["Grade_A", "Grade_B", "Grade_C", "Null"]:
        sub = df[df["Wave_Grade"] == g]
        kc = int((sub["M6_Companions_100kpc"] > 0).sum())
        nc = len(sub)
        pc, loc, hic = wilson_ci(kc, nc)
        per_grade[g] = f"{kc}/{nc} ({100.0*pc:.1f}%, Wilson 95% CI {100.0*loc:.1f}-{100.0*hic:.1f}%)"
    c1 = clean[clean["has_comp"] == 1]
    c0 = clean[clean["has_comp"] == 0]
    k1, n1 = int(c1["det"].sum()), len(c1)
    k0, n0 = int(c0["det"].sum()), len(c0)
    p1, lo1, hi1 = wilson_ci(k1, n1)
    p0, lo0, hi0 = wilson_ci(k0, n0)
    or_unadj, pf_unadj = fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])
    ra_rad = np.deg2rad(df["24_RA"].values)
    dec_rad = np.deg2rad(df["25_DEC"].values)
    dist_v = df["Dist_Mpc"].values
    cz_v = dist_v * cfg.H0_KMS_MPC
    rng = np.random.default_rng(707)
    shift_fracs = []
    for _ in range(25):
        ang_shift = (0.8 / np.maximum(dist_v, 5.0)) * (180.0 / np.pi)
        phi_s = rng.uniform(0, 2 * np.pi, size=len(df))
        ra_s = np.deg2rad(df["24_RA"].values + ang_shift * np.cos(phi_s) / np.maximum(np.cos(dec_rad), 0.2))
        dec_s = np.deg2rad(df["25_DEC"].values + ang_shift * np.sin(phi_s))
        hits = 0
        for i in range(len(df)):
            cos_sep = np.sin(dec_s[i]) * np.sin(dec_rad) + np.cos(dec_s[i]) * np.cos(dec_rad) * np.cos(ra_s[i] - ra_rad)
            sep_kpc = np.arccos(np.clip(cos_sep, -1.0, 1.0)) * dist_v[i] * 1000.0
            dv = np.abs(cz_v - cz_v[i])
            if np.any((sep_kpc <= 100.0) & (dv <= 500.0)):
                hits += 1
        shift_fracs.append(hits / len(df))
    chance_contam_pct = round(100.0 * float(np.mean(shift_fracs)), 2)
    r25_kpc = 0.5 * clean["09_D25_LEDA"] * 60.0 * clean["kpc_per_arcsec"]
    bound_plaus = ((clean["M6_Companions_100kpc"] > 0) & (clean["M6_Closest_DeltaV_kms"].abs() <= 250.0)).astype(int)
    kb, nb = int(clean.loc[bound_plaus == 1, "det"].sum()), int(bound_plaus.sum())
    pb, lob, hib = wilson_ci(kb, nb)
    not_in_img = clean[(clean["has_comp"] == 0) | (clean["M6_Closest_Sep_kpc"] > 2.0 * r25_kpc)]
    lr_unadj = fit_logistic_or(clean, "det", ["has_comp"], "has_comp")
    lr_size_sn = fit_logistic_or(clean, "det", ["has_comp", "log_D", "log_D25_kpc", "Disk_SNR_z"], "has_comp")
    lr_full = fit_logistic_or(clean, "det", ["has_comp", "log_D", "log_D25_kpc", "mag_B", "morph_num", "Calculated_Inclination_deg", "Disk_SNR_z", "is_bpx"], "has_comp")
    lr_no_inimg = fit_logistic_or(not_in_img, "det", ["has_comp", "log_D", "log_D25_kpc", "Disk_SNR_z", "is_bpx"], "has_comp")
    match_res, bal_df = matched_controls_effect(clean, "has_comp", "det", ["log_D", "log_D25_kpc", "mag_B", "morph_num", "Calculated_Inclination_deg", "Disk_SNR_z", "is_bpx"], k_nn=2)
    bal_df.to_csv(OUT_MC7_BAL_CSV, index=False)
    ncomp_bins = {}
    for lbl, mask in [("N_comp=0", clean["M6_Companions_100kpc"] == 0), ("N_comp=1", clean["M6_Companions_100kpc"] == 1), ("N_comp>=2", clean["M6_Companions_100kpc"] >= 2)]:
        kk, nn = int(clean.loc[mask, "det"].sum()), int(mask.sum())
        pp, llo, hhi = wilson_ci(kk, nn)
        ncomp_bins[lbl] = f"{kk}/{nn} ({100.0*pp:.1f}%, CI {100.0*llo:.1f}-{100.0*hhi:.1f}%)"
    return {
        "companion_by_grade": per_grade,
        "clean_det_rate_with_companion": f"{k1}/{n1} ({100.0*p1:.2f}%, Wilson 95% CI {100.0*lo1:.2f}-{100.0*hi1:.2f}%)",
        "clean_det_rate_isolated": f"{k0}/{n0} ({100.0*p0:.2f}%, Wilson 95% CI {100.0*lo0:.2f}-{100.0*hi0:.2f}%)",
        "isolated_fraction_among_detections_pct": round(100.0 * k0 / max(1, k0 + k1), 1),
        "isolated_base_rate_clean_sample_pct": round(100.0 * n0 / max(1, n0 + n1), 1),
        "unadjusted_OR": round(float(or_unadj), 3),
        "unadjusted_fisher_p": round(float(pf_unadj), 4),
        "shifted_position_chance_alignment_rate_pct": chance_contam_pct,
        "bound_plausible_dv250_rate": f"{kb}/{nb} ({100.0*pb:.2f}%, Wilson 95% CI {100.0*lob:.2f}-{100.0*hib:.2f}%)",
        "logistic_unadjusted": lr_unadj,
        "logistic_dist_size_snr": lr_size_sn,
        "logistic_full": lr_full,
        "logistic_excluding_in_image_companions": lr_no_inimg,
        "matched_controls_1to2": match_res,
        "dose_response_Ncomp": ncomp_bins,
    }

def analyze_mc11(df):
    """MC11: Complete 8-galaxy Narayanan et al. (2020) literature benchmark remeasurement & miss-cause table."""
    lit_specs = [
        ("NGC4302", "NGC 4302", True, 0.293, 3.03, "Optical dust-lane ripple (Narayanan+20)"),
        ("UGC07522", "UGC 07522", True, 0.070, np.nan, "Optical/H I midplane ripple"),
        ("IC2233", "IC 2233", True, 0.200, 7.00, "H I bending mode (~0.1-0.3 kpc, ~7 kpc)"),
        ("NGC4244", "NGC 4244", True, 0.198, 2.86, "Stellar/H I corrugation"),
        ("NGC4607", "NGC 4607", True, 0.200, np.nan, "Optical dust-lane excursion"),
        ("NGC5470", "NGC 5470", True, 0.300, np.nan, "Optical dust-lane excursion"),
        ("IC2531", "IC 2531", False, 0.250, 4.50, "Outside DESI DR11 footprint / inclination"),
        ("NGC5023", "NGC 5023", False, 0.120, 2.50, "Outside DESI DR11 footprint / inclination"),
    ]
    rows = []
    for key_norm, disp_name, in_samp, lit_az, lit_wl, lit_note in lit_specs:
        if not in_samp:
            rows.append({
                "Galaxy": disp_name, "In_Sample": False, "Wave_Grade": "Out_of_Sample",
                "Step3_QC_Flag": "N/A", "Ours_Az_kpc": np.nan, "Ours_Az_Err_kpc": np.nan,
                "Ours_WL_kpc": np.nan, "S_Az": np.nan, "S_MAD": np.nan,
                "Lit_Az_kpc": lit_az, "Lit_WL_kpc": lit_wl, "Az_Ratio": np.nan,
                "Diagnosis_Category": "Out_of_footprint_or_inclination",
            })
            continue
        sub = df[df["03_GALAXY"].astype(str).str.replace(" ", "").str.upper() == key_norm]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        az = float(r["M7_Tractor_Amp_kpc"])
        az_e = float(r["M7_Amp_Err_kpc"])
        wl = float(r["M7_Wavelength_kpc"]) if np.isfinite(r["M7_Wavelength_kpc"]) else np.nan
        g = str(r["Wave_Grade"])
        qc = str(r["Step3_QC_Flag"])
        if g in ("Grade_A", "Grade_B"):
            diag = "Detected_in_main_sample (tracer/definition_attenuation_difference)"
        elif g == "Grade_C":
            diag = f"(a) QC_mask_PA_failure ({qc})"
        else:
            diag = "(d) Smooth_zband_stellar_trace_below_0.75px"
        rows.append({
            "Galaxy": disp_name, "In_Sample": True, "Wave_Grade": g,
            "Step3_QC_Flag": qc, "Ours_Az_kpc": round(az, 4), "Ours_Az_Err_kpc": round(az_e, 4),
            "Ours_WL_kpc": round(wl, 3) if np.isfinite(wl) else np.nan,
            "S_Az": round(float(r["S_Az"]), 2), "S_MAD": round(float(r["S_MAD"]), 2),
            "Lit_Az_kpc": lit_az, "Lit_WL_kpc": lit_wl,
            "Az_Ratio": round(az / lit_az, 3) if lit_az > 0 else np.nan,
            "Diagnosis_Category": diag,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_MC11_CSV, index=False)
    return rows

def analyze_mc13(df):
    """MC13: Partial Spearman ladder for Az-MB and WL-MB + 1,000-trial no-scaling forward simulation."""
    clean = df[(df["Step3_QC_Flag"] == "OK") & (df["Disk_SNR_z"] >= 10.0)].copy()
    clean["log_D"] = np.log10(np.maximum(clean["Dist_Mpc"], 1.0))
    clean["r25_kpc"] = 0.5 * clean["09_D25_LEDA"] * 60.0 * clean["kpc_per_arcsec"]
    clean["log_R25"] = np.log10(np.maximum(clean["r25_kpc"], 0.5))
    clean["log_Az"] = np.log10(np.maximum(clean["M7_Tractor_Amp_kpc"], 1e-4))
    clean["log_Az_over_R25"] = np.log10(np.maximum(clean["M7_Tractor_Amp_kpc"] / np.maximum(clean["r25_kpc"], 0.5), 1e-5))
    clean["M_B"] = pd.to_numeric(clean["13_MAG_LEDA"], errors="coerce") - 5.0 * np.log10(np.maximum(clean["Dist_Mpc"], 0.1) * 1e5)
    det = clean[clean["Wave_Grade"].isin(["Grade_A", "Grade_B"])].copy().reset_index(drop=True)
    r_raw, p_raw = spearmanr(det["M_B"], det["log_Az"], nan_policy="omit")
    p_d = partial_spearman(det["M_B"].values, det["log_Az"].values, det[["log_D"]])
    p_dr = partial_spearman(det["M_B"].values, det["log_Az"].values, det[["log_D", "log_R25"]])
    p_full = partial_spearman(det["M_B"].values, det["log_Az"].values, det[["log_D", "log_R25", "Disk_SNR_z", "Calculated_Inclination_deg"]])
    p_norm_full = partial_spearman(det["M_B"].values, det["log_Az_over_R25"].values, det[["log_D", "log_R25", "Disk_SNR_z", "Calculated_Inclination_deg"]])
    det_wl = det[det["M7_Wavelength_kpc"].notna() & (~det["M7_WL_Unconstrained"].astype(bool))].copy().reset_index(drop=True)
    if len(det_wl) >= 5:
        rw_raw, pw_raw = spearmanr(det_wl["M_B"], np.log10(det_wl["M7_Wavelength_kpc"]))
        pw_full = partial_spearman(det_wl["M_B"].values, np.log10(det_wl["M7_Wavelength_kpc"].values), det_wl[["log_D", "log_R25", "Disk_SNR_z"]])
    else:
        rw_raw, pw_raw, pw_full = np.nan, np.nan, {"N": len(det_wl), "rho": np.nan, "p": np.nan}
    rng = np.random.default_rng(1313)
    px2kpc = clean["Pixscale_Used"].fillna(0.262).values * clean["kpc_per_arcsec"].values
    mb_all = clean["M_B"].values
    snr_all = clean["Disk_SNR_z"].values
    sim_rhos = []
    for _ in range(1000):
        az_intr = 10.0 ** rng.normal(np.log10(0.045), 0.35, size=len(clean))
        noise_kpc = (0.35 / np.sqrt(np.maximum(snr_all, 10.0))) * px2kpc
        az_obs = np.maximum(0.005, az_intr + rng.normal(0.0, noise_kpc))
        amp_px = az_obs / px2kpc
        sel = (amp_px >= 0.75) & np.isfinite(mb_all)
        if np.sum(sel) >= 8:
            rs, _ = spearmanr(mb_all[sel], np.log10(az_obs[sel]))
            if np.isfinite(rs):
                sim_rhos.append(rs)
    sim_med = float(np.median(sim_rhos))
    sim_lo, sim_hi = np.percentile(sim_rhos, [2.5, 97.5])
    p_sim_exceed = float(np.mean(np.abs(sim_rhos) >= abs(r_raw)))
    return {
        "N_detections_with_MB": int(det[["M_B", "log_Az"]].dropna().shape[0]),
        "Az_MB_raw_spearman_rho": round(float(r_raw), 3),
        "Az_MB_raw_p": round(float(p_raw), 4),
        "Az_MB_partial_logD": p_d,
        "Az_MB_partial_logD_logR25": p_dr,
        "Az_MB_partial_full": p_full,
        "Az_over_R25_MB_partial_full": p_norm_full,
        "WL_MB_raw_rho": round(float(rw_raw), 3) if np.isfinite(rw_raw) else None,
        "WL_MB_partial_full": pw_full,
        "no_scaling_sim_raw_rho_median": round(sim_med, 3),
        "no_scaling_sim_raw_rho_95CI": [round(float(sim_lo), 3), round(float(sim_hi), 3)],
        "no_scaling_sim_p_exceed_observed": round(p_sim_exceed, 3),
    }

def main():
    print("==================================================================")
    print("   CONTROLLED POPULATION STATISTICS (MC1 + MC6 + MC7 + MC8 + MC11 + MC13)")
    print("==================================================================\n")
    df = pd.read_csv(cfg.RESULTS_CSV)
    heldout_df = pd.read_csv(HELDOUT_CSV)
    bundle = {
        "MC1_MC6_sample_flow_and_prevalence": analyze_mc1_mc6(df, heldout_df),
        "MC8_BPX_controlled_analysis": analyze_mc8(df),
        "MC7_companion_controlled_analysis": analyze_mc7(df),
        "MC11_narayanan_benchmark": analyze_mc11(df),
        "MC13_luminosity_scaling_controls": analyze_mc13(df),
    }
    with open(OUT_STATS_JSON, "w", encoding="utf-8") as jf:
        json.dump(bundle, jf, indent=2)
    print(json.dumps(bundle, indent=2))
    print(f"\n>>> All Statistical Tables Saved:")
    print(f"    - Master Stats Bundle : {OUT_STATS_JSON}")
    print(f"    - MC11 Benchmark CSV  : {OUT_MC11_CSV}")
    print(f"    - MC8 BPX Balance CSV : {OUT_MC8_BAL_CSV}")
    print(f"    - MC7 Comp Balance CSV: {OUT_MC7_BAL_CSV}")

if __name__ == "__main__":
    main()


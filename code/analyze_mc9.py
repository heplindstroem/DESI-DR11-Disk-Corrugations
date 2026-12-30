import os
import json
import numpy as np
import pandas as pd
import pipeline_config as cfg

OUT_MC9_JSON = os.path.join(cfg.WORK_DIR, "MC9_sample_selection_bundle.json")
OUT_FLOW_CSV = os.path.join(cfg.WORK_DIR, "MC9_sample_flow_table.csv")
OUT_SENS_CSV = os.path.join(cfg.WORK_DIR, "MC9_q0_and_volumelimited_sensitivity.csv")

def wilson_ci(k, n, z=1.959963984540054):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))

def calc_inc_deg(q_arr, q0):
    cos2_i = np.clip((q_arr ** 2 - q0 ** 2) / (1.0 - q0 ** 2), 0.0, 1.0)
    return np.degrees(np.arccos(np.sqrt(cos2_i)))

def type_dependent_q0(morph_series):
    """Haynes & Giovanelli (1984) / Fouque et al. (1990) morphology-dependent intrinsic thickness q0(T)."""
    s = morph_series.fillna("").astype(str).str.strip().str.upper()
    q0 = np.full(len(s), 0.20, dtype=float)
    q0[s.str.contains(r"SA|SAB", regex=True)] = 0.23
    q0[s.str.contains(r"SB|SBC", regex=True)] = 0.18
    q0[s.str.contains(r"SC|SCD|SD|SM|IRR", regex=True)] = 0.13
    return q0

def main():
    print("==================================================================")
    print("   MC9: SAMPLE SELECTION FUNCTION, q0 SENSITIVITY & ROUTE B       ")
    print("==================================================================\n")
    sga = pd.read_csv(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "catalog")), sep="|", low_memory=False)
    sga.columns = [c.strip() for c in sga.columns]
    master_df = pd.read_csv(cfg.MASTER_CATALOG_CSV)
    res_df = pd.read_csv(cfg.RESULTS_CSV)

    n_parent = len(sga)
    q_sga = pd.to_numeric(sga["29_BA"], errors="coerce")
    z_sga = pd.to_numeric(sga["11_Z_LEDA"], errors="coerce")
    d25_sga = pd.to_numeric(sga["09_D25_LEDA"], errors="coerce")
    raw_morph = sga["07_MORPHTYPE"].fillna("").astype(str).str.strip()
    excl_pat = "^(E|S0)".replace("^(E|", "^(?:E|")
    is_early = raw_morph.str.contains(excl_pat, case=False, regex=True)

    # Sequential sample flow (MC9 Sec. 3.1 & MC6 Sec. 3.1)
    m_z = (z_sga > 0) & (z_sga <= 1.20 * (71.6 * cfg.H0_KMS_MPC / 299792.458))
    inc_020 = calc_inc_deg(q_sga, cfg.Q0_INTRINSIC)
    m_inc = m_z & (inc_020 >= cfg.INCLINATION_MIN_DEG)
    m_morph = m_inc & (~is_early)
    m_d25 = m_morph & (d25_sga >= (cfg.D25_MIN_PX * cfg.NATIVE_PIXSCALE / 60.0))

    n_after_z = int(m_z.sum())
    n_after_inc = int(m_inc.sum())
    n_after_morph = int(m_morph.sum())
    n_after_d25 = int(m_d25.sum())
    n_master = len(master_df)
    n_dr11 = len(res_df)
    is_clean = (res_df["Step3_QC_Flag"] == "OK") & (res_df["Disk_SNR_z"] >= 10.0)
    clean_df = res_df[is_clean].copy()
    n_clean = len(clean_df)
    n_det = int(clean_df["Wave_Grade"].isin(["Grade_A", "Grade_B"]).sum())
    n_ga = int((clean_df["Wave_Grade"] == "Grade_A").sum())
    n_gb = int((clean_df["Wave_Grade"] == "Grade_B").sum())
    n_gc = int((res_df["Wave_Grade"] == "Grade_C").sum())

    flow_rows = [
        {"Step": "1. SGA-2020 Parent Catalogue", "Rule": "All entries in SGA-2020 v3.0", "Entering": n_parent, "Removed": 0, "Remaining": n_parent},
        {"Step": "2. Initial Redshift Pre-Filter", "Rule": f"0 < z_LEDA <= {1.20*(71.6 * cfg.H0_KMS_MPC / 299792.458):.5f} (1.2x cap)", "Entering": n_parent, "Removed": n_parent - n_after_z, "Remaining": n_after_z},
        {"Step": "3. Inclination Cut (q0=0.20)", "Rule": "i >= 85.0 deg (q < 0.20 clipped to 90 deg)", "Entering": n_after_z, "Removed": n_after_z - n_after_inc, "Remaining": n_after_inc},
        {"Step": "4. Morphology Cut", "Rule": "Exclude confirmed E / S0 early types", "Entering": n_after_inc, "Removed": n_after_inc - n_after_morph, "Remaining": n_after_morph},
        {"Step": "5. Angular Diameter Cut", "Rule": "D25 >= 0.655 arcmin (150 px at 0.262 arcsec/px)", "Entering": n_after_morph, "Removed": n_after_morph - n_after_d25, "Remaining": n_after_d25},
        {"Step": "6. Distance Waterfall Cap", "Rule": "D <= 71.6 Mpc (Tier 1 CF4 DM -> Tier 2 LEDA flow)", "Entering": n_after_d25, "Removed": n_after_d25 - n_master, "Remaining": n_master},
        {"Step": "7. DESI DR11 Imaging Footprint", "Rule": "Complete g/r/z + Tractor model + IVAR cubes", "Entering": n_master, "Removed": n_master - n_dr11, "Remaining": n_dr11},
        {"Step": "8. Primary Clean-QC Denominator", "Rule": "Step3_QC_Flag == OK & Disk_SNR_z >= 10.0", "Entering": n_dr11, "Removed": n_dr11 - n_clean, "Remaining": n_clean},
        {"Step": "9. Final Graded Outcomes", "Rule": "Grade_A (5) + Grade_B (23) vs Null_clean (450)", "Entering": n_clean, "Removed": 0, "Remaining": n_det},
    ]
    pd.DataFrame(flow_rows).to_csv(OUT_FLOW_CSV, index=False)
    # 2. Empirical selection probability across SGA-2020 parent distance bins (MC9 Sec. 3.2)
    sga_cand = sga[m_z & (~is_early) & (q_sga <= 0.35)].copy()
    sga_cand["d_approx_mpc"] = (pd.to_numeric(sga_cand["11_Z_LEDA"], errors="coerce") * 299792.458) / cfg.H0_KMS_MPC
    sga_cand = sga_cand[(sga_cand["d_approx_mpc"] > 0) & (sga_cand["d_approx_mpc"] <= 71.6)].copy()
    sga_cand["d25_kpc"] = pd.to_numeric(sga_cand["09_D25_LEDA"], errors="coerce") * 60.0 * (sga_cand["d_approx_mpc"] * 1000.0 / 206264.806)
    sga_cand["in_selected"] = sga_cand["01_SGA_ID"].isin(set(res_df["01_SGA_ID"]))
    sel_bins = {}
    for d0, d1 in [(0.0, 20.0), (20.0, 35.0), (35.0, 50.0), (50.0, 71.6)]:
        sub_b = sga_cand[(sga_cand["d_approx_mpc"] > d0) & (sga_cand["d_approx_mpc"] <= d1)]
        ks, ns = int(sub_b["in_selected"].sum()), len(sub_b)
        ps, los, his = wilson_ci(ks, ns)
        d25_floor_kpc = 150.0 * cfg.NATIVE_PIXSCALE * d1 * 1000.0 / 206264.806
        sel_bins[f"{int(d0)}-{int(d1)}Mpc"] = {
            "selected_over_parent_edgeon": f"{ks}/{ns} ({100.0*ps:.1f}%, CI {100.0*los:.1f}-{100.0*his:.1f}%)",
            "D25_floor_at_far_edge_kpc": round(d25_floor_kpc, 2),
            "median_selected_D25_kpc": round(float(sub_b.loc[sub_b["in_selected"], "d25_kpc"].median()), 2) if ks > 0 else None,
        }

    # 3. Intrinsic thickness q0 sensitivity (0.10..0.30 + type-dependent q0(T), MC9 Sec. 5.2)
    q_clean = pd.to_numeric(clean_df["29_BA"], errors="coerce").values
    q0_sens_rows = []
    q0_grid = [
        ("q0=0.10", np.full(len(sga), 0.10), np.full(len(clean_df), 0.10)),
        ("q0=0.15", np.full(len(sga), 0.15), np.full(len(clean_df), 0.15)),
        ("q0=0.20 (Baseline)", np.full(len(sga), 0.20), np.full(len(clean_df), 0.20)),
        ("q0=0.25", np.full(len(sga), 0.25), np.full(len(clean_df), 0.25)),
        ("q0=0.30", np.full(len(sga), 0.30), np.full(len(clean_df), 0.30)),
        ("q0(T) Type-Dependent", type_dependent_q0(sga["07_MORPHTYPE"]), type_dependent_q0(clean_df["07_MORPHTYPE"])),
    ]
    det_clean_vec = clean_df["Wave_Grade"].isin(["Grade_A", "Grade_B"]).values
    for lbl, q0_all, q0_cl in q0_grid:
        inc_all = calc_inc_deg(q_sga.values, q0_all)
        n_par_pass = int((m_z & (~is_early) & m_d25 & (inc_all >= 85.0)).sum())
        inc_cl = calc_inc_deg(q_clean, q0_cl)
        keep_cl = inc_cl >= 85.0
        kd, nd = int(det_clean_vec[keep_cl].sum()), int(keep_cl.sum())
        pd_r, lod, hid = wilson_ci(kd, nd)
        q0_sens_rows.append({
            "Scheme": lbl,
            "SGA_PreCap_N": n_par_pass,
            "CleanQC_Retained_N": nd,
            "CleanQC_Detections": kd,
            "CleanQC_Rate_pct": round(100.0 * pd_r, 2),
            "Wilson_95CI_pct": f"{100.0*lod:.2f}-{100.0*hid:.2f}%",
        })

    # 4. Distance hierarchy provenance & 1,000-trial boundary migration (MC9 Sec. 6.2)
    cf4_clean = int((clean_df["Dist_Source"] == "CF4").sum())
    leda_clean = int((clean_df["Dist_Source"] != "CF4").sum())
    rng = np.random.default_rng(909)
    frac_err = np.where(clean_df["Dist_Source"] == "CF4", 0.08, np.hypot(250.0 / np.maximum(clean_df["Dist_Mpc"] * cfg.H0_KMS_MPC, 500.0), 0.05))
    d_base = clean_df["Dist_Mpc"].values
    d25_arcsec = clean_df["09_D25_LEDA"].values * 60.0
    pix_sc = clean_df["Pixscale_Used"].fillna(cfg.NATIVE_PIXSCALE).values
    d25_px = d25_arcsec / pix_sc
    mig_rates, n_cross_cap = [], []
    for _ in range(1000):
        d_pert = d_base * (1.0 + rng.normal(0.0, frac_err))
        in_cap = d_pert <= 71.6
        n_cross_cap.append(int(np.sum(~in_cap)))
        if np.sum(in_cap) > 10:
            mig_rates.append(float(det_clean_vec[in_cap].mean()))

    # 5. Per-galaxy 0.75 px physical floor curve & Route B volume-limited subsamples (MC9 Sec. 7-8)
    floor_kpc = 0.75 * pix_sc * (d_base * 1000.0 / 206264.806)
    pct_below_200pc_floor = round(100.0 * float(np.mean(floor_kpc <= 0.200)), 1)
    d25_kpc_clean = d25_arcsec * (d_base * 1000.0 / 206264.806)

    route_b_rows = []
    for d_cap in [35.0, 45.0, 55.0, 71.6]:
        min_d25_kpc = 150.0 * cfg.NATIVE_PIXSCALE * d_cap * 1000.0 / 206264.806
        vl_mask = (d_base <= d_cap) & (d25_kpc_clean >= min_d25_kpc)
        kv, nv = int(det_clean_vec[vl_mask].sum()), int(vl_mask.sum())
        pv, lov, hiv = wilson_ci(kv, nv)
        route_b_rows.append({
            "Scheme": f"Route_B_VolLim (D<={d_cap:.1f}Mpc, D25>={min_d25_kpc:.2f}kpc)",
            "SGA_PreCap_N": nv,
            "CleanQC_Retained_N": nv,
            "CleanQC_Detections": kv,
            "CleanQC_Rate_pct": round(100.0 * pv, 2),
            "Wilson_95CI_pct": f"{100.0*lov:.2f}-{100.0*hiv:.2f}%",
        })

    pd.DataFrame(q0_sens_rows + route_b_rows).to_csv(OUT_SENS_CSV, index=False)

    bundle = {
        "sample_flow_summary": flow_rows,
        "empirical_selection_by_distance_bin": sel_bins,
        "q0_inclination_sensitivity": q0_sens_rows,
        "distance_hierarchy_audit": {
            "CF4_clean_N": cf4_clean,
            "LEDA_Flow_clean_N": leda_clean,
            "median_galaxies_crossing_71.6Mpc_under_dist_err": int(np.median(n_cross_cap)),
            "clean_rate_under_dist_perturbation_95CI_pct": [round(100.0 * float(np.percentile(mig_rates, 2.5)), 2), round(100.0 * float(np.percentile(mig_rates, 97.5)), 2)],
        },
        "physical_floor_075px_sensitivity": {
            "median_075px_floor_kpc": round(float(np.median(floor_kpc)), 4),
            "max_075px_floor_at_71.6Mpc_kpc": round(float(np.max(floor_kpc)), 4),
            "pct_clean_sample_with_floor_le_200pc": pct_below_200pc_floor,
        },
        "route_B_volume_limited_subsamples": route_b_rows,
    }
    with open(OUT_MC9_JSON, "w", encoding="utf-8") as jf:
        json.dump(bundle, jf, indent=2)

    print(json.dumps(bundle, indent=2))
    print(f"\n>>> MC9 Outputs Saved:")
    print(f"    - MC9 Bundle JSON      : {OUT_MC9_JSON}")
    print(f"    - Sample Flow CSV      : {OUT_FLOW_CSV}")
    print(f"    - q0 & Route B Sens CSV: {OUT_SENS_CSV}")

if __name__ == "__main__":
    main()


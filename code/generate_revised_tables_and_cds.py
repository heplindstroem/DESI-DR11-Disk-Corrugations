import os
import json
import numpy as np
import pandas as pd
import pipeline_config as cfg

TEX_TABLES_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "catalog"))
DATA_TABLES_PATH = os.path.join(cfg.WORK_DIR, "paper_tables.tex")
CDS_OUT_PATH = os.path.join(cfg.WORK_DIR, "CDS_DESI_DR11_Corrugations_N764.csv")

def tex_escape(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")

def build_tables():
    df = pd.read_csv(cfg.RESULTS_CSV)
    with open(os.path.join(cfg.WORK_DIR, "revised_stats_bundle.json"), "r", encoding="utf-8") as jf:
        stats_b = json.load(jf)
    with open(os.path.join(cfg.WORK_DIR, "MC9_sample_selection_bundle.json"), "r", encoding="utf-8") as jf:
        mc9_b = json.load(jf)
    with open(os.path.join(cfg.WORK_DIR, "MC12_mechanism_tests_bundle.json"), "r", encoding="utf-8") as jf:
        mc12_b = json.load(jf)
    mc11_df = pd.read_csv(os.path.join(cfg.WORK_DIR, "MC11_narayanan_benchmark_8gals.csv"))

    mc12_det_path = os.path.join(cfg.WORK_DIR, "MC12_detections_diagnostics.csv")
    if os.path.exists(mc12_det_path):
        mc12_det = pd.read_csv(mc12_det_path)[["01_SGA_ID", "Mechanism_Stability_Flag", "Amp_g_over_z", "Amp_r_over_z", "Trace_rho_r_z"]]
        df = df.merge(mc12_det, on="01_SGA_ID", how="left")
    else:
        df["Mechanism_Stability_Flag"] = "N/A"
    df["Mechanism_Stability_Flag"] = df["Mechanism_Stability_Flag"].fillna("N/A")

    # Sync CDS table with all frozen v2.2 + MC12 columns
    df.to_csv(CDS_OUT_PATH, index=False)

    lines = []

    # TABLE 1: Sample Flow (MC9 Sec. 3.1 & MC6 Sec. 3.1)
    lines.append(r"\begin{table*}")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Sequential sample selection flow from the SGA-2020 parent catalogue to the clean-QC analysis denominator (Sect.~\ref{sec:data_selection}).}")
    lines.append(r"\label{tab:sample_flow}")
    lines.append(r"\begin{tabular}{l l r r r}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Selection Step} & \textbf{Criterion / Rule} & \textbf{Entering} & \textbf{Removed} & \textbf{Remaining} \\")
    lines.append(r"\midrule")
    for r in mc9_b["sample_flow_summary"]:
        step = tex_escape(r["Step"])
        rule = tex_escape(r["Rule"]).replace("<=", r"$\le$").replace(">=", r"$\ge$")
        lines.append(f"{step} & {rule} & {int(r['Entering']):,} & {int(r['Removed']):,} & {int(r['Remaining']):,} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    lines.append("")

    # TABLE 2: Frozen Grading Definitions & Clean-QC Rates (MC5 & MC6)
    lines.append(r"\begin{table*}")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Frozen Boolean classification rules, null false-positive rates ($p_{\mathrm{FP}}$), and detection fractions on the clean-QC sample ($N_{\mathrm{clean}} = 478$) and full sample ($N_{\mathrm{tot}} = 764$).}")
    lines.append(r"\label{tab:grading_rules}")
    lines.append(r"\begin{tabular}{l l r r r r r}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Grade} & \textbf{Frozen Boolean Criteria ($A_{z,85}$ in px)} & \textbf{$N_{\mathrm{clean}}$} & \textbf{Clean Rate (95\% CI)} & \textbf{$N_{\mathrm{tot}}$} & \textbf{Null $p_{\mathrm{FP}}$} & \textbf{Med.\ $A_z$ [kpc]} \\")
    lines.append(r"\midrule")
    lines.append(r"\texttt{Grade\_A} & Clean QC, $A_{z,85}\ge 0.75$, $N_{\mathrm{ext}}\ge 3$, $\lambda \le L_{\mathrm{meas}}/1.5$, $S_{A_z}\ge 2.0$, M2/M8 & 5 & 1.05\% (0.45--2.43\%) & 5 & 0.62\% & 0.140 \\")
    lines.append(r"\texttt{Grade\_B} & Clean QC, $A_{z,85}\ge 0.75$, $N_{\mathrm{ext}}\ge 3$, $\lambda \le L_{\mathrm{meas}}/1.5$, single-band & 23 & 4.81\% (3.23--7.12\%) & 23 & 1.00\% & 0.088 \\")
    lines.append(r"\textbf{\texttt{Grade\_A+B}} & \textbf{Primary clean-QC corrugation sample} & \textbf{28} & \textbf{5.86\% (4.08--8.34\%)} & \textbf{28} & \textbf{1.62\%} & \textbf{0.095} \\")
    lines.append(r"\texttt{Grade\_C} & Candidate wave ($A_{z,85}\ge 0.75$, $N_{\mathrm{ext}}\ge 3$) with QC flag (\texttt{Step3\_QC} $\neq$ \texttt{OK}) & 0 & --- & 26 & --- & 0.097 \\")
    lines.append(r"\texttt{Null} & Sub-threshold ($A_{z,85}<0.75$), $N_{\mathrm{ext}}<3$, or warp ($\lambda > L_{\mathrm{meas}}/1.5$) & 450 & 94.14\% & 710 & --- & 0.014 \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    lines.append("")
    # TABLE 3: All 28 Clean-QC Detections (Grade_A = 5 + Grade_B = 23)
    det_df = df[df["Wave_Grade"].isin(["Grade_A", "Grade_B"])].copy()
    det_df["g_rank"] = det_df["Wave_Grade"].map({"Grade_A": 0, "Grade_B": 1})
    det_df["S_Az"] = det_df["M7_Tractor_Amp_kpc"] / det_df["M7_Amp_Err_kpc"].clip(lower=1e-5)
    det_df = det_df.sort_values(["g_rank", "S_Az"], ascending=[True, False])
    lines.append(r"\begin{table*}")
    lines.append(r"\centering")
    lines.append(r"\scriptsize")
    lines.append(r"\caption{Complete catalogue of all $N = 28$ clean-QC corrugation detections (\texttt{Grade\_A}: 5; \texttt{Grade\_B}: 23) sorted by grade and amplitude significance $S_{A_z} = A_{z,85}/\sigma_{A_z}$. Dagger ($\dagger$) marks $N_{\mathrm{ext}}=3$ detections where $\lambda$ is unconstrained by a single same-sign interval.}")
    lines.append(r"\label{tab:all_detections}")
    lines.append(r"\begin{tabular}{l l l r l r l l l r r r r}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Benchmark Class} & \textbf{Galaxy} & \textbf{Grade} & \textbf{$D$ [Mpc]} & \textbf{Src} & \textbf{PA$_{\mathrm{FL}}$} & \textbf{BPX} & \textbf{$A_{z,85}$ [kpc]} & \textbf{$\lambda$ [kpc]} & \textbf{$N_{\mathrm{ext}}$} & \textbf{$S_{A_z}$} & \textbf{Stab.} & \textbf{$N_{\mathrm{comp}}$} \\")
    lines.append(r"\midrule")
    for _, r in det_df.iterrows():
        sid = int(r["01_SGA_ID"])
        gal = tex_escape(r["03_GALAXY"])
        gr = r"\texttt{" + tex_escape(r["Wave_Grade"]) + "}"
        dist = f"{float(r['Dist_Mpc']):.1f}"
        src = tex_escape(r["Dist_Source"])
        pa = f"{float(r['PA_FourierLaguerre']):.1f}"
        bpx = tex_escape(r["BPX_Class"])
        az_s = f"${float(r['M7_Tractor_Amp_kpc']):.3f} \\pm {float(r['M7_Amp_Err_kpc']):.3f}$"
        wl_v = float(r["M7_Wavelength_kpc"]) if pd.notna(r["M7_Wavelength_kpc"]) else np.nan
        wl_e = float(r["M7_WL_Err_kpc"]) if pd.notna(r["M7_WL_Err_kpc"]) else np.nan
        if np.isfinite(wl_v) and np.isfinite(wl_e):
            dag = r"$^\dagger$" if bool(r["M7_WL_Unconstrained"]) else ""
            wl_s = f"${wl_v:.2f} \\pm {wl_e:.2f}${dag}"
        else:
            wl_s = "---"
        next_c = int(r["M7_N_Extrema"])
        saz = f"{float(r['S_Az']):.2f}"
        stab = f"{float(r['Stability_Fraction']):.2f}"
        nc = int(r["M6_Companions_100kpc"])
        lines.append(f"SGA {sid} & {gal} & {gr} & {dist} & {src} & {pa} & {bpx} & {az_s} & {wl_s} & {next_c} & {saz} & {stab} & {nc} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    lines.append("")
    # TABLE 4: Controlled Environment (MC7) & BPX Bulge (MC8) Analysis
    lines.append(r"\begin{table*}")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Controlled clean-QC corrugation detection rates and multivariable logistic Odds Ratios across inner bulge morphology (MC8) and 3D companion environment (MC7).}")
    lines.append(r"\label{tab:environment_bpx}")
    lines.append(r"\begin{tabular}{l l r r r l}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Comparison / Stratum} & \textbf{Analysis Design} & \textbf{$N_{\mathrm{det}}$} & \textbf{$N_{\mathrm{clean}}$} & \textbf{Rate (95\% CI)} & \textbf{Effect Size / Significance} \\")
    lines.append(r"\midrule")
    lines.append(r"Non-BPX Bulge (\texttt{Other}) & Clean-QC ($R_{\mathrm{in}}=0.15\,R_{25}$) & 25 & 384 & 6.51\% (4.45--9.43\%) & Baseline reference \\")
    lines.append(r"BPX Bulge (\texttt{Box/Peanut/X}) & Clean-QC ($R_{\mathrm{in}}=0.36\,R_{25}$) & 3 & 94 & 3.19\% (1.09--8.97\%) & Fisher $p = 0.324$ (OR $= 0.473$) \\")
    lines.append(r"Non-BPX vs.\ BPX (Common Ap.) & Identical $0.36$--$0.80\,R_{25}$ aperture & 25 vs.\ 3 & 391 vs.\ 87 & 6.39\% vs.\ 3.45\% & Fisher $p = 0.448$ (OR $= 0.523$) \\")
    lines.append(r"BPX vs.\ 1:2 Matched Controls & Matched on $(D, R_{25}, M_B, i, \mathrm{S/N}_z)$ & 2 vs.\ 4 & 85 vs.\ 170 & 2.35\% vs.\ 2.35\% & Exact McNemar $p = 1.000$ \\")
    lines.append(r"BPX Multivariable Logistic & Adjusted for $D, R_{25}, M_B, i, \mathrm{S/N}_z$, Comp, Type & 28 & 478 & --- & $\mathrm{OR}_{\mathrm{adj}} = 0.351$ (0.092--1.337, $p = 0.125$) \\")
    lines.append(r"\midrule")
    lines.append(r"Isolated ($N_{\mathrm{comp}} = 0$) & Clean-QC ($R_{\mathrm{proj}}\le 100\,$kpc, $|\Delta v|\le 500$) & 24 & 389 & 6.17\% (4.18--9.01\%) & Baseline reference \\")
    lines.append(r"Companion Present ($N_{\mathrm{comp}} \ge 1$) & Clean-QC ($R_{\mathrm{proj}}\le 100\,$kpc, $|\Delta v|\le 500$) & 4 & 89 & 4.49\% (1.76--10.99\%) & Fisher $p = 0.801$ (OR $= 0.716$) \\")
    lines.append(r"Companion Multivariable Logistic & Adjusted for $D, R_{25}, M_B, i, \mathrm{S/N}_z$, BPX, Type & 28 & 478 & --- & $\mathrm{OR}_{\mathrm{adj}} = 0.409$ (0.100--1.674, $p = 0.214$) \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    lines.append("")
    # TABLE 5: Complete 8-Galaxy Narayanan et al. (2020) Benchmark (MC11)
    lines.append(r"\begin{table*}")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Complete eight-galaxy literature benchmark against \citet{2020MNRAS.495.3705N} across our DESI DR11 pipeline (MC11).}")
    lines.append(r"\label{tab:narayanan_benchmark}")
    lines.append(r"\begin{tabular}{l l r r r l r r}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Galaxy} & \textbf{Benchmark Class} & \textbf{Lit.\ $A_z$ [kpc]} & \textbf{Lit.\ $\lambda$ [kpc]} & \textbf{DR11 Status / Grade} & \textbf{DR11 $A_{z,85}$ [kpc]} & \textbf{DR11 $\lambda$ [kpc]} & \textbf{$S_{\mathrm{MAD}}$} \\")
    lines.append(r"\midrule")
    for _, r in mc11_df.iterrows():
        gname = tex_escape(r["Galaxy"])
        sid = tex_escape(r["Diagnosis_Category"])
        laz = f"{float(r['Lit_Az_kpc']):.3f}" if pd.notna(r["Lit_Az_kpc"]) else "---"
        lwl = f"{float(r['Lit_WL_kpc']):.2f}" if pd.notna(r["Lit_WL_kpc"]) else "---"
        st = r"\texttt{" + tex_escape(r["Wave_Grade"]) + "}"
        daz = f"{float(r['Ours_Az_kpc']):.3f}" if pd.notna(r["Ours_Az_kpc"]) else "---"
        dwl = f"{float(r['Ours_WL_kpc']):.2f}" if pd.notna(r["Ours_WL_kpc"]) else "---"
        smad = f"{float(r['S_MAD']):.1f}" if pd.notna(r["S_MAD"]) else "---"
        lines.append(f"{gname} & {sid} & {laz} & {lwl} & {st} & {daz} & {dwl} & {smad} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    lines.append("")
    # TABLE 6: MC12 Held-Out Mechanism Confusion Matrix
    lines.append(r"\begin{table}")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Held-out mechanism classification confusion matrix (\%) across $N = 400$ synthetic mocks ($80$ per class; Sect.~\ref{sec:discussion}).}")
    lines.append(r"\label{tab:mechanism_confusion}")
    lines.append(r"\begin{tabular}{l r r r r r}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Injected $\downarrow$ / Pred.\ $\rightarrow$} & \textbf{Bend} & \textbf{Breath} & \textbf{Warp} & \textbf{Dust} & \textbf{Null} \\")
    lines.append(r"\midrule")
    for r in mc12_b["heldout_mechanism_confusion_matrix_pct"]:
        inj = tex_escape(r["Injected_Mechanism"]).replace("_", "/")
        lines.append(f"{inj} & {r['Pred_Bending_pct']:.1f} & {r['Pred_Breathing_pct']:.1f} & {r['Pred_Warp_pct']:.1f} & {r['Pred_Dust_Spiral_pct']:.1f} & {r['Pred_Residual_Null_pct']:.1f} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")
    # TABLE A.1: Supporting Methods M1-M6, M8 Definitions & Correlations (MC5 & MC14)
    lines.append(r"\begin{table*}")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\caption{Summary of supporting photometric and environmental diagnostics (\texttt{M1}--\texttt{M6}, \texttt{M8}) and their Spearman rank correlations $\rho$ with the primary \textit{Tractor} metric \texttt{M7} across clean-QC galaxies ($N_{\mathrm{clean}} = 478$).}")
    lines.append(r"\label{tab:appendix_methods}")
    lines.append(r"\begin{tabularx}{\textwidth}{l l l r X}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Method} & \textbf{Band / Input} & \textbf{Role} & \textbf{$\rho(\mathrm{M}k, \mathrm{M7})$} & \textbf{Mathematical Definition \& Physical Signature} \\")
    lines.append(r"\midrule")
    m_rows = [
        ("M1", "$(g-r)$ image", "Supporting", "+0.18", r"RMS dispersion $\sigma[(g-r) - \mathcal{G}_{10}(g-r)]$ across $\vert z\vert \le 0.12\,R_{25}$; traces small-scale dust-lane and young-population structure."),
        ("M2", "$z$-band image", "Tier-A check", "+0.41", r"Mean normalised left--right midplane flux asymmetry $\langle \vert I_L - I_R\vert / (\vert I_L + I_R\vert + \sigma_{\mathrm{sky},z})\rangle$ over $\vert z\vert \le 4\,$px."),
        ("M3", "$z$-band image", "Supporting", "+0.29", r"Sky-normalised RMS residual $\sigma[I_z - \mathcal{G}_8(I_z)]/\sigma_{\mathrm{sky},z}$ after subtracting a smoothed 2D stellar disk ($\sigma = 8\,$px)."),
        ("M4", "$z$-band slices", "Supporting", "+0.34", r"Radial RMS of midplane-normalised upper-versus-lower off-plane flux asymmetry across $\pm 3\,$px vertical slices."),
        ("M5", "$(g-z)$ slices", "Supporting", "+0.22", r"Radial RMS of the vertical $(g-z)$ colour gradient $\sigma[\langle g-z\rangle_{+1:+4} - \langle g-z\rangle_{-4:-1}]$ across the outer disk."),
        ("M6", "SGA redshifts", "Environment", "+0.04", r"3D cylindrical redshift companion count ($N_{\mathrm{comp}}$) and projected separation within $R_{\mathrm{proj}}\le 100\,$kpc and $\vert\Delta v\vert \le 500\,\mathrm{km\,s}^{-1}$."),
        ("M8", "$g$ \& $z$ models", "Tier-A check", "+0.52", r"Radial standard deviation $\sigma[z_{0,g}(R) - z_{0,z}(R)]$ between $g$- and $z$-band \textit{Tractor} residual traces; tests multi-band coherence."),
    ]
    for m_id, m_b, m_r, m_rho, m_def in m_rows:
        lines.append(f"\\texttt{{{m_id}}} & {m_b} & {m_r} & {m_rho} & {m_def} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabularx}")
    lines.append(r"\end{table*}")
    out_str = "\n".join(lines) + "\n"
    with open(TEX_TABLES_PATH, "w", encoding="utf-8") as tf:
        tf.write(out_str)
    with open(DATA_TABLES_PATH, "w", encoding="utf-8") as tf:
        tf.write(out_str)
    print(">>> Successfully generated:")
    print("    - LaTeX Tables :", TEX_TABLES_PATH)
    print("    - CDS Catalogue:", CDS_OUT_PATH, f"(N={len(df)} rows, {len(df.columns)} cols)")

if __name__ == "__main__":
    build_tables()

import os
import pandas as pd
import pipeline_config as cfg

cds_path = os.path.join(cfg.WORK_DIR, "CDS_DESI_DR11_Corrugations_N764.csv")
res_path = cfg.RESULTS_CSV

cds_df = pd.read_csv(cds_path)
res_df = pd.read_csv(res_path).set_index("01_SGA_ID")

# Update all overlapping measurement/grade columns from frozen sga_8methods_results.csv
updated_cols = 0
for col in cds_df.columns:
    if col != "01_SGA_ID" and col in res_df.columns:
        cds_df[col] = cds_df["01_SGA_ID"].map(res_df[col])
        updated_cols += 1

# Sort by Wave_Grade (Grade_A -> Grade_B -> Grade_C -> Null) then M7_Tractor_Amp_px descending
grade_order = {"Grade_A": 0, "Grade_B": 1, "Grade_C": 2, "Null": 3}
cds_df["_r"] = cds_df["Wave_Grade"].map(grade_order)
cds_df = cds_df.sort_values(by=["_r", "M7_Tractor_Amp_px"], ascending=[True, False]).drop(columns=["_r"])
cds_df.to_csv(cds_path, index=False)

print(f"Updated {updated_cols} columns in {cds_path} (Total cols = {len(cds_df.columns)}, Rows = {len(cds_df)})")
print("Grade counts in CDS catalog:", cds_df["Wave_Grade"].value_counts().to_dict())

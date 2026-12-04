import os
import sys
import subprocess
from datetime import datetime
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(SCRIPT_DIR, "pipeline_config.py")

if not os.path.exists(CONFIG_PATH):
    print(f"❌ Error: Required configuration file not found at:\n   {CONFIG_PATH}")
    print("\nPlease ensure 'pipeline_config.py' is present in the pipeline directory before running.")
    sys.exit(1)

import pipeline_config as cfg

SUPERVISOR_LOG = os.path.join(cfg.WORK_DIR, "run_supervisor_log.csv")

STEP_SCRIPTS = {
    1: "step1_build_master_sample.py",
    2: "step2_download_dr11_cubes.py",
    3: "step3_preprocess_cube.py",
    4: "step4_run_all_8_methods.py",
    5: "step5_generate_diagnostic_pdf.py",
}


def run_and_stream(script_path, work_dir):
    """Runs a step script, streams live output to console, and captures tail lines on failure."""
    proc = subprocess.Popen(
        [sys.executable, "-u", script_path],
        cwd=work_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    tail_lines = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        clean_line = line.strip()
        if clean_line:
            tail_lines.append(clean_line)
            if len(tail_lines) > 10:
                tail_lines.pop(0)

    proc.wait()
    if proc.returncode == 0:
        return 0, "0 (OK)"

    # Extract the most informative error line from the end of the traceback
    err_reason = "Unknown error"
    for ln in reversed(tail_lines):
        if not ln.startswith("File ") and not ln.startswith("Traceback"):
            err_reason = ln.replace(",", ";")[:120]
            break
    return proc.returncode, f"{proc.returncode} (ERROR: {err_reason})"


def main():
    print("==================================================================")
    print("   DESI DR11 CORRUGATION PIPELINE - RUN SUPERVISOR                ")
    print("==================================================================\n")

    if not os.path.exists(SUPERVISOR_LOG):
        print(f"❌ Error: Control file not found at:\n   {SUPERVISOR_LOG}")
        print("\nPlease create 'run_supervisor_log.csv' with columns:")
        print("   stepno,runit,starttime,endtime,result")
        print("Example:")
        print("   1,X,,,")
        print("   2,,,,")
        print("   3,,,,")
        print("   4,,,,")
        print("   5,,,,")
        sys.exit(1)

    df = pd.read_csv(SUPERVISOR_LOG, dtype=str).fillna("")
    if "result" not in df.columns:
        df["result"] = ""
    df["stepno"] = df["stepno"].astype(int)

    # Pre-flight check: verify all scripts marked 'X' exist before running anything
    missing_scripts = []
    for _, row in df.iterrows():
        step = int(row["stepno"])
        if str(row["runit"]).strip().upper() == "X":
            script_name = STEP_SCRIPTS.get(step)
            if not script_name:
                missing_scripts.append(f"Step {step}: Unknown step number")
                continue
            script_path = os.path.join(cfg.WORK_DIR, script_name)
            if not os.path.exists(script_path):
                missing_scripts.append(f"Step {step}: {script_path}")

    if missing_scripts:
        print("❌ Error: Cannot start pipeline because required script(s) are missing:")
        for item in missing_scripts:
            print(f"   - {item}")
        print("\nPlease place all required step scripts in the working directory and try again.")
        sys.exit(1)

    # Execute verified steps
    for idx, row in df.iterrows():
        step = int(row["stepno"])
        flag = str(row["runit"]).strip().upper()
        script_name = STEP_SCRIPTS.get(step)

        if flag != "X":
            print(f"[Step {step}] Skipped (runit='{row['runit']}') -> {script_name}")
            continue

        script_path = os.path.join(cfg.WORK_DIR, script_name)
        t_start = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        df.at[idx, "starttime"] = t_start
        df.at[idx, "endtime"] = ""
        df.at[idx, "result"] = "RUNNING"
        df.to_csv(SUPERVISOR_LOG, index=False)

        print(f"\n>>> [Step {step}] Starting {script_name} at {t_start}")
        print("------------------------------------------------------------------")

        code, status_text = run_and_stream(script_path, cfg.WORK_DIR)
        t_end = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        df.at[idx, "endtime"] = t_end
        df.at[idx, "result"] = status_text
        df.to_csv(SUPERVISOR_LOG, index=False)

        if code == 0:
            print(f"<<< [Step {step}] Completed {script_name} at {t_end} -> {status_text}\n")
        else:
            print(f"\n❌ [Step {step}] {script_name} failed at {t_end} -> {status_text}")
            print("Halting pipeline so downstream steps do not run on incomplete data.")
            sys.exit(code)

    print("==================================================================")
    print(f"Supervisor finished. Updated log in:\n  {SUPERVISOR_LOG}")


if __name__ == "__main__":
    main()

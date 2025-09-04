#!/usr/bin/env python3
# Updated for detecting abnormal jumps in AirTemp_C

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

EXPECTED = ["Time","Node","AirTemp_C","Door","ElecA_PC1","ElecA_PC2","Illuminance_lx","Window","Office"]
OUT_ORDER = ["datetime","Node","AirTemp_C","ElecA_PC1","ElecA_PC2","Illuminance_lx","Window","Door"]

def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Keep only expected columns (drop any extras). Require all expected to exist.
    missing = [c for c in EXPECTED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df[EXPECTED].copy()

    # Drop 'Office'
    df = df.drop(columns=["Office"])

    # Time -> epoch seconds as 'datetime'
    t = pd.to_datetime(df["Time"], errors="coerce")
    epoch = (t.view("int64") // 10**9).astype("Int64")
    df.insert(0, "datetime", epoch)
    df = df.drop(columns=["Time"])

    # Coerce numeric for measures
    for c in ["AirTemp_C","ElecA_PC1","ElecA_PC2","Illuminance_lx"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # AirTemp_C Outlier Check and Correction (detect jumps)
    temp_diff = df["AirTemp_C"].diff().abs()  # Calculate absolute difference between consecutive values
    threshold = 5  # Threshold for weird jump (e.g., 5°C)
    
    # Flag large jumps in temperature as NaN
    df.loc[temp_diff > threshold, "AirTemp_C"] = pd.NA

    # Door/Window -> {0,1} else NA
    for c in ["Door","Window"]:
        v = pd.to_numeric(df[c], errors="coerce").round()
        df[c] = v.where(v.isin([0,1]), pd.NA).astype("Int64")

    # Bounds then rounding
    # AirTemp_C [-20,60] → 1 dp
    s = df["AirTemp_C"]
    df.loc[~s.between(-20.0, 60.0), "AirTemp_C"] = pd.NA
    df["AirTemp_C"] = pd.to_numeric(df["AirTemp_C"], errors="coerce").round(2)
    # ElecA_* [0,20] → 3 dp
    for c in ["ElecA_PC1","ElecA_PC2"]:
        s = df[c]; df.loc[~s.between(0.0, 20.0), c] = pd.NA
        df[c] = pd.to_numeric(df[c], errors="coerce").round(3)
    # Illuminance [0,150000] → 0 dp
    s = df["Illuminance_lx"]; df.loc[~s.between(0.0, 150000.0), "Illuminance_lx"] = pd.NA
    df["Illuminance_lx"] = pd.to_numeric(df["Illuminance_lx"], errors="coerce").round(2)

    # Drop rows with ANY missing in the kept columns
    df = df.dropna(axis=0, how="any")

    # Final column order
    df = df[OUT_ORDER]
    return df

def process_file(inp: Path, out_dir: Path):
    df = pd.read_csv(inp, low_memory=False)
    cleaned = clean(df)
    outp = out_dir / inp.name
    cleaned.to_csv(outp, index=False)
    return {"file": inp.name, "input_rows": len(df), "output_rows": len(cleaned), "dropped_rows": len(df)-len(cleaned)}

def main():
    ap = argparse.ArgumentParser(description="Clean office CSVs with fixed schema.")
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    in_dir = Path(args.in_dir); out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for p in sorted(in_dir.glob("office_*.csv")):
        result = process_file(p, out_dir)  # Get the result dictionary
        outp = result["file"]
        n = result["output_rows"]
        print(f"Wrote {outp} rows={n}")

if __name__ == "__main__":
    main()

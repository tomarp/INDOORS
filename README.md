# README — From raw `SA_G_*.tsv` to per‑office CSVs

## Quick start
```bash
pip install pandas numpy
python split_by_office_v3.py \
  --in_dir /path/to/raw_tsvs \
  --out_dir /path/to/out_offices \
  --apply_cal
```

Outputs:
- `office_12.csv, office_14.csv, office_15.csv, office_16.csv, office_17.csv, office_18.csv, office_19.csv`
- `assignment_summary.txt`

## Detailed procedure

1) **Collect raw files**  
Place all `SA_G_*.tsv` files in a directory. The script reads the `[Data]` section only.

2) **Run the mapper**  
Use `--apply_cal` to convert channels that look like **volts** to engineering units (99th percentile ≤ 12 V). Already‑scaled channels are preserved.

3) **Office assignment**  
Rules:  
- Fixed: `1A057E0→19`, `1A057E5→17`, `19F798E→15`.  
- Date splits, boundary day to later office:  
  `19F7993: <2019-10-31 → 14; ≥2019-10-31 → 16`  
  `1A00DBE: <2016-10-25 → 12; ≥2016-10-25 → 18`

4) **Variable mapping**  
Each node contributes a defined set of variables. See the table in **METADATA.md §2**. Headers in each `office_*.csv` are the union of variables seen in that office’s contributing nodes.

5) **Units and equations**  
For channels detected as volts, apply:  
\\[ M = c_0 + c_1 V + c_2 V^2 \\]  
Coefficients: Illuminance 200, CO₂ 200, Ta 5, RH 10, Tglobe 1, AirTemp 1, ElecA 1. See **METADATA.md §4**.

6) **Missing values**  
Blanks or non‑parsable tokens become empty cells in CSV. DIOs become 0/1 when possible, else blank.

7) **Repeatability**  
Record script version and Git commit. Keep `assignment_summary.txt` with row counts for change tracking.

## Validation snippets

### A. Check day–night illuminance pattern per office
```python
import pandas as pd
from pathlib import Path

p = Path("/path/to/out_offices")
df = pd.read_csv(p/"office_14.csv", parse_dates=["Time"])
df["hour"] = df["Time"].dt.hour
print(df.groupby("hour")["Illuminance_lx"].median())
```

### B. Spot channels that were converted from volts
```python
import pandas as pd, numpy as np
def looks_like_volts(x):
    v = pd.to_numeric(x, errors="coerce")
    v = v[np.isfinite(v)]
    return (np.percentile(v, 99) <= 12) if len(v) else False

df = pd.read_csv("/path/to/out_offices/office_18.csv")
print({c: looks_like_volts(df[c]) for c in df.columns if c.endswith(("_C","_lx","_ppm","_pct"))})
```

## Known caveats
- Time zone is not embedded; confirm whether `Time` is local or UTC in your deployment logs.
- If any node had on‑node polynomial scaling, do **not** use `--apply_cal`. The script will otherwise detect volts and may double‑scale.
- Outdoor node(s) should be excluded upstream if present.

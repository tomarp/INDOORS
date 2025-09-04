#!/usr/bin/env python3
# split_by_office_v3.py
# Raw SA_G_*.tsv -> per-office CSVs. Robust to blanks. Conditional NI scaling.

import argparse, csv, re
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import numpy as np

# Office mapping (boundary day -> later office)
FIXED_OFFICES = {"1A057E0": 19, "1A057E5": 17, "19F798E": 15}
SPLIT_OFFICES = {
    "19F7993": {"split":"2019-10-31", "left":14, "right":16},
    "1A00DBE": {"split":"2016-10-25", "left":12, "right":18},
}

# Node channel maps; coefficients M = c0 + c1*V + c2*V^2
NODE_DEFS = {
    "19F7993": {"vars":[("AI0","AirTemp_C",0.0,1.0,0.0),("AI1","Illuminance_lx",0.0,200.0,0.0),("AI2","ElecA_PC1",0.0,1.0,0.0),("AI3","ElecA_PC2",0.0,1.0,0.0)], "dio":{"DIO0":"Window","DIO1":"Door"}},
    "1A00DBE": {"vars":[("AI0","AirTemp_C",0.0,1.0,0.0),("AI1","Illuminance_lx",0.0,200.0,0.0),("AI2","ElecA_PC2",0.0,1.0,0.0),("AI3","ElecA_PC1",0.0,1.0,0.0)], "dio":{"DIO0":"Window","DIO1":"Door"}},
    "1A057E0": {"vars":[("AI0","AirTemp_C",0.0,1.0,0.0),("AI1","Illuminance_lx",0.0,200.0,0.0),("AI2","ElecA_PC2",0.0,1.0,0.0),("AI3","ElecA_PC1",0.0,1.0,0.0)], "dio":{"DIO0":"Door","DIO1":"Window"}},
    "1A057E5": {"vars":[("AI0","AirTemp_C",0.0,1.0,0.0),("AI1","Illuminance_lx",0.0,200.0,0.0),("AI2","ElecA_PC2",0.0,1.0,0.0),("AI3","ElecA_PC1",0.0,1.0,0.0)], "dio":{"DIO0":"Door","DIO1":"Window"}},
    "19F798E": {"vars":[("AI0","AirTemp_C",0.0,1.0,0.0),("AI1","Illuminance_lx",0.0,200.0,0.0),("AI2","ElecA_PC2",0.0,1.0,0.0),("AI3","ElecA_PC1",0.0,1.0,0.0)], "dio":{"DIO0":"Door","DIO1":"Window"}},
    "19FD06D": {"vars":[("AI0","CO2_ppm",0.0,200.0,0.0),("AI1","Ta_C",0.0,5.0,0.0),("AI2","RH_pct",0.0,10.0,0.0),("AI3","Tglobe_C",0.0,1.0,0.0)], "dio":{}},
    "1A00DC1": {"vars":[("AI0","CO2_ppm",0.0,200.0,0.0),("AI1","Ta_C",0.0,5.0,0.0),("AI2","RH_pct",0.0,10.0,0.0),("AI3","Tglobe_C",0.0,1.0,0.0)], "dio":{}},
    "1A057DF": {"vars":[("AI0","CO2_ppm",0.0,200.0,0.0),("AI1","Ta_C",0.0,5.0,0.0),("AI2","RH_pct",0.0,10.0,0.0),("AI3","Tglobe_C",0.0,1.0,0.0)], "dio":{}},
}

LINE_RE = re.compile(r"^([0-9A-F]{7})\t(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\t(.+)$")

def safe_float(t):
    if t is None: return np.nan
    s = str(t).strip()
    if s == "" or s.lower() == "nan": return np.nan
    try:
        return float(s)
    except:
        try:
            return float(s.replace(",", "."))
        except:
            return np.nan

def safe_int(t):
    if t is None: return None
    s = str(t).strip()
    if s == "" or s.lower() == "nan": return None
    # allow leading sign
    if re.fullmatch(r"[+-]?\d+", s):
        try: return int(s)
        except: return None
    return None

def assign_office(node: str, ts: str):
    node = node.upper()
    if node in FIXED_OFFICES:
        return FIXED_OFFICES[node]
    if node in SPLIT_OFFICES:
        sp = SPLIT_OFFICES[node]
        split_dt = datetime.fromisoformat(sp["split"] + "T00:00:00")
        t = datetime.fromisoformat(ts)
        return sp["left"] if t < split_dt else sp["right"]
    return None

def looks_like_volts(vals):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0: return False
    return np.percentile(arr, 99) <= 12.0

def parse_file(path: Path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        in_data = False
        for line in f:
            line = line.rstrip("\n")
            if not in_data:
                if line.strip() == "[Data]":
                    in_data = True
                continue
            m = LINE_RE.match(line)
            if not m:
                continue
            node, ts_str, rest = m.groups()
            toks = rest.split("\t")
            # Expect: status1, status2, rssi, AI0..AI3, DIO0..DIO2
            # Build AI with NaN for blanks or missing
            ai = [safe_float(toks[i]) if i < len(toks) else np.nan for i in range(3, 7)]
            # DIO similarly
            dio = [safe_int(toks[i]) if i < len(toks) else None for i in range(7, 10)]
            yield node, ts_str, ai, dio

def main():
    ap = argparse.ArgumentParser(description="Split raw SA_G files into per-office CSVs with robust parsing and conditional scaling.")
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--glob", default="SA_G_*.tsv")
    ap.add_argument("--apply_cal", action="store_true", help="Apply V->units only when channel looks like volts (Q99<=12).")
    ap.add_argument("--include_unmapped", action="store_true", help="Also write office_unknown.csv")
    args = ap.parse_args()

    in_dir = Path(args.in_dir); out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    office_rows = defaultdict(list)
    office_vals = defaultdict(lambda: defaultdict(list))

    # Pass 1: parse and collect
    for p in sorted(in_dir.glob(args.glob)):
        with open(p, "r", encoding="utf-8", errors="ignore") as fh:
            pass  # touch for existence
        for node, ts_str, ai, dio in parse_file(p):
            office = assign_office(node, ts_str)
            if office is None and not args.include_unmapped:
                continue
            office_key = "unknown" if office is None else str(office)
            nd = NODE_DEFS.get(node.upper())
            row = {"Time": ts_str, "Node": node}
            if nd:
                for ai_name, label, *_ in nd["vars"]:
                    idx = int(ai_name[-1]); v = ai[idx]
                    row[label] = v; office_vals[office_key][label].append(v)
                for dio_key, label in nd.get("dio", {}).items():
                    j = int(dio_key[-1]); row[label] = dio[j] if j < len(dio) else None
            else:
                for i in range(4): row[f"AI{i}"] = ai[i]; office_vals[office_key][f"AI{i}"].append(ai[i])
                for j in range(3): row[f"DIO{j}"] = dio[j] if j < len(dio) else None
            office_rows[office_key].append(row)

    # Decide vars needing conversion per office
    needs_cal = defaultdict(set)
    if args.apply_cal:
        for off, varvals in office_vals.items():
            for var, vals in varvals.items():
                if looks_like_volts(vals):
                    needs_cal[off].add(var)

    # Pass 2: write
    wrote_any = False
    for off, rows in office_rows.items():
        if off == "unknown" and not args.include_unmapped:
            continue
        keys = set(); [keys.update(r.keys()) for r in rows]
        base = ["Time","Node"]; others = sorted([k for k in keys if k not in base and k != "Office"])
        outp = out_dir / f"office_{off}.csv"
        with open(outp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(base + others + ["Office"])
            for r in sorted(rows, key=lambda x: x["Time"]):
                out = [r.get("Time",""), r.get("Node","")]
                for k in others:
                    v = r.get(k, "")
                    if args.apply_cal and k in needs_cal[off]:
                        # Apply per-variable coefficient
                        if   k.startswith("Illuminance_lx"): c0,c1,c2 = 0.0,200.0,0.0
                        elif k.startswith("CO2_ppm"):        c0,c1,c2 = 0.0,200.0,0.0
                        elif k.startswith("Ta_C"):           c0,c1,c2 = 0.0,5.0,0.0
                        elif k.startswith("RH_pct"):         c0,c1,c2 = 0.0,10.0,0.0
                        elif k.startswith("Tglobe_C"):       c0,c1,c2 = 0.0,1.0,0.0
                        elif k.startswith("AirTemp_C"):      c0,c1,c2 = 0.0,1.0,0.0
                        elif k.startswith("ElecA_PC"):       c0,c1,c2 = 0.0,1.0,0.0
                        else:                                 c0,c1,c2 = 0.0,1.0,0.0
                        fv = safe_float(v)
                        if np.isfinite(fv):
                            v = c0 + c1*fv + c2*(fv**2)
                    out.append(v)
                out.append(off); w.writerow(out)
        print(f"Wrote {outp} rows={len(rows)} vars={len(others)}"); wrote_any = True

    with open(out_dir/"assignment_summary.txt","w",encoding="utf-8") as f:
        for off, rows in sorted(office_rows.items()):
            f.write(f"office_{off}: {len(rows)} rows\n")
    if not wrote_any:
        print("No office files written. Check mapping rules or --include_unmapped.")

if __name__ == "__main__":
    main()

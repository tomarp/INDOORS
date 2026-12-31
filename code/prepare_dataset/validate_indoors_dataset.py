#!/usr/bin/env python3
"""Check an INDOORS_dataset folder: checksums, structure, time axis, quality flags, dictionary.

Usage:   python validate_indoors_dataset.py <INDOORS_dataset folder>
Needs:   Python 3.10+, numpy, pandas. Exit code 0 when every check passes.
"""
import hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

LIMITS = {"air_temperature_C": (1, 50), "illuminance_lx": (0.5, 2200), "current_1_A": (-0.01, 10.8), "current_2_A": (-0.01, 10.8),
          "co2_ppm": (0, 2100), "relative_humidity_pct": (1, 100), "globe_temperature_C": (1, 60)}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20): h.update(b)
    return h.hexdigest()


def check_file(a):
    root, path, cols = a
    x = pd.read_csv(path); e = []; n = path.name
    def ok(c, m):
        if not c: e.append(f"{n}: {m}")
    ok(list(x.columns) == cols, "columns differ from the data dictionary")
    u = pd.to_datetime(x.timestamp_utc, format="%Y-%m-%dT%H:%M:%SZ")
    ok(u.is_monotonic_increasing and u.is_unique, "timestamps not strictly increasing")
    loc = pd.to_datetime(x.timestamp_local.str[:19]); want = u.dt.tz_localize("UTC").dt.tz_convert("Europe/Rome").dt.tz_localize(None)
    ok((loc == want).all() and ((loc - u).dt.total_seconds() == x.timestamp_local.str[20:22].astype(int) * 3600).all(), "local time wrong")
    ok(x.office_id.nunique() == 1 and f"office_{x.office_id[0]}" in n, "office_id")
    ok(x.clock_flag.isin([0, 1, 2]).all(), "clock_flag")
    ok(x.link_quality.dropna().between(0, 100).all(), "link_quality")
    if "window_open" in x:
        ok((x[["window_open", "door_open"]][x.qc_air_temperature == 2].isna()).all(axis=None), "contact state in a start-up record")
    for q in [c for c in x if c.startswith("qc_")]:
        v = next(c for c in x if c.startswith(q[3:] + "_") and not c.startswith("qc_"))
        ok(x[q].isin(range(5)).all(), f"{q} code"); ok((x[v].isna() == x[q].isin([1, 2])).all(), f"{v}: empty cells do not match {q}")
        lo, hi = LIMITS.get(v, (0, 1)); ok(x[v].dropna().between(lo, hi).all(), f"{v} outside {lo}..{hi}")
        if v in ("window_open", "door_open"): ok(x[v].dropna().isin([0, 1]).all(), v)
    return n, len(x), e


def main(root):
    root = Path(root); err = []
    listed = dict(l.split("  ", 1)[::-1] for l in (root / "checksums_sha256.txt").read_text().splitlines())
    real = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name != ".DS_Store"} - {"checksums_sha256.txt"}
    if set(listed) != real: err.append(f"file list differs: {set(listed) ^ real}")
    err += [f"checksum: {n}" for n in listed if (root / n).exists() and sha(root / n) != listed[n]]
    dd = pd.read_csv(root / "metadata/data_dictionary.csv"); jobs = []
    for p in sorted((root / "data").rglob("*.csv")):
        jobs.append((root, p, dd[dd.table == p.parent.name].column.tolist()))
    for p in sorted([*(root / "metadata").glob("*.csv"), *(root / "validation").glob("*.csv")]):
        if pd.read_csv(p, nrows=5).columns.tolist() != dd[dd.table == p.stem].column.tolist(): err.append(f"{p.name}: columns differ from the data dictionary")
    dp = json.loads((root / "datapackage.json").read_text())["resources"]
    for r in dp:
        if [f["name"] for f in r["schema"]["fields"]] != pd.read_csv(root / r["path"], nrows=5).columns.tolist(): err.append(f"datapackage.json: fields of {r['path']}")
    if {r["path"] for r in dp} != {n for n in real if n.endswith(".csv")}: err.append("datapackage.json does not list every table")
    n = 0
    with ProcessPoolExecutor(5) as ex:
        for name, rows, e in ex.map(check_file, jobs): err += e; n += rows; print(f"{name}: {rows} rows, {'ok' if not e else e}")
    off = pd.read_csv(root / "metadata/offices.csv"); qs = pd.read_csv(root / "metadata/quality_summary.csv")
    first = qs.groupby(["file", "variable"]).records.sum().groupby("file").first()
    if first.sum() != n: err.append("quality_summary.csv does not match the number of rows")
    if off.records.sum() != first[[k for k in first.index if k.startswith("room/")]].sum(): err.append("offices.csv does not match the number of rows")
    print(f"{len(listed)} files, {n} data rows:", "ALL CHECKS PASSED" if not err else "\n".join(["FAILED", *err]))
    return bool(err)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

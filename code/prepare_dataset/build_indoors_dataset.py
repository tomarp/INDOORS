#!/usr/bin/env python3
"""Build the INDOORS dataset (data files and metadata tables) from the gateway log files.

Usage:   python build_indoors_dataset.py --raw <folder with the SA_G_* logs> --out <INDOORS_dataset folder>
Needs:   Python 3.10+, numpy, pandas

Steps
  1. read every log file of the office network (SA_G_*), without the repeated copies
  2. drop hand-typed placeholder rows (2015; recognised by their empty contact fields)
  3. rebuild the time axis: find the periods in which the gateway clock was wrong and correct them
  4. assign the nodes to offices, without the hours in which a node was being moved
  5. set quality flags; remove only values that cannot be measurements
  6. write one file per office, one air-quality file per office with a CO2 node, and the metadata tables
"""
import argparse, hashlib, json, re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- configuration
COPIES = {  # repeated copies of a log that is already read; checked in step 1
    "SA_G_20220108_122316___Check.tsv": "SA_G_20220108_122316.tsv",
    "out/SA_G_20150717_084430.txt": "SA_G_20150717_084430.csv",
    "out/SA_G_20180826_023451.tsv.txt": "SA_G_20180826_023451.tsv",
}
# Files whose name does not give their place in the sequence (name written with the wrong clock)
ORDER_AFTER = {"SA_G_20160210_123713.tsv": "SA_G_20160210_124713.tsv",
               "SA_G_20240314_160216.tsv": "SA_G_20240314_185348.tsv",
               "SA_G_20240314_193904.tsv": "SA_G_20240314_160216.tsv",
               "SA_G_20240314_165527.tsv": "SA_G_20240314_193904.tsv"}
# Clock offsets (recorded minus true, s) that do not follow from a backward step in the log
CLOCK_MANUAL = {  # first recorded time of the segment: (offset, basis)
    "2015-04-24 16:25:12": (3582, "start-up clock; step to the following period, which is one hour behind"),
    "2015-04-24 14:30:30": (-3600, "one hour behind; first daylight is about one hour early on all nodes"),
    "2016-07-20 15:36:10": (4570, "start-up clock; offset of the previous start on the same day"),
    "2024-03-14 18:22:34": (10430, "start-up clock; trend of the offsets and daylight on all nodes"),
    "2024-03-14 18:32:56": (10430, "start-up clock; trend of the offsets and daylight on all nodes"),
    "2024-03-14 18:52:16": (10430, "start-up clock; trend of the offsets and daylight on all nodes"),
    "2024-03-14 18:53:48": (10430, "start-up clock; trend of the offsets and daylight on all nodes"),
    "2024-03-14 19:39:04": (10430, "start-up clock; trend of the offsets and daylight on all nodes"),
}
CLOCK_UNCERTAIN = {"2023-03-10 13:32:40"}   # first recorded time of segments that cannot be decided

# node, office, first and last recorded time (gateway clock, CET), documented occupants
DEPLOY = [("1A00DBE", 12, None, "2016-10-25 10:42", 2), ("19F7993", 14, None, "2019-10-31 16:27", 3),
          ("19F798E", 15, None, None, None), ("19F7993", 16, "2019-10-31 17:18", None, 2),
          ("1A057E5", 17, None, None, None), ("1A00DBE", 18, "2016-10-25 12:52", None, 3),
          ("1A057E0", 19, None, None, None)]
IAQ = {"19FD06D": 16, "1A00DC1": 17, "1A057DF": 18}
# Offices with DIO0 = window and DIO1 = door; all others have DIO0 = door and DIO1 = window. The laboratory notes give the
# first wiring for nodes 19F7993 and 1A00DBE, but this holds only after they were moved to offices 16 and 18. In offices 12 and
# 14 the data show the second wiring, as for the other nodes (technical_validation.py, contact_validation.csv).
WINDOW_FIRST = {16, 18}
VARS = ["air_temperature", "illuminance", "current_1", "current_2", "window", "door"]
COLS = {"air_temperature": "air_temperature_C", "illuminance": "illuminance_lx", "current_1": "current_1_A",
        "current_2": "current_2_A", "window": "window_open", "door": "door_open", "co2": "co2_ppm",
        "relative_humidity": "relative_humidity_pct", "globe_temperature": "globe_temperature_C"}
IAQ_VARS = ["co2", "air_temperature", "relative_humidity", "globe_temperature"]
DECIMALS = {"air_temperature": 3, "illuminance": 2, "current_1": 4, "current_2": 4, "co2": 1,
            "relative_humidity": 2, "globe_temperature": 3}
OK, MISSING, REMOVED, SUSPECT, SATURATED = 0, 1, 2, 3, 4
STUCK_DAYS = 14
DARK_LUX, DARK_DAYS = 20, 5                 # daytime maximum and number of consecutive recorded days
CO2_OFFSET = {16, 17}                        # night values far below outdoor air (about 420 ppm): the whole series is suspect
RAWCOLS = ["file", "line", "node", "t", "ok", "aux", "lqi", "ai0", "ai1", "ai2", "ai3", "status", "dio0", "dio1"]
ROW = re.compile(r"^\W?[0-9A-F]{7}[\t,]")


# ---------------------------------------------------------------- 1. read
def read_log(a):
    root, name = a
    b = (Path(root) / name).read_bytes()
    sep = "," if name.endswith(".csv") else "\t"
    out = []
    for i, l in enumerate(b.decode("utf-8", "replace").splitlines(), 1):
        if ROW.match(l):
            p = [x.strip() for x in l.split(sep)] + [""] * 12
            out.append((name, i, p[0][-7:], *p[1:12]))
    return pd.DataFrame(out, columns=RAWCOLS), dict(file=name, bytes=len(b), sha256=hashlib.sha256(b).hexdigest(), data_rows=len(out))


def read_all(raw):
    names = sorted(str(p.relative_to(raw)) for p in raw.rglob("SA_G_*") if p.suffix in (".tsv", ".csv", ".txt"))
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(read_log, [(raw, n) for n in names], chunksize=8))
    src = pd.DataFrame([i for _, i in res])
    d = pd.concat([x for x, _ in res if len(x)], ignore_index=True)
    d["rec"] = pd.to_datetime(d.t.str.replace(r"T(\d):", r"T0\1:", regex=True), format="%Y-%m-%dT%H:%M:%S")
    for c in RAWCOLS[4:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    key = ["node", "rec"] + RAWCOLS[4:]
    for copy, orig in COPIES.items():                       # a copy may contain only rows of its original
        x, y = d[(d.file == copy) & d.ok.notna()][key], d[d.file == orig][key]
        assert len(x) and len(x.merge(y, on=key)) >= len(x), copy
    src["used"] = np.where(src.file.isin(list(COPIES)), "no", np.where(src.data_rows > 0, "yes", "no"))
    src["note"] = src.file.map({k: f"copy of {v}" for k, v in COPIES.items()}).fillna("")
    src.loc[src.data_rows == 0, "note"] = "contains no records"
    r = d.groupby("file").rec.agg(["min", "max"])
    for c, k in (("first_recorded", "min"), ("last_recorded", "max")):
        src[c] = src.file.map(r[k]).dt.strftime("%Y-%m-%dT%H:%M:%S").fillna("")
    return d[~d.file.isin(list(COPIES))].copy(), src


# ---------------------------------------------------------------- 3. clock
def rebuild_clock(d):
    f = d.groupby("file").rec.first().to_frame("first")
    f["name_time"] = pd.to_datetime(f.index.str.extract(r"(\d{8}_\d{6})")[0].values, format="%Y%m%d_%H%M%S")
    order = f[["first", "name_time"]].min(axis=1).sort_values().index.tolist()
    for a, b in ORDER_AFTER.items():
        order.remove(a); order.insert(order.index(b) + 1, a)
    d["o"] = d.file.map({n: i for i, n in enumerate(order)})
    d = d.sort_values(["o", "line"], kind="stable").reset_index(drop=True)
    s = d.drop_duplicates(["o", "rec"])[["o", "file", "rec"]].reset_index(drop=True)
    dt = s.rec.diff().dt.total_seconds()
    s["seg"] = ((dt < 0) | (dt > 330)).cumsum()
    g = s.groupby("seg").agg(t0=("rec", "first"), t1=("rec", "last"), n=("rec", "size"), first_file=("file", "first"))
    g["step"] = (g.t0.shift(-1) - g.t1).dt.total_seconds()
    cad = s.assign(dt=dt.where(s.seg == s.seg.shift())).groupby("seg").dt.apply(lambda v: v.head(12).median())
    g["next_interval"] = cad.shift(-1).fillna(300)
    g["offset"], g["basis"], g["status"] = 0.0, "", 0
    for i in g.index:
        k = str(g.t0[i])
        if k in CLOCK_MANUAL:
            g.loc[i, ["offset", "basis", "status"]] = [*CLOCK_MANUAL[k], 1]
        elif -10000 < g.step[i] < -2500:
            g.loc[i, ["offset", "basis", "status"]] = [g.next_interval[i] - g.step[i], "start-up clock; backward step at synchronisation", 1]
        elif g.step[i] < 0:
            raise ValueError(f"unexplained backward step after {g.t1[i]}")
        elif k in CLOCK_UNCERTAIN:
            g.loc[i, "status"] = 2
    for i in g.index[::-1][1:]:                              # start-up clock through several restarts
        nx = g.loc[i + 1]
        if g.status[i] == 0 and nx.offset > 0 and nx.t0 - pd.Timedelta(seconds=nx.offset) <= g.t1[i]:
            g.loc[i, ["offset", "basis", "status"]] = [nx.offset, "start-up clock; not synchronised before the next restart", 1]
    s = s.join(g[["offset", "status"]], on="seg")
    s["cet"] = s.rec - pd.to_timedelta(s.offset, unit="s")
    bad = s.cet.diff().dt.total_seconds() <= 0
    assert not bad.any(), s[bad | bad.shift(-1, fill_value=False)].to_string()
    d = d.merge(s[["o", "rec", "cet", "status"]].rename(columns={"status": "clock"}), on=["o", "rec"], how="left")
    c = g[g.status > 0]
    tab = pd.DataFrame({"first_recorded": c.t0, "last_recorded": c.t1, "scans": c.n, "clock_flag": c.status.astype(int),
                        "offset_s": c.offset.round().astype(int), "first_true_cet": c.t0 - pd.to_timedelta(c.offset, unit="s"),
                        "last_true_cet": c.t1 - pd.to_timedelta(c.offset, unit="s"),
                        "basis": c.basis.where(c.status == 1, "restart after an outage; not decidable; time kept as recorded")})
    return d, s, tab


# ---------------------------------------------------------------- 5. quality flags
def stuck_open(x, cet):
    v = x[x.notna()]; run = (v != v.shift()).cumsum(); t = cet[v.index]
    days = (t.groupby(run).transform("last") - t.groupby(run).transform("first")).dt.total_seconds() / 86400
    return ((v == 1) & (days >= STUCK_DAYS)).reindex(x.index, fill_value=False)


def dark(L, cet):
    """Days that belong to a run of dark daytimes: blinds closed or sensor covered."""
    day = cet.dt.normalize(); m = L.notna() & cet.dt.hour.between(9, 16)
    g = L[m].groupby(day[m]).agg(["max", "size"]); g = g[g["size"] >= 60]; lo = g["max"] < DARK_LUX
    n = lo.groupby((lo != lo.shift()).cumsum()).transform("size")
    return L.notna() & day.isin(g.index[lo & (n >= DARK_DAYS)])


def spikes(x, cet, k=3.0):
    v = x[x.notna()]; t = cet[v.index]; a, b = v - v.shift(), v - v.shift(-1)
    near = (t.diff() <= pd.Timedelta(minutes=15)) & (-t.diff(-1) <= pd.Timedelta(minutes=15))
    return (near & (a.abs() > k) & (b.abs() > k) & (np.sign(a) == np.sign(b))).reindex(x.index, fill_value=False)


def flag(q, mask, code):
    q[mask & (q == OK)] = code


def finish(d, names, data, q):
    out = pd.DataFrame({"cet": d.cet, "office_id": d.office})
    for v in names:
        x = data[v].where(~q[v].isin([MISSING, REMOVED]))
        out[COLS[v]] = x.astype("Int8") if v in ("window", "door") else x.round(DECIMALS[v])
    out["link_quality"] = d.lqi.where(d.live).astype("Int16")
    for v in names:
        out["qc_" + v] = q[v].astype("int8")
    out["clock_flag"] = d.clock.astype("int8")
    return out.sort_values("cet").reset_index(drop=True)


def room(d):
    w, o = ("dio0", "dio1") if d.office.iloc[0] in WINDOW_FIRST else ("dio1", "dio0")
    data = {"air_temperature": d.ai0, "illuminance": d.ai1, "current_1": d.ai2, "current_2": d.ai3, "window": d[w], "door": d[o]}
    data = {k: v.where(d.live) for k, v in data.items()}
    q = {k: v.isna().astype("int8") * MISSING for k, v in data.items()}
    T, L = data["air_temperature"], data["illuminance"]
    flag(q["air_temperature"], (T < 1) | (T > 50), REMOVED)
    flag(q["air_temperature"], spikes(T.where(q["air_temperature"] == OK), d.cet), SUSPECT)
    flag(q["illuminance"], L < 0.5, REMOVED)
    flag(q["illuminance"], L > 2100, SATURATED)
    flag(q["illuminance"], dark(L, d.cet), SUSPECT)
    for c in ("current_1", "current_2"):
        flag(q[c], data[c] > 10.8, REMOVED)
        flag(q[c], data[c] >= 5, SUSPECT)
    start = (T < 1) | (T > 50)                               # the node has just joined: the contacts are not read yet and stand at 0
    for c in ("window", "door"):
        flag(q[c], start, REMOVED)
        flag(q[c], stuck_open(data[c].where(~start), d.cet), SUSPECT)
    return finish(d, VARS, data, q)


def air(d, ref):
    data = {"co2": d.ai0, "air_temperature": d.ai1, "relative_humidity": d.ai2, "globe_temperature": d.ai3}
    data = {k: v.where(d.live) for k, v in data.items()}
    q = {k: v.isna().astype("int8") * MISSING for k, v in data.items()}
    T, G = data["air_temperature"], data["globe_temperature"]
    flag(q["co2"], (data["co2"] <= 0) | (data["co2"] > 2100), REMOVED)
    if d.office.iloc[0] in CO2_OFFSET:
        flag(q["co2"], data["co2"].notna(), SUSPECT)
    flag(q["air_temperature"], (T < 1) | (T > 50), REMOVED)
    flag(q["air_temperature"], spikes(T.where(q["air_temperature"] == OK), d.cet), SUSPECT)
    flag(q["relative_humidity"], (data["relative_humidity"] < 1) | (data["relative_humidity"] > 100), REMOVED)
    r = T.where(q["air_temperature"] == OK)
    r = r.fillna(d.cet.map(ref))                             # air temperature of the room node when the own sensor failed
    flag(q["globe_temperature"], (G < 1) | (G > 60) | ((G - r).abs() > 10), REMOVED)
    flag(q["globe_temperature"], r.isna(), SUSPECT)
    return finish(d, IAQ_VARS, data, q)


# ---------------------------------------------------------------- 6. write
def iso(cet):
    utc = (cet - pd.Timedelta(hours=1)).dt.tz_localize("UTC"); loc = utc.dt.tz_convert("Europe/Rome").dt.tz_localize(None)
    u = np.datetime_as_string(utc.dt.tz_localize(None).values.astype("datetime64[s]")).astype(object) + "Z"
    summer = (loc - utc.dt.tz_localize(None)).dt.total_seconds().values == 7200
    return u, np.datetime_as_string(loc.values.astype("datetime64[s]")).astype(object) + np.where(summer, "+02:00", "+01:00").astype(object)


def write(a):
    x, path = a
    path.parent.mkdir(parents=True, exist_ok=True)
    u, l = iso(x.cet); y = x.drop(columns="cet"); y.insert(0, "timestamp_utc", u); y.insert(1, "timestamp_local", l)
    y.to_csv(path, index=False, lineterminator="\n")
    return path.name


def main():
    p = argparse.ArgumentParser(); p.add_argument("--raw", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); out, meta = a.out, a.out / "metadata"
    meta.mkdir(parents=True, exist_ok=True)
    d, src = read_all(a.raw)
    st = {"log_files": len(src), "log_files_used": int((src.used == "yes").sum()), "rows_read": len(d)}
    fill = d.status.isna(); st["placeholder_rows_dropped"] = int(fill.sum()); assert d.loc[fill, ["lqi", "ai0", "dio0", "dio1"]].isna().all(axis=None) and set(d.loc[fill, "rec"].dt.year) == {2015}
    d = d[~fill]
    d, scans, clock = rebuild_clock(d)
    st["scans"] = len(scans); st["scans_clock_corrected"] = int((scans.status == 1).sum())
    assert not d.duplicated(["node", "cet"]).any()
    default = (d.ok == 1) & (d.status == 0)                  # start-up record: the gateway writes 0 before the node reports
    st["startup_default_rows"] = int(default.sum()); d["live"] = (d.ok == 1) & ~default
    files, off = {}, []
    for node, office, t0, t1, n in DEPLOY:
        x = d[(d.node == node) & (d.cet >= pd.Timestamp(t0 or "2000")) & (d.cet <= pd.Timestamp(t1 or "2100"))].assign(office=office).reset_index(drop=True)
        files[f"room/office_{office}.csv"] = room(x)
        off.append((office, node, n, x))
    for node, office in IAQ.items():
        m = files[f"room/office_{office}.csv"]; ref = m[m.qc_air_temperature == OK].set_index("cet").air_temperature_C
        files[f"air_quality/office_{office}_air_quality.csv"] = air(d[d.node == node].assign(office=office).reset_index(drop=True), ref)
    used = {n for n, *_ in DEPLOY} | set(IAQ)
    st["rows_other_nodes"] = int((~d.node.isin(used)).sum()); st["rows_room"] = sum(len(v) for k, v in files.items() if k[0] == "r")
    st["rows_air_quality"] = sum(len(v) for k, v in files.items() if k[0] == "a")
    st["rows_in_transit"] = int(d.node.isin(used).sum()) - st["rows_room"] - st["rows_air_quality"]
    with ProcessPoolExecutor(5) as ex:
        list(ex.map(write, [(v, out / "data" / k) for k, v in files.items()]))

    # ---- metadata tables computed from the data
    T = lambda s: s.strftime("%Y-%m-%dT%H:%M:%S+01:00")
    rows = []
    for office, node, n, x in off:
        live = x[x.live]; b = live.cet.dt.floor("5min").nunique(); tot = (x.cet.max() - x.cet.min()) / pd.Timedelta(minutes=5) + 1
        rows.append((office, n or "", node, T(x.cet.min()), T(x.cet.max()), len(x), len(live), round(100 * b / tot, 1),
                     next((k for k, v in IAQ.items() if v == office), "")))
    pd.DataFrame(rows, columns=["office_id", "occupants_documented", "room_node", "first_record", "last_record", "records",
                 "records_with_data", "coverage_pct", "air_quality_node"]).to_csv(meta / "offices.csv", index=False)
    qs = []
    for k, x in files.items():
        for v in [c[3:] for c in x if c.startswith("qc_")]:
            c = pd.crosstab(x.cet.dt.year, x["qc_" + v]).reindex(columns=range(5), fill_value=0)
            val = x[COLS[v]].astype(float); g = val.groupby(x.cet.dt.year)
            for y, r in c.iterrows():
                s = g.get_group(y)
                qs.append((k, COLS[v], y, r.sum(), *r, round(100 * (r.sum() - r[1] - r[2]) / r.sum(), 1), *[round(float(z), 3) if z == z else "" for z in (s.min(), s.median(), s.mean(), s.max())]))
    pd.DataFrame(qs, columns=["file", "variable", "year", "records", "valid", "missing", "removed", "suspect", "saturated",
                 "values_present_pct", "min", "median", "mean", "max"]).to_csv(meta / "quality_summary.csv", index=False)
    for c in ("first_recorded", "last_recorded"): clock[c] = clock[c].dt.strftime("%Y-%m-%dT%H:%M:%S")
    for c in ("first_true_cet", "last_true_cet"): clock[c] = clock[c].map(T)
    clock.to_csv(meta / "clock_corrections.csv", index=False)
    s = scans.cet.reset_index(drop=True); dt = s.diff().dt.total_seconds(); i = np.flatnonzero(dt > 3600)
    gaps = pd.DataFrame({"last_record_before": [T(s[j - 1]) for j in i], "first_record_after": [T(s[j]) for j in i], "duration_h": (dt.iloc[i].values / 3600).round(2)})
    gaps.to_csv(meta / "gateway_outages.csv", index=False)
    iv = dt.where(dt <= 330).round(-1).clip(lower=5); iv = iv.where(iv.isin([10, 60]) , np.where(dt <= 7, 5, 300))
    r = (iv != iv.shift()).cumsum(); z = pd.DataFrame({"s": s, "iv": iv, "r": r}).groupby("r").agg(a=("s", "first"), b=("s", "last"), n=("s", "size"), iv=("iv", "first"))
    z = z[(z.iv < 300) & (z.n >= 5)]; m = ((z.a - z.b.shift()) > pd.Timedelta(hours=1)) | (z.iv != z.iv.shift()); z = z.groupby(m.cumsum()).agg(a=("a", "first"), b=("b", "last"), n=("n", "sum"), iv=("iv", "first"))
    pd.DataFrame({"first_record": z.a.map(T), "last_record": z.b.map(T), "interval_s": z.iv.astype(int), "scans": z.n}).to_csv(meta / "fast_sampling_periods.csv", index=False)
    src[["file", "bytes", "sha256", "data_rows", "first_recorded", "last_recorded", "used", "note"]].to_csv(meta / "source_files.csv", index=False)
    st.update(first=str(s.iloc[0]), last=str(s.iloc[-1]), outages=len(gaps), outage_days=round(gaps.duration_h.sum() / 24, 1), files={k: len(v) for k, v in files.items()})
    (meta / "processing_report.json").write_text(json.dumps(st, indent=2) + "\n")
    print(json.dumps(st, indent=1)); print(clock.to_string())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Technical validation of the INDOORS dataset. Uses only the files of the dataset.

Usage:   python technical_validation.py <INDOORS_dataset folder>
Needs:   Python 3.10+, numpy, pandas, matplotlib
Writes   validation/*.csv and validation/*.png in the dataset folder

  availability   share of 5-min intervals with data, per file and month
  clock          first daylight in the offices against the computed sunrise, before and after the time correction
  contacts       temperature and season as evidence for the contact type (window or door) and for the meaning of the states;
                 long runs without any change
  temperature    agreement of each air-quality node with every room node, as evidence for its office
  CO2            night-time level per quarter, as evidence for the offset
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOMS, AIR = (12, 14, 15, 16, 17, 18, 19), (16, 17, 18)
LAT, LON = 43.117, 12.35                                     # Perugia
INK, INK2, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e1e0d9", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.facecolor": "white"})


def load(a):
    root, k = a
    p = root / "data" / (f"air_quality/office_{k[1:]}_air_quality.csv" if k[0] == "q" else f"room/office_{k}.csv")
    x = pd.read_csv(p); u = pd.to_datetime(x.timestamp_utc).dt.tz_localize(None)
    x["cet"] = u + pd.Timedelta(hours=1); x["loc"] = pd.to_datetime(x.timestamp_local.str[:19])
    return k, x.drop(columns=["timestamp_utc", "timestamp_local"])


def valid(x, col, codes=(0,)):
    return x[col].where(x["qc_" + col.rsplit("_", 1)[0]].isin(codes))


# ---------------------------------------------------------------- availability
def availability(D):
    r = []
    for k, x in D.items():
        has = x[x.link_quality.notna()].cet.dt.floor("5min").drop_duplicates()
        n = has.groupby(has.dt.to_period("M")).size()
        for m in pd.period_range("2015-04", "2024-09", freq="M"):
            a, b = max(m.start_time, x.cet.min().floor("5min")), min(m.end_time, x.cet.max())
            if a <= b: r.append((("air_quality/" if k[0] == "q" else "room/") + "office_" + k.strip("q"), str(m), round(100 * n.get(m, 0) / max(1, np.ceil((b - a) / pd.Timedelta(minutes=5))), 1)))
    t = pd.DataFrame(r, columns=["file", "month", "availability_pct"]); t["availability_pct"] = t.availability_pct.clip(upper=100)
    return t


def fig_availability(t, out):
    p = t.pivot(index="file", columns="month", values="availability_pct").reindex([f"room/office_{o}" for o in ROOMS] + [f"air_quality/office_{o}" for o in AIR])
    fig, ax = plt.subplots(figsize=(7.2, 3.1), layout="constrained")
    cm = LinearSegmentedColormap.from_list("b", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"]); cm.set_bad("white")
    im = ax.pcolormesh(np.ma.masked_invalid(p.values), cmap=cm, vmin=0, vmax=100, edgecolors="white", linewidth=.6)
    ax.set_yticks(np.arange(len(p)) + .5, [("Office " if i[0] == "r" else "Air quality, office ") + i.split("_")[-1] for i in p.index]); ax.invert_yaxis()
    c = [i for i, m in enumerate(p.columns) if m.endswith("-01")]; ax.set_xticks([i for i in c], [p.columns[i][:4] for i in c]); ax.tick_params(length=0)
    ax.spines[:].set_visible(False); fig.colorbar(im, ax=ax, label="5-min intervals with data (%)", shrink=.9).outline.set_visible(False)
    ax.set_title("Data availability per month (white: no node in the office)"); fig.savefig(out / "fig_1_availability.png"); plt.close(fig)


# ---------------------------------------------------------------- clock
def sunrise(day):
    """Sunrise in minutes after midnight, UTC+01:00 (NOAA low-accuracy equations)."""
    g = 2 * np.pi / 365 * (day.dayofyear.values - 1)
    eq = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    de = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g); la = np.radians(LAT)
    return 780 - 4 * LON - eq - 4 * np.degrees(np.arccos(np.cos(np.radians(90.833)) / (np.cos(la) * np.cos(de)) - np.tan(la) * np.tan(de)))


def first_light(D):
    r = []
    for o in ROOMS:
        x = D[str(o)][["cet", "illuminance_lx"]].dropna(); day = x.cet.dt.normalize(); mn = (x.cet - day).dt.total_seconds() / 60; ym = x.cet.dt.to_period("M")
        nt = mn.between(60, 180); floor = ym.map(x.illuminance_lx[nt].groupby(ym[nt]).quantile(.2)).astype(float)
        m = mn.between(150, 560) & (x.illuminance_lx > floor + .6); r.append(mn[m].groupby(day[m]).min().rename(o))
    F = pd.concat(r, axis=1).sort_index(); F = F.sub(sunrise(F.index), axis=0)
    return (F - F.median()).median(axis=1)                    # per office relative to its usual delay; median of the offices


def clock(D, root):
    dev = first_light(D); c = pd.read_csv(root / "metadata/clock_corrections.csv"); c = c[c.clock_flag == 1]
    a, b = (pd.to_datetime(c[k]).dt.tz_localize(None) for k in ("first_true_cet", "last_true_cet")); used = pd.Series(False, dev.index); r = []
    for i in c.index:
        d = dev[(dev.index >= a[i].normalize() + pd.Timedelta(hours=0 if a[i].hour < 4 else 24)) & (dev.index <= b[i] - pd.Timedelta(hours=9))]
        used |= (dev.index >= a[i].normalize()) & (dev.index <= b[i].normalize())
        if len(d): r.append((str(a[i].date()), str(b[i].date()), len(d), c.offset_s[i], round(d.median() + c.offset_s[i] / 60, 1), round(d.median(), 1)))
    q = dev[~used]
    t = pd.DataFrame(r, columns=["first_day", "last_day", "mornings", "offset_s", "deviation_as_recorded_min", "deviation_corrected_min"])
    t.loc[len(t)] = (str(q.index[0].date()), str(q.index[-1].date()), len(q), 0, round(q.median(), 1), round(q.median(), 1))
    t.insert(0, "group", ["corrected period"] * len(r) + ["all other days"]); t["iqr_min"] = [""] * len(r) + [round(q.quantile(.75) - q.quantile(.25), 1)]
    return t, c


def fig_clock(t, c, out):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]})
    s = c[c.basis.str.contains("backward step")]; x = pd.to_datetime(s.last_recorded); d = (x - pd.Timestamp("2015-01-01")).dt.total_seconds() / 86400
    ax.scatter(x, s.offset_s / 60, s=22, color=BLUE, edgecolor="white", linewidth=.6, zorder=3)
    for m in ((x > "2015-05-01") & (x < "2016-07-22"), x > "2016-07-22"):
        k = np.polyfit(d[m], s.offset_s[m], 1); e = np.array([d[m].min(), d[m].max()]); res = (s.offset_s[m] - np.polyval(k, d[m])).abs().max()
        ax.plot(pd.Timestamp("2015-01-01") + pd.to_timedelta(e, "D"), np.polyval(k, e) / 60, color=INK2, lw=1, zorder=2)
        early = x[m].max() < pd.Timestamp("2016-07-22"); ax.annotate(f"+{k[0]:.2f} s per day\nlargest residual {res:.0f} s", (pd.Timestamp("2015-03-01") if early else pd.Timestamp("2020-02-01"), 92 if early else 72), color=INK2, fontsize=8, va="bottom")
    ax.set_ylim(40, 175); ax.set_ylabel("Start-up clock ahead of true time (min)"); ax.set_title("a  Offset at each synchronisation"); ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_xticks(pd.to_datetime([f"{y}-01-01" for y in range(2015, 2025, 2)]), range(2015, 2025, 2))
    p = t[t.group == "corrected period"].reset_index(drop=True); y = np.arange(len(p))
    bx.axvline(0, color=INK2, lw=.8); bx.hlines(y, p.deviation_corrected_min, p.deviation_as_recorded_min, color=GRID, lw=2, zorder=1)
    bx.scatter(p.deviation_as_recorded_min, y, s=34, color=ORANGE, edgecolor="white", label="as recorded", zorder=3); bx.scatter(p.deviation_corrected_min, y, s=34, color=BLUE, marker="s", edgecolor="white", label="corrected", zorder=3)
    bx.set_yticks(y, p.first_day); bx.invert_yaxis(); bx.set_xlabel("First daylight, deviation from usual (min)"); bx.set_title("b  Periods with a wrong clock", pad=22)
    bx.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-.02, 1), fontsize=8, handletextpad=.2, borderpad=0); bx.tick_params(length=0); bx.spines["left"].set_visible(False)
    fig.savefig(out / "fig_2_clock.png"); plt.close(fig)


# ---------------------------------------------------------------- contacts
def contacts(D):
    rng = np.random.default_rng(1); r = []
    for o in ROOMS:
        x = D[str(o)]; T = valid(x, "air_temperature_C"); i = x.cet
        cold = i.dt.month.isin((11, 12, 1, 2, 3)); span = (i.shift(-3) - i.shift(3)).between(pd.Timedelta(minutes=25), pd.Timedelta(minutes=35))
        work = (x["loc"].dt.dayofweek < 5) & x["loc"].dt.hour.between(8, 17)
        for c in ("window", "door"):
            v = valid(x, c + "_open"); prev = v.shift(1)
            clean = span & (prev == v.shift(2)) & (prev == v.shift(3)) & (v == v.shift(-1)) & (v == v.shift(-2)) & (v == v.shift(-3)) & (v != prev) & v.notna() & prev.notna()
            dT = T.shift(-3) - T.shift(1); row = [o, c]
            for state in (1, 0):
                z = dT[clean & cold & (v == state)].dropna().values
                ci = np.percentile([np.median(rng.choice(z, len(z))) for _ in range(2000)], (2.5, 97.5))
                row += [len(z), round(np.median(z), 2), round(ci[0], 2), round(ci[1], 2)]
            w, s = v[work & i.dt.month.isin((12, 1, 2))].mean(), v[work & i.dt.month.isin((5, 6, 7, 8, 9))].mean()
            days = v[work].dropna().index; ch = (v != prev) & v.notna() & prev.notna()
            row += [round(100 * w, 1), round(100 * s, 1), round(ch[work].sum() / i[days].dt.normalize().nunique(), 2)]; r.append(row)
    return pd.DataFrame(r, columns=["office_id", "contact", "openings", "dT_opening_K", "dT_opening_ci_low", "dT_opening_ci_high", "closings", "dT_closing_K", "dT_closing_ci_low",
                                    "dT_closing_ci_high", "open_winter_pct", "open_warm_season_pct", "changes_per_workday"])


def constant(D):
    """Long runs without any change: state 1 for 14 days or more (flag 3 in the data), state 0 for 60 days or more (not flagged)."""
    r = []
    for o in ROOMS:
        x = D[str(o)]
        for c in ("window", "door"):
            v = x[c + "_open"].dropna(); run = (v != v.shift()).cumsum(); g = pd.DataFrame({"v": v, "t": x.cet[v.index]}).groupby(run.values).agg(v=("v", "first"), a=("t", "first"), b=("t", "last"))
            d = (g.b - g.a).dt.total_seconds() / 86400; g = g.assign(d=d)[d >= np.where(g.v == 1, 14, 60)]
            r += [(o, c, int(z.v), str(z.a.date()), str(z.b.date()), round(z.d, 1)) for z in g.itertuples()]
    return pd.DataFrame(r, columns=["office_id", "contact", "state", "first_day", "last_day", "days"])


def fig_contacts(t, out):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3), layout="constrained", sharey=True); y = np.arange(len(ROOMS))
    for c, col, mk, dy in (("window", BLUE, "o", -.14), ("door", ORANGE, "s", .14)):
        z = t[t.contact == c]
        for a, k in zip(ax, ("opening", "closing")):
            m = z[f"dT_{k}_K"]; a.errorbar(m, y + dy, xerr=[m - z[f"dT_{k}_ci_low"], z[f"dT_{k}_ci_high"] - m], fmt=mk, ms=6, color=col, mec="white", mew=.6, elinewidth=1.4, label=c)
    for a, k in zip(ax, ("Contact changes to 1", "Contact changes to 0")):
        a.axvline(0, color=INK2, lw=.8, zorder=0); a.set_title(k); a.set_xlabel("Air temperature change in 15–20 min (K)"); a.grid(axis="x", color=GRID, lw=.6); a.tick_params(length=0); a.spines["left"].set_visible(False)
    ax[0].set_yticks(y, [f"Office {o}" for o in ROOMS]); ax[0].invert_yaxis(); ax[0].legend(frameon=False, loc="lower left", fontsize=8)
    fig.savefig(out / "fig_3_contacts.png"); plt.close(fig)


# ---------------------------------------------------------------- temperature and CO2
def temperature(D):
    h = {k: valid(x, "air_temperature_C").groupby(x.cet.dt.floor("h")).mean() for k, x in D.items()}; r = []
    for q in AIR:
        for o in (15, 16, 17, 18, 19):
            j = pd.concat([h[f"q{q}"], h[str(o)]], axis=1, keys=["a", "b"]).dropna(); d = j.a - j.b; s = j.asfreq("h").diff().dropna()
            r.append((q, o, "yes" if q == o else "no", len(j), round(d.median(), 2), round(j.a.corr(j.b), 3), round(s.a.corr(s.b), 3)))
    return pd.DataFrame(r, columns=["air_quality_office", "room_office", "same_office", "hours", "median_difference_K", "r", "r_hourly_changes"])


def co2(D):
    r = []
    for o in AIR:
        x = D[f"q{o}"]; v = valid(x, "co2_ppm", (0, 3)); per = x.cet.dt.to_period("Q"); n = x["loc"].dt.hour.between(2, 4)
        for p, g in v[n].groupby(per[n]):
            if g.notna().sum() >= 200: r.append((o, str(p), int(g.notna().sum()), round(g.median()), round(v[per == p].quantile(.01)), round(v[per == p].quantile(.99))))
    return pd.DataFrame(r, columns=["office_id", "quarter", "night_values", "night_median_ppm", "p01_ppm", "p99_ppm"])


def main(root):
    root = Path(root); out = root / "validation"; out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as ex: D = dict(ex.map(load, [(root, k) for k in [*map(str, ROOMS), *(f"q{o}" for o in AIR)]]))
    a = availability(D); t, c = clock(D, root); k = contacts(D)
    fig_availability(a, out); fig_clock(t, c, out); fig_contacts(k, out)
    for n, x in (("availability_monthly", a), ("clock_validation", t), ("contact_validation", k), ("contact_constant_runs", constant(D)), ("temperature_agreement", temperature(D)), ("co2_night_level", co2(D))):
        x.to_csv(out / f"{n}.csv", index=False)
        print(f"validation/{n}.csv: {len(x)} rows")


if __name__ == "__main__":
    main(sys.argv[1])

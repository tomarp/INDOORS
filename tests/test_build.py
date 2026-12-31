"""Tests of the processing rules with synthetic records. No measurement data are needed.

Run:  python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/prepare_dataset"))
import build_indoors_dataset as b


def records(office, cet, **values):
    """Room records as they reach room(): plausible values unless given."""
    n = len(cet)
    d = pd.DataFrame({"cet": cet, "office": office, "lqi": 80, "live": True, "clock": 0, "ai0": 21.0, "ai1": 300.0,
                      "ai2": 0.3, "ai3": 0.3, "dio0": 0.0, "dio1": 0.0}, index=range(n))
    for k, v in values.items():
        d[k] = v
    return d


def scans(start, n, step="5min"):
    return pd.Series(pd.date_range(start, periods=n, freq=step))


# ---------------------------------------------------------------- clock
@pytest.fixture(autouse=True)
def no_real_files(monkeypatch):
    monkeypatch.setattr(b, "ORDER_AFTER", {})                 # names files of the real archive


def log(file, first, n, offset=0):
    """Scans of one log file; offset: recorded minus true time in seconds."""
    t = scans(first, n) + pd.Timedelta(seconds=offset)
    return pd.DataFrame({"file": file, "line": range(n), "rec": t, "true": scans(first, n)})


def test_startup_clock_is_corrected():
    d = pd.concat([log("SA_G_20170301_000000.tsv", "2017-03-01 00:00", 20),
                   log("SA_G_20170301_060140.tsv", "2017-03-01 05:00", 20, offset=3700),      # restart, clock 3700 s ahead
                   log("SA_G_20170301_064000.tsv", "2017-03-01 06:40", 20)], ignore_index=True)  # synchronised again
    d, s, table = b.rebuild_clock(d)
    assert (d.cet == d.true).all()
    assert list(table.offset_s) == [3700] and list(table.clock_flag) == [1]
    assert (d.clock == np.repeat([0, 1, 0], 20)).all()


def test_correct_clock_is_not_changed():
    d = pd.concat([log("SA_G_20170301_000000.tsv", "2017-03-01 00:00", 20), log("SA_G_20170305_000000.tsv", "2017-03-05 00:00", 20)], ignore_index=True)
    d, s, table = b.rebuild_clock(d)
    assert (d.cet == d.true).all() and table.empty


def test_unexplained_backward_step_stops_the_build():
    d = pd.concat([log("SA_G_20170301_000000.tsv", "2017-03-01 00:00", 20, offset=900), log("SA_G_20170301_014000.tsv", "2017-03-01 01:40", 20)], ignore_index=True)
    with pytest.raises(ValueError, match="unexplained backward step"):
        b.rebuild_clock(d)


def test_utc_and_local_time():
    utc, loc = b.iso(pd.Series(pd.to_datetime(["2017-01-01 12:00:00", "2017-07-01 12:00:00", "2017-03-26 01:59:59", "2017-03-26 02:00:00"])))
    assert list(utc) == ["2017-01-01T11:00:00Z", "2017-07-01T11:00:00Z", "2017-03-26T00:59:59Z", "2017-03-26T01:00:00Z"]
    assert list(loc) == ["2017-01-01T12:00:00+01:00", "2017-07-01T13:00:00+02:00", "2017-03-26T01:59:59+01:00", "2017-03-26T03:00:00+02:00"]


# ---------------------------------------------------------------- window and door
@pytest.mark.parametrize("office, window", [(12, "dio1"), (14, "dio1"), (15, "dio1"), (16, "dio0"), (17, "dio1"), (18, "dio0"), (19, "dio1")])
def test_window_and_door_inputs(office, window):
    door = {"dio0": "dio1", "dio1": "dio0"}[window]
    x = b.room(records(office, scans("2017-03-01", 10), **{window: 1.0, door: 0.0}))
    assert (x.window_open == 1).all() and (x.door_open == 0).all()


def test_contacts_are_removed_until_the_node_has_read_them():
    d = records(15, scans("2017-03-01", 10), dio0=1.0)
    d.loc[4, ["ai0", "dio0"]] = [0.0008, 0.0]                 # first record after the node has joined
    x = b.room(d)
    assert x.qc_door[4] == x.qc_window[4] == x.qc_air_temperature[4] == b.REMOVED
    assert x[["door_open", "window_open", "air_temperature_C"]].loc[4].isna().all()
    assert (x.qc_door.drop(4) == b.OK).all() and (x.door_open.drop(4) == 1).all()


def test_unconnected_contact_is_found_across_a_restart():
    d = records(15, scans("2017-03-01", 20 * 288), dio0=1.0)
    d.loc[10 * 288, ["ai0", "dio0"]] = [0.0008, 0.0]          # the false 0 must not split the run of 20 days
    x = b.room(d)
    assert (x.qc_door.drop(10 * 288) == b.SUSPECT).all() and (x.qc_window.drop(10 * 288) == b.OK).all()


def test_contact_open_for_a_week_is_valid():
    x = b.room(records(15, scans("2017-03-01", 7 * 288), dio0=1.0))
    assert (x.qc_door == b.OK).all()


# ---------------------------------------------------------------- other flags
def test_temperature_flags():
    d = records(15, scans("2017-03-01", 10)); d.loc[3, "ai0"] = 26.0; d.loc[6, "ai0"] = 941.2
    q = b.room(d).qc_air_temperature
    assert q[3] == b.SUSPECT and q[6] == b.REMOVED and (q.drop([3, 6]) == b.OK).all()


def test_covered_light_sensor():
    t = scans("2017-03-01", 10 * 288); day = t.dt.day.values
    light = np.where(t.dt.hour.between(8, 17), 300.0, 1.5); light[(day >= 3) & (day <= 7)] = 1.5
    x = b.room(records(15, t, ai1=light))
    assert (x.qc_illuminance[(day >= 3) & (day <= 7)] == b.SUSPECT).all() and (x.qc_illuminance[(day < 3) | (day > 7)] == b.OK).all()
    assert x.illuminance_lx.notna().all()


def test_saturated_light_and_current_limits():
    d = records(15, scans("2017-03-01", 10)); d.loc[2, "ai1"] = 2185.0; d.loc[3, "ai2"] = 10.95; d.loc[4, "ai3"] = 6.0
    x = b.room(d)
    assert x.qc_illuminance[2] == b.SATURATED and x.illuminance_lx[2] == 2185
    assert x.qc_current_1[3] == b.REMOVED and x.qc_current_2[4] == b.SUSPECT


@pytest.mark.parametrize("office, expected", [(16, b.SUSPECT), (17, b.SUSPECT), (18, b.OK)])
def test_co2_offset_flag(office, expected):
    t = scans("2023-01-10", 10); d = records(office, t, ai0=600.0, ai1=22.0, ai2=40.0, ai3=22.5)
    x = b.air(d, pd.Series(21.0, index=t))
    assert (x.qc_co2 == expected).all() and (x.qc_globe_temperature == b.OK).all()


def test_silent_node_gives_empty_flagged_cells():
    d = records(15, scans("2017-03-01", 5)); d.loc[2, "live"] = False
    x = b.room(d); q = [c for c in x if c.startswith("qc_")]
    assert (x.loc[2, q] == b.MISSING).all() and x.loc[2, "link_quality"] is pd.NA

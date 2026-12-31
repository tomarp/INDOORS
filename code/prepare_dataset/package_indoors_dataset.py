#!/usr/bin/env python3
"""Add the documentation to a built INDOORS_dataset folder and make the files for the upload.

Usage:   python package_indoors_dataset.py --dataset <.../INDOORS_dataset> [--doi 10.5281/zenodo.NNN] [--version 1.0.0]
Needs:   the output of build_indoors_dataset.py; numpy, pandas, matplotlib
Runs technical_validation.py and writes the metadata tables that are typed in by hand, datapackage.json, README.md,
CITATION.cff, CHANGES, LICENSE, code/ and the checksums into the dataset folder, and next to it the zip and README.md.
"""
import argparse, datetime, hashlib, json, shutil, zipfile
from pathlib import Path
import pandas as pd
import technical_validation

HERE = Path(__file__).resolve().parent
TITLE = "INDOORS: INdoor Dataset Of Office Room Sensing, seven university offices, 2015–2024"
AFF = "University of Perugia, Department of Engineering, CIRIAF"
AUTHORS = [("Tomar", "Puneet", "0000-0002-5168-5471", "DataManager", "Data manager"),
           ("Martins Gnecco", "Veronica", "0000-0002-5473-5075", "DataCollector", "Data collector"),
           ("Pigliautile", "Ilaria", "0000-0003-3128-4627", "ProjectManager", "Project manager"),
           ("Pisello", "Anna Laura", "0000-0002-4527-6444", "Supervisor", "Supervisor")]
KEYWORDS = ["indoor environmental quality", "office buildings", "long-term monitoring", "wireless sensor network", "air temperature",
            "illuminance", "electric current", "plug loads", "window opening", "door opening", "occupant behaviour", "CO2",
            "relative humidity", "time series", "building informatics"]

# ---------------------------------------------------------------- metadata tables typed in by hand
TIME = [("timestamp_utc", "string", "", "Time of the gateway scan in UTC, ISO 8601", "YYYY-MM-DDThh:mm:ssZ"),
        ("timestamp_local", "string", "", "The same moment in local civil time (Europe/Rome) with its UTC offset", "+01:00 in winter, +02:00 in summer"),
        ("office_id", "integer", "", "Office", "12, 14, 15, 16, 17, 18, 19")]
TAIL = [("clock_flag", "integer", "", "State of the time stamp", "0 as recorded; 1 corrected (clock_corrections.csv); 2 uncertain")]
LQ = [("link_quality", "integer", "", "Quality of the radio link between node and gateway, as reported by the gateway", "0 to 100")]
QC = "0 valid; 1 missing; 2 removed; 3 suspect; 4 saturated (quality_flags.csv)"
q = lambda *n: [("qc_" + v, "integer", "", f"Quality flag of {c}", QC) for v, c in n]
DICT = {
    "room": TIME + [
        ("air_temperature_C", "decimal", "°C", "Indoor air temperature", "1 to 50"),
        ("illuminance_lx", "decimal", "lx", "Indoor illuminance; reads about 1 to 2 lx in darkness; upper limit about 2180 to 2192 lx", "0.5 to 2192"),
        ("current_1_A", "decimal", "A", "Electric current of the first monitored office circuit (node input AI2), instantaneous", "up to 10.8"),
        ("current_2_A", "decimal", "A", "Electric current of the second monitored office circuit (node input AI3), instantaneous", "up to 10.8"),
        ("window_open", "integer", "", "Window contact", "0 closed; 1 open or contact not connected"),
        ("door_open", "integer", "", "Door contact", "0 closed; 1 open or contact not connected")] + LQ +
        q(("air_temperature", "air_temperature_C"), ("illuminance", "illuminance_lx"), ("current_1", "current_1_A"),
          ("current_2", "current_2_A"), ("window", "window_open"), ("door", "door_open")) + TAIL,
    "air_quality": TIME + [
        ("co2_ppm", "decimal", "ppm", "CO2 concentration; offices 16 and 17 have a negative offset", "0 to 2100"),
        ("air_temperature_C", "decimal", "°C", "Air temperature of the air-quality transmitter", "1 to 50"),
        ("relative_humidity_pct", "decimal", "%", "Relative humidity", "1 to 100"),
        ("globe_temperature_C", "decimal", "°C", "Globe temperature; short valid periods only", "1 to 60")] + LQ +
        q(("co2", "co2_ppm"), ("air_temperature", "air_temperature_C"), ("relative_humidity", "relative_humidity_pct"),
          ("globe_temperature", "globe_temperature_C")) + TAIL,
    "offices": [
        ("office_id", "integer", "", "Office", ""), ("occupants_documented", "integer", "", "Number of people in the laboratory notes; empty if not documented", ""),
        ("room_node", "string", "", "Node of the file in data/room", ""), ("first_record", "string", "", "First record, UTC+01:00", "ISO 8601"),
        ("last_record", "string", "", "Last record, UTC+01:00", "ISO 8601"), ("records", "integer", "", "Rows of the file in data/room", ""),
        ("records_with_data", "integer", "", "Rows in which the node reported", ""),
        ("coverage_pct", "decimal", "%", "Share of all 5-min intervals between first and last record in which the node reported", "0 to 100"),
        ("air_quality_node", "string", "", "Node of the file in data/air_quality; empty if none", "")],
    "sensor_channels": [
        ("node", "string", "", "Serial number of the node", ""), ("office_id", "integer", "", "Office in which the node was", ""), ("input", "string", "", "Input of the node", "AI0 to AI3 analogue, DIO0 and DIO1 digital"),
        ("quantity", "string", "", "Measured quantity", ""), ("folder", "string", "", "Folder of the data file", "room; air_quality"),
        ("column", "string", "", "Column of the data file", ""), ("scaling", "string", "", "Conversion from volt applied by the gateway before logging", ""),
        ("laboratory_note", "string", "", "Label in the laboratory notes", ""), ("basis", "string", "", "Origin of the assignment", "")],
    "deployment_events": [
        ("date", "string", "", "Date, UTC+01:00", "YYYY-MM-DD, or YYYY-MM if the day is not known"), ("office_id", "string", "", "Office or offices; 'all' for the gateway", ""),
        ("node", "string", "", "Node, if one is concerned", ""), ("event", "string", "", "What happened", ""),
        ("effect_on_data", "string", "", "Consequence for the data files", ""), ("source", "string", "", "Origin of the information", "laboratory notes; data")],
    "excluded_data": [("item", "string", "", "Part of the archive that is not in the dataset", ""), ("period", "string", "", "Period", ""),
                      ("rows", "string", "", "Number of rows, if counted", ""), ("reason", "string", "", "Reason", "")],
    "quality_flags": [("code", "integer", "", "Value of the qc_* columns", "0 to 4"), ("name", "string", "", "Name", ""),
                      ("value_kept", "string", "", "Whether the measured value is in the file", "yes; no"), ("applies_to", "string", "", "Variable", ""), ("rule", "string", "", "Condition", "")],
    "quality_summary": [("file", "string", "", "File in data/", ""), ("variable", "string", "", "Column", ""), ("year", "integer", "", "Calendar year, UTC+01:00", ""),
                        ("records", "integer", "", "Rows", ""), ("valid", "integer", "", "Rows with flag 0", ""), ("missing", "integer", "", "Rows with flag 1", ""),
                        ("removed", "integer", "", "Rows with flag 2", ""), ("suspect", "integer", "", "Rows with flag 3", ""), ("saturated", "integer", "", "Rows with flag 4", ""),
                        ("values_present_pct", "decimal", "%", "Share of rows with a value", "0 to 100"), ("min", "decimal", "as variable", "Minimum of the values in the file", ""),
                        ("median", "decimal", "as variable", "Median", ""), ("mean", "decimal", "as variable", "Mean", ""), ("max", "decimal", "as variable", "Maximum", "")],
    "clock_corrections": [("first_recorded", "string", "", "First time stamp of the segment as recorded by the gateway", "ISO 8601"), ("last_recorded", "string", "", "Last time stamp as recorded", "ISO 8601"),
                          ("scans", "integer", "", "Number of gateway scans", ""), ("clock_flag", "integer", "", "clock_flag of these rows in the data files", "1 corrected; 2 uncertain"),
                          ("offset_s", "integer", "s", "Recorded time minus true time; subtracted from the recorded time", ""), ("first_true_cet", "string", "", "First corrected time, UTC+01:00", "ISO 8601"),
                          ("last_true_cet", "string", "", "Last corrected time, UTC+01:00", "ISO 8601"), ("basis", "string", "", "How the offset was found", "")],
    "gateway_outages": [("last_record_before", "string", "", "Last scan before the outage, UTC+01:00", "ISO 8601"), ("first_record_after", "string", "", "First scan after the outage, UTC+01:00", "ISO 8601"),
                        ("duration_h", "decimal", "h", "Length", "more than 1")],
    "fast_sampling_periods": [("first_record", "string", "", "First scan, UTC+01:00", "ISO 8601"), ("last_record", "string", "", "Last scan, UTC+01:00", "ISO 8601"),
                              ("interval_s", "integer", "s", "Logging interval in this period (300 s otherwise)", "5, 10, 60"), ("scans", "integer", "", "Number of scans", "")],
    "source_files": [("file", "string", "", "Log file of the gateway", ""), ("bytes", "integer", "byte", "Size", ""), ("sha256", "string", "", "SHA-256 checksum", ""),
                     ("data_rows", "integer", "", "Data rows", ""), ("first_recorded", "string", "", "Earliest time stamp as recorded", "ISO 8601"),
                     ("last_recorded", "string", "", "Latest time stamp as recorded", "ISO 8601"), ("used", "string", "", "Whether the file was used", "yes; no"), ("note", "string", "", "Reason if not used", "")],
    "availability_monthly": [("file", "string", "", "File in data/", ""), ("month", "string", "", "Month, UTC+01:00", "YYYY-MM"),
                             ("availability_pct", "decimal", "%", "Share of the 5-min intervals of the month with data", "0 to 100")],
    "clock_validation": [("group", "string", "", "Corrected period, or all other days together", "corrected period; all other days"), ("first_day", "string", "", "First day", "YYYY-MM-DD"), ("last_day", "string", "", "Last day", "YYYY-MM-DD"),
                         ("mornings", "integer", "", "Mornings with a first-daylight value", ""), ("offset_s", "integer", "s", "Offset that was subtracted", ""),
                         ("deviation_as_recorded_min", "decimal", "min", "First daylight minus sunrise, relative to the usual value of the offices, with the recorded time; median", ""),
                         ("deviation_corrected_min", "decimal", "min", "The same with the corrected time", ""), ("iqr_min", "decimal", "min", "Interquartile range of single days; only for all other days", "")],
    "contact_validation": [("office_id", "integer", "", "Office", ""), ("contact", "string", "", "Contact", "window; door"),
                           ("openings", "integer", "", "Changes to 1 in November to March with stable states before and after", ""), ("dT_opening_K", "decimal", "K", "Median change of the air temperature 15 to 20 min after a change to 1", ""),
                           ("dT_opening_ci_low", "decimal", "K", "Lower limit of the 95 % bootstrap interval", ""), ("dT_opening_ci_high", "decimal", "K", "Upper limit", ""),
                           ("closings", "integer", "", "The same for changes to 0", ""), ("dT_closing_K", "decimal", "K", "Median change of the air temperature after a change to 0", ""),
                           ("dT_closing_ci_low", "decimal", "K", "Lower limit of the 95 % bootstrap interval", ""), ("dT_closing_ci_high", "decimal", "K", "Upper limit", ""),
                           ("open_winter_pct", "decimal", "%", "Share of state 1 in working hours, December to February, flag 0 only", ""), ("open_warm_season_pct", "decimal", "%", "The same for May to September", ""),
                           ("changes_per_workday", "decimal", "", "State changes per working day, 08:00 to 17:59 local time", "")],
    "contact_constant_runs": [("office_id", "integer", "", "Office", ""), ("contact", "string", "", "Contact", "window; door"), ("state", "integer", "", "State during the run: 1 for 14 days or more (flag 3), 0 for 60 days or more (not flagged)", "0; 1"),
                              ("first_day", "string", "", "First day, UTC+01:00", "YYYY-MM-DD"), ("last_day", "string", "", "Last day, UTC+01:00", "YYYY-MM-DD"), ("days", "decimal", "d", "Length, including gaps in the data", "")],
    "temperature_agreement": [("air_quality_office", "integer", "", "Office of the air-quality node", ""), ("room_office", "integer", "", "Office of the room node", ""), ("same_office", "string", "", "Whether both are the same office", "yes; no"),
                              ("hours", "integer", "", "Hourly means compared", ""), ("median_difference_K", "decimal", "K", "Air-quality node minus room node", ""), ("r", "decimal", "", "Correlation of the hourly means", ""),
                              ("r_hourly_changes", "decimal", "", "Correlation of the changes from hour to hour", "")],
    "co2_night_level": [("office_id", "integer", "", "Office", ""), ("quarter", "string", "", "Quarter, UTC+01:00", "YYYYQn"), ("night_values", "integer", "", "Values between 02:00 and 04:59 local time", ""),
                        ("night_median_ppm", "decimal", "ppm", "Median of these values", ""), ("p01_ppm", "decimal", "ppm", "1st percentile of all values of the quarter", ""), ("p99_ppm", "decimal", "ppm", "99th percentile", "")],
    "data_dictionary": [("table", "string", "", "Folder in data/, or table in metadata/ or validation/", ""), ("column", "string", "", "Column, in file order", ""), ("type", "string", "", "Type of value", ""),
                        ("unit", "string", "", "Unit", ""), ("description", "string", "", "Meaning", ""), ("values", "string", "", "Format, range or codes", "")],
}
FLAGS = [(0, "valid", "yes", "all", "none of the conditions below"),
         (1, "missing", "no", "all", "the node did not report, or the gateway wrote its start-up default (all inputs 0)"),
         (2, "removed", "no", "air_temperature", "below 1 or above 50 °C: 0 °C while the sensor starts after a power cut, about 941 °C with an open sensor circuit"),
         (2, "removed", "no", "illuminance", "below 0.5 lx"),
         (2, "removed", "no", "current_1, current_2", "above 10.8 A: input at its electrical limit"),
         (2, "removed", "no", "co2", "0 ppm or less, or above 2100 ppm: transmitter fault"),
         (2, "removed", "no", "relative_humidity", "below 1 or above 100 %: transmitter fault"),
         (2, "removed", "no", "globe_temperature", "below 1 or above 60 °C, or more than 10 K from the air temperature: open circuit or wrong wiring"),
         (2, "removed", "no", "window, door", "air temperature of the same record outside 1 to 50 °C: the node has just joined and its contacts are not read yet (stored as 0)"),
         (3, "suspect", "yes", "air_temperature", "single value more than 3 K above or below both neighbours"),
         (3, "suspect", "yes", "illuminance", "maximum between 09:00 and 16:59 (UTC+01:00) below 20 lx on 5 or more consecutive days with data: sensor covered or blinds closed"),
         (3, "suspect", "yes", "current_1, current_2", "5 A or more: unusual for office equipment"),
         (3, "suspect", "yes", "window, door", "reads 1 without any change for 14 days or longer: left open, or contact not connected"),
         (3, "suspect", "yes", "co2", "all values of offices 16 and 17: night values are far below outdoor air (negative offset)"),
         (3, "suspect", "yes", "globe_temperature", "no air temperature available for comparison"),
         (4, "saturated", "yes", "illuminance", "above 2100 lx: at the upper limit of the input; the true value is at least this high")]
CH = [("AI0", "air temperature", "air_temperature_C", "M = V", "air temperature"), ("AI1", "illuminance", "illuminance_lx", "M = 200 V", "illuminance"),
      ("AI2", "electric current", "current_1_A", "M = V", None), ("AI3", "electric current", "current_2_A", "M = V", None)]
AQ = [("AI0", "CO2", "co2_ppm", "M = 200 V", "CO2 (transmitter from E+E)"), ("AI1", "air temperature", "air_temperature_C", "M = 5 V", "Ta (transmitter from E+E)"),
      ("AI2", "relative humidity", "relative_humidity_pct", "M = 10 V", "RH (transmitter from E+E)"), ("AI3", "globe temperature", "globe_temperature_C", "M = V", "Tglobe")]
N, D = "laboratory notes", "data"
EVENTS = [
    ("2015-04-23", "12, 14, 15, 17, 19", "", "Start of logging", "First records", N + "; " + D),
    ("2016-04-04", "14", "19F7993", "Window contact reads 1 from this day until 2016-10-25, the day of work on the network", "Probably not connected; window_open has flag 3", D),
    ("2016-05-09", "12", "1A00DBE", "Window contact reads 1 from this day until the node was moved on 2016-10-25", "Probably not connected; window_open has flag 3", D),
    ("2016-06-10", "12", "1A00DBE", "Illuminance sensor covered until 2016-09-13, and from 2016-10-06 to 2016-10-24", "Values below 15 lx where about 300 lx were usual; flag 3", D),
    ("2016-10-25", "12, 18", "1A00DBE", "Node moved from office 12 to office 18", "office_12.csv ends 10:40; office_18.csv starts 12:55; rows in between are left out; the window and door inputs are exchanged from this day on", N + "; " + D),
    ("2018-05-07", "14", "19F7993", "Door contact reads 1 from this day until the node was moved on 2019-10-31", "Probably not connected; door_open has flag 3", D),
    ("2018-08-26", "all", "", "Longest outage of the gateway, until 2019-01-22", "No records", D),
    ("2019-10", "15", "19F798E", "Main load moves from current_1 to current_2 in autumn 2019", "The levels of one circuit before and after are not comparable", D),
    ("2019-10-31", "14, 16", "19F7993", "Node moved from office 14 to office 16", "office_14.csv ends 16:25; office_16.csv starts 17:20; rows in between are left out; the window and door inputs are exchanged from this day on", N + "; " + D),
    ("2021-04-12", "16", "19F7993", "Input of current_2 at its electrical limit until 2021-04-29", "Values removed (flag 2)", D),
    ("2021-12-22", "19", "1A057E0", "Node connected again", "Node silent most of the time from 2021-02-01 to this day (flag 1)", N + "; " + D),
    ("2022-01-27", "17, 18", "1A057E5, 1A00DBE", "Illuminance sensors moved from the left to the right side of the workplace", "Illuminance before and after this day is not directly comparable", N),
    ("2022-05-16", "19", "1A057E0", "Opening sensor connected again", "Time of the disconnection is not documented; treat window_open and door_open before this day with care", N),
    ("2022-05-17", "15", "19F798E", "Node connected again", "Node silent since 2022-04-06 (flag 1)", N + "; " + D),
    ("2022-11-29", "16, 17, 18", "19FD06D, 1A00DC1, 1A057DF", "Air-quality nodes added", "Start of data/air_quality; one record on this day, regular records from 2022-12-09", N + "; " + D),
    ("2023-01-04", "17", "1A00DC1", "Globe temperature sensor failed", "Globe temperature removed from this day on (flag 2)", D),
    ("2023-08-10", "18", "1A057DF", "Globe temperature sensor failed after earlier interruptions", "Globe temperature removed from this day on (flag 2)", D),
    ("2024-02-29", "16", "19FD06D", "Globe temperature agrees with the air temperature from this day on", "Values before were removed, except for 2022-12-09 to 2022-12-14", D),
    ("2024-03-13", "17", "1A00DC1", "Humidity output failed", "Relative humidity removed from this day on (flag 2)", D),
    ("2024-08-29", "16", "19FD06D", "CO2, temperature and humidity transmitter without output", "Values removed (flag 2)", D),
    ("2024-09-18", "all", "", "Last record", "End of the dataset", D)]
EXCL = [
    ("Node 19F7994, outdoor illuminance", "2021-11-29 to 2021-12-18", "5467", "Short test; measuring range changed during the test"),
    ("Node 1A00DBA, indoor illuminance at three distances from the window in office 15", "2021-12-15 to 2021-12-18", "850", "Short test; distances not documented"),
    ("Node 1AEEE39", "2016-03-24 to 2016-04-04", "3223", "Position and sensors not documented"),
    ("Rows recorded while a node was moved between offices", "2016-10-25 and 2019-10-31", "36", "Neither office applies"),
    ("Placeholder rows typed into the log files by hand", "2015-07-17, 2015-08-10, 2015-09-01, 2015-09-28", "175, and 60 in a copy", "No measurement; they covered gaps that were only an effect of the wrong clock"),
    ("Repeated copies of log files", "see source_files.csv", "", "Same content as the original"),
    ("Logs of the stations SB, SC and SD", "2017 to 2020", "", "Other experiments, not the office network"),
    ("Spreadsheet versions of some log files", "", "", "Working copies")]


def tables(meta):
    w = lambda n, r: pd.DataFrame(r, columns=[c[0] for c in DICT[n]]).to_csv(meta / f"{n}.csv", index=False)
    w("quality_flags", FLAGS); w("deployment_events", EVENTS); w("excluded_data", EXCL)
    rows = []
    for node, office in (("1A00DBE", 12), ("19F7993", 14), ("19F798E", 15), ("19F7993", 16), ("1A057E5", 17), ("1A00DBE", 18), ("1A057E0", 19)):
        early = office in (12, 14)                           # the notes describe the later installation of these two nodes
        lab = ("Elect. [A], 1 pc", "Elect. [A], 1 pc") if node == "19F7993" else ("Elect. [A], 2 pc", "Elect. [A], 1 pc")
        for i, (a, qn, col, sc, note) in enumerate(CH): rows.append((node, office, a, qn, "room", col, sc, note or lab[i - 2], N + ("; " + D if i < 2 else ", written for the later office of the node" if early else "")))
        o = ("window", "door") if office in (16, 18) else ("door", "window")
        for j in (0, 1): rows.append((node, office, f"DIO{j}", f"{o[j]} contact", "room", f"{o[j]}_open", "none", o[1 - j] if early else o[j], D + " (contact_validation.csv); the notes give the wiring in the later office of the node" if early else N + "; " + D))
    for node, office in (("19FD06D", 16), ("1A00DC1", 17), ("1A057DF", 18)):
        rows += [(node, office, a, qn, "air_quality", col, sc, note, N + "; " + D) for a, qn, col, sc, note in AQ]
    w("sensor_channels", rows)
    w("data_dictionary", [(t, *c) for t, cs in DICT.items() for c in cs])


def datapackage(o, doi, ver, today):
    """Frictionless Data Package descriptor: every table with its columns, types, units and codes."""
    ty = {"string": "string", "integer": "integer", "decimal": "number"}; res = []
    for p in sorted(o.rglob("*.csv")):
        t = p.parent.name if p.parent.parent.name == "data" else p.stem
        f = [{"name": c, "type": ty[k], "description": d + (f" [{v}]" if v else ""), **({"unit": u} if u else {})} | ({"constraints": {"enum": [0, 1, 2, 3, 4]}} if c.startswith("qc_") else {}) for c, k, u, d, v in DICT[t]]
        s = {"fields": f, "missingValues": [""]} | ({"primaryKey": ["timestamp_utc"]} if p.parent.parent.name == "data" else {})
        res.append({"name": p.stem.lower(), "path": str(p.relative_to(o)), "profile": "tabular-data-resource", "format": "csv", "mediatype": "text/csv", "encoding": "utf-8", "schema": s})
    d = {"profile": "tabular-data-package", "name": "indoors", "id": f"https://doi.org/{doi}", "title": TITLE, "version": ver, "created": f"{today}T00:00:00Z",
         "licenses": [{"name": "CC-BY-4.0", "path": "https://creativecommons.org/licenses/by/4.0/", "title": "Creative Commons Attribution 4.0"}],
         "contributors": [{"title": f"{g} {l}", "path": f"https://orcid.org/{i}", "role": "author", "organization": AFF} for l, g, i, *_ in AUTHORS], "keywords": KEYWORDS, "resources": res}
    (o / "datapackage.json").write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- texts
def md(df):
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])


def readme(o, st, doi, ver, year, mb):
    off = pd.read_csv(o / "metadata/offices.csv"); qs = pd.read_csv(o / "metadata/quality_summary.csv"); f = st["files"]
    day = lambda s: s.str[:10]
    t = pd.DataFrame({"Office": off.office_id, "People": off.occupants_documented.map(lambda v: "not documented" if v != v else int(v)), "Node": off.room_node,
                      "First day": day(off.first_record), "Last day": day(off.last_record), "Rows": off.records.map("{:,}".format), "Coverage": off.coverage_pct.map("{:.0f} %".format),
                      "Air quality": off.office_id.map(lambda i: "from 2022-11-29" if f"air_quality/office_{i}_air_quality.csv" in f else "")})
    g = qs.groupby(["file", "variable"])[["records", "missing", "removed", "suspect", "saturated"]].sum()
    pc = lambda k, c: f"{100 * g.loc[k, c] / g.loc[k, 'records']:.0f} %"
    glob = {i: pc((f"air_quality/office_{i}_air_quality.csv", "globe_temperature_C"), "removed") for i in (16, 17, 18)}
    total = st["rows_room"] + st["rows_air_quality"]
    va = {n: pd.read_csv(o / f"validation/{n}.csv") for n in ("clock_validation", "contact_validation", "contact_constant_runs", "temperature_agreement", "co2_night_level")}
    k = va["contact_validation"]; wi, do = (k[k.contact == c] for c in ("window", "door")); m = lambda v: f"{v:.2f}".replace("-", "−")
    ta = va["temperature_agreement"]; same, oth = ta[ta.same_office == "yes"], ta[ta.same_office == "no"]
    cn = va["co2_night_level"].groupby("office_id").night_median_ppm.agg(["min", "max"]).round().astype(int); cl = va["clock_validation"]; cp, ot = cl[cl.group == "corrected period"], cl[cl.group != "corrected period"].iloc[0]
    sg = cp[cp.mornings == 1]; lg = cp[cp.mornings > 1]; lg = lg[lg.first_day > "2015-05-01"]; run = va["contact_constant_runs"]; run1 = run[run.state == 1]; sus = lambda i, c: pc((f"room/office_{i}.csv", c), "suspect")
    r1 = "; ".join(f"{z.contact} of office {z.office_id}, {z.first_day} to {z.last_day}" for z in run1.nlargest(3, "days").itertuples())
    corr = 100 * st["scans_clock_corrected"] / st["scans"]
    return f"""# INDOORS: INdoor Dataset Of Office Room Sensing

**Air temperature, illuminance, electric current, and window and door state in seven university offices, 2015–2024**

Version {ver} · CC BY 4.0 · [doi:{doi}](https://doi.org/{doi}) · Dataset ID `MuSIC_IRP1_INDOORS`

Tomar P., Martins Gnecco V., Pigliautile I., Pisello A.L. (University of Perugia)

## Overview

A wireless sensor network recorded seven occupied offices of the CIRIAF/EAPLab group at the University of Perugia, Italy, every 5 minutes from 23 April 2015 to 18 September 2024. Each room node measured air temperature, illuminance, the electric current of two circuits with office computers, and the state of a window and a door. From the end of 2022, three offices also have CO₂, relative humidity and globe temperature.

| | |
|---|---|
| Rooms | 7 offices (12, 14, 15, 16, 17, 18, 19), monitored with 5 room nodes; two nodes were moved to another office once |
| Period | 2015-04-23 to 2024-09-18; offices 12, 14, 16 and 18 cover part of it |
| Interval | 5 min; short periods with 5, 10 or 60 s |
| Rows | {st["rows_room"]:,} room records and {st["rows_air_quality"]:,} air-quality records ({total:,} in total) |
| Hardware | NI WSN-3226 nodes and one gateway |
| Size | {mb} MB unpacked |

## Offices

{md(t)}

*People* is the number of occupants in the laboratory notes. *Coverage* is the share of 5-min intervals between the first and the last day in which the node reported. The node of office 12 moved to office 18 on 25 October 2016, and the node of office 14 moved to office 16 on 31 October 2019, so the pairs 12/18 and 14/16 share one set of sensors and never overlap.

## Files

| Path | Content |
|---|---|
| `data/room/office_<ID>.csv` | Room node, one file per office (7 files) |
| `data/air_quality/office_<ID>_air_quality.csv` | Air-quality node in offices 16, 17 and 18 (3 files) |
| `metadata/data_dictionary.csv` | Every column of every table: type, unit, meaning, codes |
| `metadata/offices.csv` | Period, number of rows and coverage of each office |
| `metadata/sensor_channels.csv` | Which node input is in which column, its scaling, and the basis for this |
| `metadata/deployment_events.csv` | Node moves, sensor changes and failures |
| `metadata/quality_flags.csv` | Meaning and rule of each quality flag |
| `metadata/quality_summary.csv` | Flags and value ranges per file, variable and year |
| `metadata/clock_corrections.csv` | Every period in which the time stamps were corrected |
| `metadata/gateway_outages.csv` | All interruptions longer than 1 h |
| `metadata/fast_sampling_periods.csv` | Periods with an interval shorter than 5 min |
| `metadata/source_files.csv`, `excluded_data.csv`, `processing_report.json` | Log files with checksums, data left out, counts of the processing |
| `validation/` | Tables and figures of the technical validation (see below) |
| `datapackage.json` | Machine-readable description of all tables (Frictionless Data Package) |
| `code/` | Scripts that built, documented and checked the dataset, with the package versions used (`requirements.txt`) |
| `CITATION.cff`, `LICENSE`, `CHANGES`, `checksums_sha256.txt` | Citation, licence, versions, checksums |

All tables are comma-separated UTF-8 text with a header row and a decimal point. An empty cell is a missing value.

## Columns

**`data/room`**

| Column | Unit | Description |
|---|---|---|
| `timestamp_utc` | | Time in UTC, e.g. `2015-04-23T11:18:08Z` |
| `timestamp_local` | | The same moment in local time (Europe/Rome) with offset, e.g. `2015-04-23T13:18:08+02:00` |
| `office_id` | | Office |
| `air_temperature_C` | °C | Air temperature |
| `illuminance_lx` | lx | Indoor illuminance |
| `current_1_A`, `current_2_A` | A | Electric current of two circuits with office computers |
| `window_open`, `door_open` | | 0 closed; 1 open or contact not connected |
| `link_quality` | | Radio link between node and gateway, 0–100 |
| `qc_air_temperature` … `qc_door` | | Quality flag of each variable |
| `clock_flag` | | 0 time as recorded; 1 time corrected; 2 time uncertain |

**`data/air_quality`** has the same time, office, link and flag columns, with `co2_ppm` (ppm), `air_temperature_C` (°C), `relative_humidity_pct` (%) and `globe_temperature_C` (°C). Both folders use the time stamps of the same gateway scans, so the files of an office can be joined by `timestamp_utc`.

**Quality flags**

| Code | Name | Value in the file |
|---|---|---|
| 0 | valid | yes |
| 1 | missing: the node did not report | no |
| 2 | removed: cannot be a measurement (sensor fault) | no |
| 3 | suspect | yes |
| 4 | saturated: the true value is at least this high | yes |

The rules are in `metadata/quality_flags.csv`. No value was interpolated, smoothed or filled.

## Measurement

- The nodes were read by one gateway, which wrote one line per node and scan. The gateway converted the voltages to physical units; the conversions are in `metadata/sensor_channels.csv`.
- All values are instantaneous. The current is a snapshot every 5 min and not an average, so energy use can only be estimated.
- The CO₂, temperature and humidity transmitters are from E+E Elektronik. The models, accuracy and calibration of the sensors are not documented, and neither is the exact position of the sensors in the rooms.
- The laboratory notes label the circuits as one or two computers (`metadata/sensor_channels.csv`). Other appliances may have been connected.

## Processing

1. **Reading.** {st["log_files_used"]} log files were read; repeated copies were left out.
2. **Clock.** The gateway ran on standard time (UTC+01:00) all year. After a restart it used an internal clock that was wrong by 1 to 3 h until it was synchronised, and from 24 April to 6 May 2015 it was one hour behind. The offsets follow from the time step at each synchronisation. {st["scans_clock_corrected"]:,} of {st["scans"]:,} scans ({corr:.1f} %) were corrected and have `clock_flag` 1. The corrected times are expected to be right within about 1 min, with two exceptions: about 4 min from 24 April to 6 May 2015, and about 3 min for some scans on 14 March 2024. After the correction there are no repeated or overlapping time stamps.
3. **Offices.** Nodes were assigned to offices from the laboratory notes; the hour of each move was found in the data.
4. **Window and door inputs.** The laboratory notes give the wiring of each node. For the two nodes that were moved, the data show that this wiring holds only in the later offices (16 and 18); in offices 12 and 14 the two inputs are the other way round, as on the other nodes.
5. **Flags.** Values that cannot be measurements were removed; doubtful values were kept and flagged. In the first record after a node joins the network, temperature and contacts are not read yet and stand at 0; both were removed.
6. **Rounding.** Temperature to 0.001 °C, illuminance and humidity to 0.01, current to 0.0001 A, CO₂ to 0.1 ppm.

## Technical validation

`code/technical_validation.py` computes these results from the published files; the tables and figures are in `validation/`.

- **Data availability** per file and month: `availability_monthly.csv`, `fig_1_availability.png`.
- **Time.** The first daylight in the rooms was compared with the computed sunrise. In the corrected periods of more than one morning after 6 May 2015 the deviation from the usual value was {lg.deviation_as_recorded_min.min():.0f} to {lg.deviation_as_recorded_min.max():.0f} min with the recorded time and is {m(lg.deviation_corrected_min.min())[:-1]} to {lg.deviation_corrected_min.max():.1f} min with the corrected time. For the {len(sg)} periods with a single morning it was {sg.deviation_as_recorded_min.min():.0f} to {sg.deviation_as_recorded_min.max():.0f} min and is {m(sg.deviation_corrected_min.min())[:-1]} to {sg.deviation_corrected_min.max():.1f} min. From 24 April to 6 May 2015 it changes from {m(cp.deviation_as_recorded_min.iloc[0])[:-1]} to {cp.deviation_corrected_min.iloc[0]:.1f} min. Single days in all other periods have an interquartile range of {ot.iqr_min:.0f} min ({ot.mornings:,} days), so this test confirms the corrections only to about ±10 min; the time steps in the log give the precise offsets (`clock_validation.csv`, `fig_2_clock.png`).
- **Window and door.** In November to March, the air temperature falls by {m(-wi.dT_opening_K.max())} to {m(-wi.dT_opening_K.min())} K (median per office) within 15 to 20 min after a window contact changes to 1, and rises by {m(wi.dT_closing_K.min())} to {m(wi.dT_closing_K.max())} K after it changes to 0. For doors the change after opening is {m(do.dT_opening_K.min())} to {m(do.dT_opening_K.max())} K. This supports both the assignment of the inputs and the meaning 1 = open. The evidence is weakest for office 12: only {int(wi.openings.iloc[0])} openings, and its door also shows a change ({m(do.dT_opening_K.iloc[0])} K) (`contact_validation.csv`, `fig_3_contacts.png`).
- **Air-quality nodes.** The hourly temperature changes of each node agree best with the room node of its own office (correlation {same.r_hourly_changes.min():.2f} to {same.r_hourly_changes.max():.2f}; other offices at most {oth.r_hourly_changes.max():.2f}), which confirms the offices in the laboratory notes (`temperature_agreement.csv`).
- **CO₂ level** at night per quarter: `co2_night_level.csv`.

These tests show that the data are consistent. They do not replace a calibration: no reference measurements exist.

## Known limitations

- **CO₂ in offices 16 and 17 has a negative offset.** The night-time median per quarter is {cn.loc[16, "min"]} to {cn.loc[16, "max"]} ppm in office 16 and {cn.loc[17, "min"]} to {cn.loc[17, "max"]} ppm in office 17, while outdoor air has about 420 ppm. All values have flag 3. Use changes over time, or correct the baseline first. Office 18 is plausible ({cn.loc[18, "min"]} to {cn.loc[18, "max"]} ppm) but not calibrated.
- **Globe temperature is mostly unusable**: removed in {glob[16]} (office 16), {glob[17]} (office 17) and {glob[18]} (office 18) of the rows because of sensor faults.
- **Relative humidity** of office 17 is missing from 13 March 2024.
- **Window and door:** the meaning 1 = *open*, and which input is the window in offices 12 and 14, are inferred from the data (see above), not documented. An unconnected contact also reads 1, so runs of 14 days or more at 1 have flag 3; the longest are: {r1}. Flag 3 applies to {sus(14, "window_open")} of the window and {sus(14, "door_open")} of the door records of office 14, and to {sus(12, "window_open")} of the window records of office 12. A contact that stays at 0 for months can be a closed window or a fault and is not flagged; the window of office 16 read 0 from September 2023 on. All long runs are in `validation/contact_constant_runs.csv`. Each node has one window and one door contact; other windows were not monitored.
- **Illuminance** stops at about 2180 to 2192 lx and does not return to 0 in darkness (about 1 to 2 lx). The sensors of offices 17 and 18 were moved on 27 January 2022. The sensor of office 12 was covered for most of the time from June to October 2016 (flag 3).
- **Current:** the connected equipment changed over the years and was not recorded. For example, the main load of office 15 moved from `current_1_A` to `current_2_A` in autumn 2019, and `current_1_A` of office 14 stayed near 0.01 A until 2018. Do not read long-term changes of one circuit as changes in use.
- **Temperature:** the air-quality transmitters read about 0.8 to 1.1 K higher than the room nodes in the same office.
- **Gaps:** the gateway was down {st["outages"]} times for more than 1 h ({st["outage_days"]:.0f} days in total), the longest from 26 August 2018 to 22 January 2019. The node of office 19 was silent for most of February to December 2021.
- **Context:** the period includes the COVID-19 pandemic. Occupancy, outdoor climate, heating and cooling operation, and room geometry were not recorded or are not part of the dataset.

## Use

```python
import pandas as pd
x = pd.read_csv("data/room/office_15.csv")
x["time"] = pd.to_datetime(x["timestamp_utc"]).dt.tz_convert("Europe/Rome")
t = x.loc[x["qc_air_temperature"] == 0].set_index("time")["air_temperature_C"]
hourly = t.resample("1h").mean()
```

Resample to a fixed grid before combining offices, because time stamps are not on full minutes and some periods have shorter intervals.

## Privacy

The dataset has no names and no personal characteristics. The current, window and door data can show when a small office was in use. Do not try to identify occupants or to link the data to individuals.

## Citation

> Tomar, P., Martins Gnecco, V., Pigliautile, I., & Pisello, A. L. ({year}). *{TITLE}* (Version {ver}) [Data set]. Zenodo. https://doi.org/{doi}

## Licence and funding

Creative Commons Attribution 4.0 International (CC BY 4.0). The preparation of the dataset was funded by the European Union's Horizon Europe programme under the Marie Skłodowska-Curie Doctoral Network MuSIC (grant agreement No 101073357, https://doi.org/10.3030/101073357).
"""


def main():
    p = argparse.ArgumentParser(); p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--doi", default="10.5281/zenodo.17047514"); p.add_argument("--version", default="1.0.0")
    a = p.parse_args(); o, z = a.dataset, a.dataset.parent; meta = o / "metadata"; today = datetime.date.today()
    st = json.loads((meta / "processing_report.json").read_text())
    technical_validation.main(o); tables(meta); datapackage(o, a.doi, a.version, today)
    (o / "code").mkdir(exist_ok=True)
    for n in ("build_indoors_dataset.py", "package_indoors_dataset.py", "technical_validation.py", "validate_indoors_dataset.py", "requirements.txt", "LICENSE_CC-BY-4.0.txt"): shutil.copyfile(HERE / n, o / "code" / n)
    shutil.copyfile(HERE / "LICENSE_CC-BY-4.0.txt", o / "LICENSE")
    (o / "CHANGES").write_text(f"{a.version} {today}\n  - First public release.\n")
    au = "".join(f'  - family-names: "{l}"\n    given-names: "{g}"\n    orcid: "https://orcid.org/{i}"\n    affiliation: "{AFF}"\n' for l, g, i, *_ in AUTHORS)
    (o / "CITATION.cff").write_text(f'cff-version: 1.2.0\nmessage: "If you use this dataset, please cite it as below."\ntype: dataset\ntitle: "{TITLE}"\nversion: "{a.version}"\n'
                                    f'doi: "{a.doi}"\ndate-released: "{today}"\nlicense: CC-BY-4.0\nauthors:\n{au}keywords:\n' + "".join(f'  - "{k}"\n' for k in KEYWORDS))
    mb = round(sum(p.stat().st_size for p in o.rglob("*") if p.is_file()) / 1e6)
    (o / "README.md").write_text(readme(o, st, a.doi, a.version, today.year, mb))
    for p in o.rglob(".DS_Store"): p.unlink()
    files = sorted(p for p in o.rglob("*") if p.is_file() and p.name != "checksums_sha256.txt")
    (o / "checksums_sha256.txt").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(o)}\n" for p in files))
    with zipfile.ZipFile(z / f"{o.name}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as f:
        for p in sorted(files + [o / "checksums_sha256.txt"]):
            i = zipfile.ZipInfo(f"{o.name}/{p.relative_to(o)}", (today.year, today.month, today.day, 0, 0, 0)); i.compress_type = zipfile.ZIP_DEFLATED; i.external_attr = 0o644 << 16
            f.writestr(i, p.read_bytes())
    shutil.copyfile(o / "README.md", z / "README.md")
    print(f"{o.name}.zip", (z / f"{o.name}.zip").stat().st_size)


if __name__ == "__main__":
    main()

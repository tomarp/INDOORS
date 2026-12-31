# INDOORS

*INdoor Dataset Of Office Room Sensing*

INDOORS is a long-term record of indoor conditions in seven occupied offices at the University of Perugia, Italy. A
wireless sensor network measured air temperature, illuminance, the electric current of two circuits, and the state of one
window and one door in each office every 5 minutes, from 23 April 2015 to 18 September 2024. From the end of 2022, three
offices also have CO₂, relative humidity and globe temperature.

This repository has the code that builds, documents and checks the dataset. **The data are not in it.** The dataset
(version 1.0.0, 4,367,986 room records and 434,332 air-quality records) is being prepared for Zenodo; the DOI will be
added here.

> **Note on the earlier scripts.** These scripts replace `split_by_office.py` and `clean_office_csvs.py` of September 2025,
> which had errors: the window and door columns were shifted by one field, wrong gateway times after restarts (3.5 % of
> the scans) were not corrected, repeated records were kept, and a record was dropped if any one value was missing.
> Please do not use files made with them.

## Repository

```text
code/prepare_dataset/
├── build_indoors_dataset.py       gateway logs → data files and computed metadata tables
├── technical_validation.py        checks of time, contacts and node locations against physical evidence
├── package_indoors_dataset.py     documentation, Frictionless data package, checksums, zip
├── validate_indoors_dataset.py    structure, codes, time axis and checksums of a finished dataset
└── requirements.txt               package versions used
tests/                             tests of the processing rules with synthetic records
data/README.md                     where the data are
```

## What the code does

1. **Reads** the log files of the gateway and leaves out repeated copies.
2. **Rebuilds the time axis.** The gateway ran on UTC+01:00 all year. After a restart it used an internal clock that was 1 to
   3 h ahead until it was synchronised. The offset follows from the backward time step at the synchronisation. An
   unexplained step stops the program.
3. **Assigns nodes to offices.** Two of the five room nodes were moved once. The window and door inputs of these two nodes
   are exchanged between the first and the second office.
4. **Flags every value** as valid, missing, removed, suspect or saturated. Only values that cannot be measurements are
   removed. Nothing is interpolated or smoothed.
5. **Validates against physical evidence:** first daylight in the rooms against the computed sunrise, the air temperature
   response in winter to a window that opens, and the temperature of each air-quality node against all room nodes.

The rules, their limits and all known problems of the data are in the README of the dataset.

## Running it

Python 3.10 or later is needed.

```bash
pip install -r code/prepare_dataset/requirements.txt pytest

python -m pytest tests                                                            # no data needed

# with the published dataset
python code/prepare_dataset/validate_indoors_dataset.py <INDOORS_dataset>
python code/prepare_dataset/technical_validation.py <INDOORS_dataset>             # writes <INDOORS_dataset>/validation/

# with the raw logs (kept by the authors)
python code/prepare_dataset/build_indoors_dataset.py --raw <logs> --out <INDOORS_dataset>
python code/prepare_dataset/package_indoors_dataset.py --dataset <INDOORS_dataset>
```

## Licence

The dataset will be published under CC BY 4.0. This includes the copies of these scripts in the dataset.

## Funding

The preparation of the dataset was funded by the European Union's Horizon Europe programme under the Marie
Skłodowska-Curie Doctoral Network MuSIC (grant agreement No. 101073357).

Questions: please open a [GitHub issue](https://github.com/tomarp/INDOORS/issues).

"""Official Phase 3 inputs, with deterministic cleaning before stratification."""

import hashlib
import json
from io import BytesIO
from zipfile import ZipFile

import pandas as pd

from .prepare_data import DATA, RAW, ROOT, active_dataset_inputs, make_splits

NEW = ("compas", "give_me_some_credit")
SOURCES = json.loads((DATA / "metadata/phase3.json").read_text())
DATASETS = tuple(SOURCES)
REPORT = ROOT / "results/phase3"
SETTINGS = json.loads((ROOT / "configs/predictive_models.json").read_text())
COMPAS = RAW / "compas-scores-two-years.csv"
CREDIT = RAW / "GiveMeSomeCredit.zip"
CATEGORIES = ["sex", "race", "c_charge_degree"]
COMPAS_INPUTS = [
    "age",
    "sex",
    "race",
    "priors_count",
    "juv_fel_count",
    "juv_misd_count",
    "juv_other_count",
    "c_charge_degree",
]
UTILIZATION = "RevolvingUtilizationOfUnsecuredLines"
LATE = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]
CREDIT_INPUTS = [
    UTILIZATION,
    "age",
    LATE[0],
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    LATE[1],
    "NumberRealEstateLoansOrLines",
    LATE[2],
    "NumberOfDependents",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def favourable(labels):
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise ValueError("Expected complete 0/1 adverse outcomes")
    return 1 - labels.astype(int)


def compas():
    raw = pd.read_csv(COMPAS)
    keep = (
        raw.days_b_screening_arrest.abs().le(30)
        & raw.is_recid.ne(-1)
        & raw.c_charge_degree.ne("O")
        & raw.score_text.notna()
    )
    rows = raw.loc[keep]
    if rows.duplicated(["first", "last", "dob"]).any() or not rows.id.is_unique:
        raise ValueError("Repeated COMPAS identity requires grouping")
    frame = rows[COMPAS_INPUTS].copy()
    date, dob = pd.to_datetime(rows.compas_screening_date), pd.to_datetime(rows.dob)
    birthday_pending = (date.dt.month * 100 + date.dt.day) < (
        dob.dt.month * 100 + dob.dt.day
    )
    frame["age"] = date.dt.year - dob.dt.year - birthday_pending.astype(int)
    frame["target"] = favourable(rows.two_year_recid)
    frame.index = "compas-" + rows.id.astype(str)
    frame.index.name = "instance_id"
    return frame


def credit():
    with ZipFile(CREDIT) as archive:
        payload = archive.read("cs-training.csv")
    if (
        hashlib.sha256(payload).hexdigest()
        != SOURCES["give_me_some_credit"]["members"]["cs-training.csv"]
    ):
        raise ValueError(
            "Expected the official cs-training.csv from the supplied archive"
        )
    raw = pd.read_csv(BytesIO(payload), index_col=0, float_precision="round_trip")
    invalid = raw.age.eq(0) | raw[LATE].isin([96, 98]).any(axis=1)
    frame = raw.loc[~invalid, CREDIT_INPUTS].copy()
    frame["target"] = favourable(raw.SeriousDlqin2yrs)
    frame.index = "credit-" + frame.index.astype(str)
    frame.index.name = "instance_id"
    return frame


def records(name):
    for file, checksum in SOURCES[name]["raw"].items():
        if sha(RAW / file) != checksum:
            raise ValueError(f"{file} differs from the pinned source")
    if name == "compas":
        return compas()
    if name == "give_me_some_credit":
        return credit()
    _, raw, meta = next(item for item in active_dataset_inputs() if item[0] == name)
    frame = raw.drop(columns=meta.get("excluded", [])).set_index(
        "instance_id", verify_integrity=True
    )
    frame.attrs["legacy_rules"] = {
        key: meta[key]
        for key in (
            "protected",
            "immutable",
            "numeric",
            "ordinal",
            "directions",
            "transitions",
        )
        if key in meta
    }
    return frame


def memberships(name, frame, *, prepare=False):
    path = DATA / f"splits/{name}.csv"
    if name in NEW and prepare:
        if name == "give_me_some_credit":
            # Keep identical predictor profiles together, including mixed-label ties.
            group = frame.groupby(CREDIT_INPUTS, dropna=False, sort=False).ngroup()
            rate = frame.target.groupby(group).mean()
            strata = rate.where(rate.isin([0, 1]), 2).to_frame("target")
            split = group.map(make_splits(strata)).rename("split")
        else:
            split = make_splits(frame)
        if not path.exists():
            split.to_csv(path)
    stored = pd.read_csv(path, index_col="instance_id").split
    if name in NEW and prepare:
        pd.testing.assert_series_equal(split, stored)
    if set(stored.unique()) != {"train", "validation", "test"}:
        raise ValueError(f"Bad split labels for {name}")
    if (
        not stored.index.is_unique
        or set(stored.index) != set(frame.index)
        or not frame.index.is_unique
    ):
        raise ValueError(f"Bad split index for {name}")
    return stored.loc[frame.index]


def train_hash(frame):
    return hashlib.sha256(frame.to_csv(float_format="%.17g").encode()).hexdigest()

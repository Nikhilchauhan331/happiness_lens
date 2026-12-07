"""Build Happiness Lens activity features from the public 2024 ATUS diaries."""
from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from activity.features import ActivityFeatureBuilder
from config import TRAINING_DATA_DIR

SOURCE = "bls_atus_2024"
ACTIVITY_FILE = ("TUCASEID", "TUACTIVITY_N", "TRCODE", "TUSTARTTIM", "TUACTDUR24")
RESPONDENT_FILE = ("TUCASEID", "TUDIARYDATE")
EXACT_CODES = {
    "010101": "rest", "010102": "rest", "120301": "rest",
    "060101": "classes", "060102": "classes",
    "060301": "studying", "060302": "studying",
    "120306": "music", "120307": "gaming",
    "120309": "hobby", "120310": "hobby", "120311": "hobby",
    "120312": "studying", "120313": "hobby",
    "130106": "outdoor", "130112": "outdoor", "130116": "outdoor",
    "130118": "outdoor",
}
PREFIX_CODES = {
    "03": "family", "0501": "work", "1201": "friends",
    "1202": "friends", "1301": "exercise", "18": "travel",
}


def activity_category(code: str) -> str | None:
    return EXACT_CODES.get(code) or PREFIX_CODES.get(code[:4]) or PREFIX_CODES.get(code[:2])


def read_atus(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    options = {"usecols": list(columns), "dtype": str}
    if path.suffix.lower() != ".zip":
        return pd.read_csv(path, **options)
    with ZipFile(path) as archive:
        files = [name for name in archive.namelist() if name.lower().endswith((".dat", ".csv"))]
        if len(files) != 1:
            raise ValueError(f"Expected one ATUS data file in {path}, found {files}")
        with archive.open(files[0]) as stream:
            return pd.read_csv(stream, **options)


def build_rows(activities: pd.DataFrame, respondents: pd.DataFrame) -> pd.DataFrame:
    data = activities.merge(respondents, on="TUCASEID", how="left", validate="many_to_one")
    days = pd.to_datetime(data["TUDIARYDATE"], format="%Y%m%d", errors="coerce")
    starts = pd.to_timedelta(data["TUSTARTTIM"], errors="coerce")
    duration = pd.to_numeric(data["TUACTDUR24"], errors="coerce")
    order = pd.to_numeric(data["TUACTIVITY_N"], errors="coerce")
    valid = (data["TUCASEID"].notna() & days.notna()
             & starts.between(pd.Timedelta(0), pd.Timedelta(days=1))
             & duration.between(0, 1440) & order.ge(1) & order.mod(1).eq(0)
             & data["TRCODE"].str.fullmatch(r"\d{1,6}"))
    if not valid.fillna(False).all():
        raise ValueError(f"Invalid activity or missing diary metadata on {int((~valid.fillna(False)).sum())} rows")
    if pd.DataFrame({"id": data["TUCASEID"], "order": order}).duplicated().any():
        raise ValueError("Duplicate ATUS diary activity sequence numbers")

    # The diary starts at 04:00. Clock times after midnight and before
    # 04:00 belong to the following calendar date. A clock value of
    # 24:00 is already one full day in the parsed timedelta.
    timestamps = days + starts + pd.to_timedelta(starts.lt(pd.Timedelta(hours=4)).astype(int), unit="D")
    data = data.assign(when=timestamps, duration=duration, order=order)
    data["code"] = data["TRCODE"].str.zfill(6)
    data["category"] = data["code"].map(activity_category)
    mapped = data.loc[data["category"].notna() & data["duration"].gt(0)]
    rows = []
    for case_id, diary in mapped.sort_values(["TUCASEID", "order"]).groupby("TUCASEID", sort=False):
        history = []
        for event in diary.itertuples(index=False):
            when = event.when
            date = when.date().isoformat()
            start_time = when.strftime("%H:%M:%S")
            rows.append({
                "user_id": f"atus2024-{case_id}", "date": date,
                "event_index": int(event.order) - 1, "start_time": start_time,
                "duration_minutes": event.duration, "atus_activity_code": event.code,
                **ActivityFeatureBuilder.from_history(when, history),
                "actual_activity": event.category, "data_source": SOURCE,
            })
            history.append({"activity_date": date, "start_time": start_time,
                            "duration_minutes": event.duration, "activity": event.category})
    if not rows:
        raise ValueError("No ATUS activities mapped to Happiness Lens categories")
    print(f"Mapped {len(rows):,} of {len(data):,} diary events")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activity", type=Path, required=True, help="2024 ATUS Activity ZIP or CSV")
    parser.add_argument("--respondent", type=Path, required=True, help="2024 ATUS Respondent ZIP or CSV")
    parser.add_argument("--out", type=Path, default=TRAINING_DATA_DIR / "activity_atus_2024.csv")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists. Choose a new output filename.")
    rows = build_rows(read_atus(args.activity, ACTIVITY_FILE), read_atus(args.respondent, RESPONDENT_FILE))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False)
    print(f"Wrote {len(rows):,} rows from {rows.user_id.nunique():,} respondents to {args.out}")


if __name__ == "__main__":
    main()

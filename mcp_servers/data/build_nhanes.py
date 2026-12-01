"""Build mcp_servers/data/nhanes_2017_2018.csv from public CDC NHANES files.

Run once from the repo root:  python mcp_servers/data/build_nhanes.py
Downloads six public-domain NHANES 2017-2018 files (about 8 MB) into mcp_servers/data/raw/,
merges them on SEQN (the participant id), keeps adults aged 20+, recodes NHANES answer codes
into clean columns, and writes a CSV plus a JSON codebook that the statistics server reads.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"
FILES = ["DEMO_J", "BMX_J", "BPX_J", "SMQ_J", "DIQ_J", "PAQ_J"]
NAME = "nhanes_2017_2018"

# Column meanings. The statistics server shows these to the model, so keep them plain.
COLUMNS = {
    "age": "Age in years at screening (80 means 80 or older)",
    "sex": "male or female",
    "education": "Highest education: less_than_hs, high_school, some_college, college_grad",
    "income_poverty_ratio": "Family income divided by the poverty line (0 to 5; 5 means 5 or more)",
    "bmi": "Body mass index in kg/m^2 (measured by staff)",
    "obese": "1 if BMI is 30 or more, else 0",
    "systolic_bp": "Mean systolic blood pressure in mmHg (average of up to 3 readings)",
    "diastolic_bp": "Mean diastolic blood pressure in mmHg (average of up to 3 readings)",
    "ever_smoker": "1 if smoked at least 100 cigarettes in their life, else 0",
    "current_smoker": "1 if smokes now (every day or some days), else 0",
    "diabetes": "1 if a doctor ever said they have diabetes, else 0 (borderline counted as 0)",
    "vigorous_activity": "1 if they do vigorous-intensity recreational activity, else 0",
}
BINARY = ["obese", "ever_smoker", "current_smoker", "diabetes", "vigorous_activity"]


def download() -> dict[str, pd.DataFrame]:
    RAW.mkdir(exist_ok=True)
    frames = {}
    for name in FILES:
        path = RAW / f"{name}.xpt"
        if not path.exists():
            print(f"downloading {name}.xpt")
            urllib.request.urlretrieve(BASE_URL + f"{name}.xpt", path)
        frames[name] = pd.read_sas(path, format="xport")
    return frames


def yes_no(series: pd.Series) -> pd.Series:
    """NHANES codes 1 = yes, 2 = no, 7 = refused, 9 = don't know. Refused/unknown become missing."""
    return series.map({1: 1, 2: 0})


def build(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    df = frames["DEMO_J"][["SEQN", "RIAGENDR", "RIDAGEYR", "DMDEDUC2", "INDFMPIR"]]
    for name in FILES[1:]:
        df = df.merge(frames[name], on="SEQN", how="left")
    df = df[df["RIDAGEYR"] >= 20]

    out = pd.DataFrame(
        {
            "age": df["RIDAGEYR"],
            "sex": df["RIAGENDR"].map({1: "male", 2: "female"}),
            "education": df["DMDEDUC2"].map(
                {1: "less_than_hs", 2: "less_than_hs", 3: "high_school", 4: "some_college", 5: "college_grad"}
            ),
            "income_poverty_ratio": df["INDFMPIR"],
            "bmi": df["BMXBMI"],
            "systolic_bp": df[["BPXSY1", "BPXSY2", "BPXSY3"]].mean(axis=1),
            # A diastolic reading of 0 is a measurement artifact in NHANES, so drop it.
            "diastolic_bp": df[["BPXDI1", "BPXDI2", "BPXDI3"]].replace(0, np.nan).mean(axis=1),
            "ever_smoker": yes_no(df["SMQ020"]),
            "current_smoker": np.select(
                [df["SMQ040"].isin([1, 2]), df["SMQ040"].eq(3) | df["SMQ020"].eq(2)], [1.0, 0.0], default=np.nan
            ),
            "diabetes": df["DIQ010"].map({1: 1, 2: 0, 3: 0}),
            "vigorous_activity": yes_no(df["PAQ650"]),
        }
    )
    out["obese"] = np.where(out["bmi"].isna(), np.nan, (out["bmi"] >= 30).astype(float))
    out = out[list(COLUMNS)].round(1).reset_index(drop=True)
    for column in BINARY:
        out[column] = out[column].astype("Int64")  # writes 0/1 instead of 0.0/1.0
    return out


def save(out: pd.DataFrame, folder: Path = HERE) -> None:
    out.to_csv(folder / f"{NAME}.csv", index=False)
    meta = {
        "description": "US adults aged 20+ from the CDC National Health and Nutrition Examination Survey, 2017-2018",
        "source": "CDC NCHS NHANES 2017-2018 public-use files " + ", ".join(FILES) + " (public domain), " + BASE_URL,
        "rows": len(out),
        "columns": COLUMNS,
        "caveats": [
            "Cross-sectional survey: exposure and outcome are measured at the same time, so temporal order is unknown.",
            "Analyses are unweighted, so estimates describe this sample, not the US population.",
            "Smoking, diabetes and activity are self-reported.",
        ],
    }
    (folder / f"{NAME}.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {folder / (NAME + '.csv')} with {len(out)} rows")


if __name__ == "__main__":
    save(build(download()))

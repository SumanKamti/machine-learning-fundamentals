"""Download the teaching datasets once and reuse verified local CSVs."""

import csv
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import pandas as pd
import requests

CACHE = Path(__file__).resolve().parent / ".data"
SOURCES = {
    "sales": "https://www.statlearning.com/s/Advertising.csv",
    "titanic": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv",
    "weather": "https://raw.githubusercontent.com/scil-sdsc/coursera/master/big-data-4/daily_weather.csv",
    "bank": "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
    "employee": "https://api.kaggle.com/v1/datasets/download/blurredmachine/hackerearth-employee-attrition",
}
# Check the actual CSVs, independent of ZIP compression and timestamps.
CHECKSUMS = {
    "sales": "5d88819733db0d929716e9c8fa87f20fe1ec12a9ba2feb43ed7e69e585ace3ad",
    "titanic": "81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2",
    "weather": "ea2e1df373ee253f8b09ece6a7130eeb4eeb6fc22c7ae93cdc5263ecf93722bc",
    "bank": "dc8d576e9bda0f41ee891251bd84bab9a39ce576cba715aac08adc2374a01fde",
    "employee": "126e8d9bec3c2097270b5b82bdba093780942def5ef987511ae496f538a9ebd0",
    "employee_test": "5d57d31f493eaf6ff3c83c8dc5455f371a5f23c250f447be40f4df9ba3e0d1df",
}
EMPLOYEE_FEATURES = [
    "VAR7", "VAR6", "VAR5", "VAR1", "VAR3", "growth_rate", "Time_of_service",
    "Time_since_promotion", "Travel_Rate", "Post_Level", "Education_Level",
]


def _employee_csv(raw, training):
    # Keep only the model inputs and, for training, the target. Never cache IDs.
    columns = EMPLOYEE_FEATURES + (["Attrition_rate"] if training else [])
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))
    return output.getvalue().encode()


def _unpack(name, raw):
    if name == "bank":
        with ZipFile(BytesIO(raw)) as outer, ZipFile(BytesIO(outer.read("bank.zip"))) as inner:
            return {"bank": inner.read("bank.csv")}
    if name == "employee":
        with ZipFile(BytesIO(raw)) as archive:
            return {
                "employee": _employee_csv(archive.read("Train.csv"), True),
                "employee_test": _employee_csv(archive.read("Test.csv"), False),
            }
    return {name: raw}


def _download(name):
    url = SOURCES[name]
    try:
        response = requests.get(url, timeout=(10, 45))
        response.raise_for_status()
        files = _unpack(name, response.content)
    except (requests.RequestException, BadZipFile, KeyError, UnicodeError, csv.Error) as exc:
        raise RuntimeError(f"Could not load {name} from {url}. Check connectivity and retry. See DATA.md.") from exc

    for key, content in files.items():
        if hashlib.sha256(content).hexdigest() != CHECKSUMS[key]:
            raise RuntimeError(f"Unexpected data from {url}. Check the source version in DATA.md.")
    CACHE.mkdir(exist_ok=True)
    for key, content in files.items():
        with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            tmp.write(content)
        Path(tmp.name).replace(CACHE / f"{key}.csv")


def load_data(name):
    """Return a fresh DataFrame. A missing or damaged cache triggers a download."""
    expected = CHECKSUMS[name]
    path = CACHE / f"{name}.csv"
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        _download("employee" if name == "employee_test" else name)

    if name == "bank":
        return pd.read_csv(path, sep=";").rename(columns={"y": "deposit"})
    if name == "titanic":
        columns = ["survived", "pclass", "sex", "age", "fare", "embarked", "sibsp", "parch"]
        return pd.read_csv(path, usecols=columns)
    if name == "sales":
        return pd.read_csv(path, header=0, names=["srno", "tv", "radio", "newspaper", "sales"])
    return pd.read_csv(path)


if __name__ == "__main__":
    for dataset in CHECKSUMS:
        print(dataset, load_data(dataset).shape)

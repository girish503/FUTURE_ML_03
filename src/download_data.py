"""Download the Kaggle Resume dataset from the Hugging Face mirror into data/raw/."""

from __future__ import annotations

from pathlib import Path
import urllib.request

import pandas as pd

SOURCE_URL = "https://huggingface.co/datasets/Divyaamith/Kaggle-Resume/resolve/main/Resume.csv"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "Resume.csv"


def download_raw_resumes() -> dict:
    """Download Resume.csv untouched to data/raw/ and return basic file metadata."""
    RAW_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(RAW_CSV_PATH, "wb") as f_out:
        f_out.write(resp.read())

    df = pd.read_csv(RAW_CSV_PATH)
    return {
        "source_url": SOURCE_URL,
        "raw_file": str(RAW_CSV_PATH.relative_to(PROJECT_ROOT)),
        "size_bytes": int(RAW_CSV_PATH.stat().st_size),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
    }


if __name__ == "__main__":
    print(download_raw_resumes())

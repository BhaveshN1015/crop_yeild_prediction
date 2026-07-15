"""
data_cleaning.py

Phase 3 — Data Cleaning
------------------------
Why this file exists as a standalone module (not notebook cells):
Cleaning logic must be IDENTICAL whether it's run during training (via a notebook
or src/train.py) or during live inference in the backend (src/predict.py). If we
wrote this logic inline in a notebook, we'd end up copy-pasting it into the backend
later, and the two copies would eventually drift apart -- a classic source of
"train/serve skew" bugs. Putting it here means every part of the project imports
the SAME functions, guaranteeing consistent preprocessing (a constraint explicitly
called out in the project instructions).

Each function does ONE job (single responsibility) so it's easy to test, reuse,
and explain individually in an interview.
"""

import pandas as pd


def load_raw_data(path: str) -> pd.DataFrame:
    """
    Load the raw crop yield CSV from disk.

    Why a dedicated loader function: centralizes the file-reading step so that
    if the data source ever changes (e.g. a database instead of a CSV), only
    this one function needs to change -- nothing downstream cares where the
    data came from, only that it receives a DataFrame with the expected columns.
    """
    try:
        df = pd.read_csv(path)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Could not find dataset at '{path}'. "
            f"Check the path is correct relative to where this script/notebook is run from."
        ) from e
    return df


def strip_whitespace(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip leading/trailing whitespace from all string (categorical) columns.

    Why this is necessary: Phase 1/2 found values like 'Kharif     ' (with
    trailing spaces) and 'Coconut ' in the raw data. If left as-is, a One-Hot
    Encoder (Phase 4) would NOT recognize 'Kharif' and 'Kharif     ' as the same
    category -- it would silently create duplicate columns, splitting what should
    be one category's signal into two, weakening the model without throwing any
    error. Stripping whitespace must happen before any encoding step.
    """
    df = df.copy()
    string_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in string_cols:
        df[col] = df[col].str.strip()
    return df


def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """
    Return a Series of missing-value counts per column.

    Why we still check this here even though Phase 2 already confirmed zero
    missing values: this module needs to be self-contained and safe to reuse
    later if the raw dataset is ever refreshed/expanded (e.g. new years added).
    A future version of the CSV might introduce missing values that this
    dataset snapshot didn't have -- this function guards against silently
    proceeding with unnoticed nulls.
    """
    return df.isnull().sum()


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle any missing values found, using group-wise median imputation.

    Why group-wise median (not a global mean/drop) IF missing values are ever
    found:
    - Mean is sensitive to the heavy right-skew we found in Phase 2 (Area,
      Fertilizer, Pesticide, Production) -- a single extreme value can drag the
      mean far from what's "typical," so it's a poor fill value here.
    - A single global median ignores that a typical Rice yield is very
      different from a typical Sunflower yield -- filling both with one
      dataset-wide median would inject wrong information.
    - Group-wise median (grouped by Crop + Season) fills a missing value with
      what's typical for THAT crop in THAT season, which is a far more
      realistic estimate given how much Yield depends on Crop (established in
      Phase 2's crop-wise yield analysis).
    - We do NOT use KNN Imputation here because it requires already-encoded/
      scaled numeric distances between rows, which we haven't computed yet at
      this stage of the pipeline (Phase 4 comes after Phase 3) -- and for this
      dataset (0 missing values, confirmed in Phase 2), the added complexity
      of KNN isn't justified. This function is written defensively for future
      dataset refreshes that might introduce missingness.

    For the current dataset snapshot, this function is a no-op (0 missing
    values), but it is implemented and tested so the pipeline doesn't silently
    break if that ever changes.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
    numeric_cols = [c for c in numeric_cols if c != "Crop_Year"]  # Crop_Year is not a value to impute

    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df.groupby(["Crop", "Season"])[col].transform(
                lambda x: x.fillna(x.median())
            )
            # Fallback: if a whole Crop+Season group is entirely missing for this
            # column, group median itself will be NaN -- fall back to global median.
            df[col] = df[col].fillna(df[col].median())

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove fully duplicate rows.

    Why: Phase 2 confirmed 0 exact duplicate rows in the current dataset, but
    this step is kept as a safeguard for future dataset refreshes. Removing
    duplicates prevents the model from implicitly "double-counting" the same
    real-world observation, which would bias training toward whatever happened
    to be duplicated.
    """
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    after = len(df)
    if before != after:
        print(f"Removed {before - after} duplicate rows.")
    return df


def remove_unit_mismatched_crops(df: pd.DataFrame, crops_to_exclude=None) -> pd.DataFrame:
    """
    Exclude crops whose Yield is measured in fundamentally different units.

    Why: Phase 1/2 found that Coconut's Yield is measured in nuts/hectare,
    while every other crop in this dataset is tonnes/hectare. Its mean Yield
    (~8,652) is roughly 2,700x higher than Maize's. Leaving it in would let a
    model partially "solve" the prediction task by detecting Coconut's
    magnitude alone rather than learning genuine agronomic relationships, and
    it would badly distort any error metric (MAE/RMSE) computed across all
    crops together in Phase 7.

    We verified (per your request) that Arecanut and Cashewnut do NOT have
    this issue -- their yield ranges are consistent with the tonnes/hectare
    scale used by the rest of the dataset -- so only Coconut is excluded here.

    This is a documented, deliberate scope decision (see Phase 1 notebook),
    not silent data loss -- the excluded rows remain in the raw CSV, only the
    cleaned/processed dataset used for modeling omits them.
    """
    if crops_to_exclude is None:
        crops_to_exclude = ["Coconut"]

    df = df.copy()
    before = len(df)
    df = df[~df["Crop"].isin(crops_to_exclude)].reset_index(drop=True)
    after = len(df)
    print(f"Excluded {before - after} rows for crops: {crops_to_exclude}")
    return df


def validate_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure each column has the correct, expected data type.

    Why this matters: a column that LOOKS numeric but got loaded as a string
    (e.g. if a stray character or extra whitespace ended up in a numeric
    column) would silently break arithmetic operations and model training
    later with confusing errors far away from the actual root cause. Checking
    and fixing dtypes explicitly, right after cleaning, catches this early
    where it's easy to diagnose.
    """
    df = df.copy()
    expected_types = {
        "Crop": "object",
        "Crop_Year": "int64",
        "Season": "object",
        "State": "object",
        "Area": "float64",
        "Production": "int64",
        "Annual_Rainfall": "float64",
        "Fertilizer": "float64",
        "Pesticide": "float64",
        "Yield": "float64",
    }

    for col, expected in expected_types.items():
        actual = str(df[col].dtype)
        if actual != expected and not (expected == "object" and actual == "str"):
            try:
                df[col] = df[col].astype(expected)
            except (ValueError, TypeError) as e:
                raise TypeError(
                    f"Column '{col}' expected dtype '{expected}' but found '{actual}', "
                    f"and automatic conversion failed: {e}"
                )
    return df


def keep_zero_yield_rows_note() -> str:
    """
    Documentation-only function (no data transformation).

    Returns the reasoning for why zero-Yield/zero-Production rows are
    deliberately KEPT (decision made in Phase 1, re-confirmed in Phase 2):
    116 such rows are spread thinly across 37 crops, 15 states, and 23 years
    with no dominant cluster, consistent with genuine crop-failure events
    (e.g. drought, flood, pest outbreak in a specific district-year) rather
    than a systemic data error. Dropping them would remove legitimate
    low-yield signal the model needs to learn realistic worst-case behaviour.
    """
    return (
        "116 zero-Yield/zero-Production rows are KEPT as genuine crop-failure "
        "signal. Investigated in Phase 1/2: thinly spread across 37 crops, 15 "
        "states, 23 years -- no single cluster suggesting a data error."
    )


def clean_pipeline(raw_path: str, exclude_crops=None) -> pd.DataFrame:
    """
    Run the full Phase 3 cleaning pipeline end-to-end, in order.

    Why a single orchestrator function: this is the ONE function that
    src/train.py (Phase 6) and any future refresh script will call, guaranteeing
    every consumer of the data applies cleaning steps in the exact same order.
    Order matters here: dtype validation and duplicate removal should happen
    before whitespace-dependent grouping/imputation, and unit-mismatch removal
    should happen last since it depends on the (now-clean) 'Crop' column values.
    """
    df = load_raw_data(raw_path)
    df = validate_dtypes(df)
    df = strip_whitespace(df)
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = remove_unit_mismatched_crops(df, crops_to_exclude=exclude_crops)
    return df


if __name__ == "__main__":
    # Why this guard: allows the file to be run directly for a quick manual
    # check (`python src/data_cleaning.py`) without executing anything when
    # it's merely imported elsewhere (e.g. from train.py or a notebook).
    cleaned_df = clean_pipeline("data/raw/crop_yield.csv")
    print(cleaned_df.shape)
    print(cleaned_df.head())

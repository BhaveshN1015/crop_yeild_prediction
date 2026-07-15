"""
database.py

Phase 11 (Addition) — Prediction Logging
-------------------------------------------
Why this file exists as a standalone module (same reasoning as every other
src/ file): the app needs to log predictions, and inspecting/exporting that
log later (e.g. from a notebook, or a future analytics view) should use the
exact same read logic the app itself would use -- not a second, hand-rolled
copy of the query.

Why SQLite specifically, not Postgres/MySQL: this app is a single local
Streamlit process, not a multi-user deployed service with concurrent write
load. SQLite is a serverless, file-based database built into Python's
standard library (`sqlite3`) -- there's no server to install, run, or
configure, and the entire database is one file (`predictions.db`) sitting
in the project folder. Reaching for a client-server database here would add
a real operational dependency (a running server process, credentials, a
network connection) for a workload this module was never going to need.
This mirrors the project's existing "no FastAPI needed, Streamlit calls the
model directly" reasoning -- same principle, applied to storage instead of
the model.

Why NOT log Crop_Year: it's fixed internally (FIXED_CROP_YEAR in
streamlit_app.py) and never varies, so it would just be a constant column
providing no information -- logging it would be noise, not signal.
"""

import os
import sqlite3
from datetime import datetime

import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "predictions.db")


def get_connection() -> sqlite3.Connection:
    """
    Open a connection to the local SQLite database file.

    Why a dedicated function rather than calling sqlite3.connect() inline
    everywhere: centralizes the DB_PATH so every part of the project (the
    app, a future analysis notebook, a CLI export script) points at the
    exact same file -- avoiding a repeat of the "duplicated logic drifts
    apart" bug class this project's other src/ modules were built to avoid.
    """
    return sqlite3.connect(DB_PATH)


def init_db() -> None:
    """
    Create the predictions table if it doesn't already exist.

    Why `CREATE TABLE IF NOT EXISTS` rather than assuming the table is
    already there: this function is called once at app startup
    (streamlit_app.py), and must be safe to run every time the app starts,
    including the very first time (no predictions.db file exists yet) and
    every subsequent time (the file and table already exist) -- without
    erroring or wiping existing logged predictions.
    """
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            crop TEXT NOT NULL,
            season TEXT NOT NULL,
            state TEXT NOT NULL,
            area REAL NOT NULL,
            annual_rainfall REAL NOT NULL,
            fertilizer REAL NOT NULL,
            pesticide REAL NOT NULL,
            predicted_yield REAL NOT NULL,
            predicted_production REAL NOT NULL,
            model_version TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def log_prediction(
    crop: str,
    season: str,
    state: str,
    area: float,
    annual_rainfall: float,
    fertilizer: float,
    pesticide: float,
    predicted_yield: float,
    predicted_production: float,
    model_version: str = "random_forest_v2",
) -> None:
    """
    Insert one row recording a single prediction made by the app.

    Why every input AND both outputs are stored together in one row (not
    normalized into separate "inputs" and "outputs" tables): this is a flat
    activity log, not relational data with independent entities that get
    updated separately -- each prediction is one complete, immutable event.
    Normalizing it would add join complexity with no real benefit here.

    Why timestamp is generated here (not passed in): guarantees every
    logged row has a consistent, correctly-formatted timestamp regardless
    of which caller invokes this function, rather than trusting every call
    site to remember to generate one correctly.
    """
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO predictions (
            timestamp, crop, season, state, area, annual_rainfall,
            fertilizer, pesticide, predicted_yield, predicted_production,
            model_version
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().isoformat(timespec="seconds"),
            crop, season, state, area, annual_rainfall,
            fertilizer, pesticide, predicted_yield, predicted_production,
            model_version,
        ),
    )
    conn.commit()
    conn.close()


def fetch_all_predictions() -> pd.DataFrame:
    """
    Return the full prediction log as a DataFrame, most recent first.

    Why this returns a DataFrame rather than raw rows: every other part of
    this project (notebooks, evaluate.py, feature_importance.py) already
    works in pandas -- returning a DataFrame here keeps that consistent and
    makes the log immediately usable for analysis (e.g. "which crops get
    predicted most often?") without any extra conversion step.
    """
    conn = get_connection()
    df = pd.read_sql("SELECT * FROM predictions ORDER BY id DESC", conn)
    conn.close()
    return df


if __name__ == "__main__":
    # Quick manual check: initialize the DB and print however many
    # predictions have been logged so far (0 on a fresh database).
    init_db()
    print(f"Database ready at: {os.path.abspath(DB_PATH)}")
    print(fetch_all_predictions())

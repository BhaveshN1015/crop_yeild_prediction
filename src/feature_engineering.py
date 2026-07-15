"""
feature_engineering.py

Phase 4 — Feature Engineering
-------------------------------
Why this file exists as a standalone module (same reasoning as data_cleaning.py):
encoding and scaling must be applied identically during training and at
inference time. We build the encoder/scaler as scikit-learn objects that get
FIT ONCE (on the training split, in Phase 5/6) and then SAVED (Phase 9) so the
FastAPI backend (Phase 10) can load and reuse the exact same fitted transformer
on incoming prediction requests. Re-implementing this logic separately in the
backend would risk subtle mismatches between training-time and inference-time
preprocessing -- a classic and hard-to-debug production bug.

This module does NOT fit anything itself -- it only *defines* the
transformation logic. Fitting happens later, deliberately, only on the
training split (see the note in build_preprocessor() below on why this order
matters for avoiding data leakage).
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Column groups, defined once here so every part of the project (notebooks,
# training script, backend) agrees on which columns are categorical vs numeric.
CATEGORICAL_FEATURES = ["Crop", "Season", "State"]
NUMERIC_FEATURES = ["Crop_Year", "Area", "Annual_Rainfall", "Fertilizer", "Pesticide"]
TARGET = "Yield"

# New, OPTIONAL ratio features (post-Phase-7 addition, suggested improvement
# step). Kept as a SEPARATE list rather than merged into NUMERIC_FEATURES
# directly, so existing notebooks/backend code that imports NUMERIC_FEATURES
# continues to work unchanged unless a caller explicitly opts in via
# `use_ratio_features=True` below -- this avoids silently breaking Phase
# 5-10's already-saved models and backend, which expect exactly 5 numeric
# columns, not 8.
RATIO_FEATURES = ["Fertilizer_per_Area", "Pesticide_per_Area", "Rainfall_per_Area"]

# Why 'Production' is deliberately NOT in NUMERIC_FEATURES:
# Phase 2's correlation analysis showed Production is essentially Area x Yield.
# Including it as an input feature would leak the answer into the model
# (the model could nearly back-solve Yield from Production/Area instead of
# learning genuine agronomic relationships). It is excluded here, at the
# single shared source of truth for "what counts as a feature," so no
# downstream script can accidentally reintroduce it.


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add three new ratio features: Fertilizer/Area, Pesticide/Area,
    Rainfall/Area -- suggested improvement step after Phase 7's evaluation.

    Why ratios instead of (or in addition to) the raw totals: Fertilizer,
    Pesticide, and Area are all reported as TOTALS for the whole farmed
    plot, not per-unit-of-land rates. Two farms could report identical
    total Fertilizer (say, 100,000 kg) but one spread over 1,000 hectares
    (a light application rate) and the other over 100 hectares (a heavy
    application rate) -- the raw totals alone can't distinguish these very
    different real-world situations, but the ratio (kg per hectare) can.
    This is standard agronomic practice: fertilizer/pesticide application
    is normally discussed in per-hectare terms, not farm-wide totals.

    Why this is a SEPARATE function, not baked into separate_features_target
    directly: keeps it optional and explicit -- a caller must deliberately
    call this before separating features, making it clear in notebook code
    when the "improved" feature set is being used versus the original
    Phase 4 feature set.

    Why we don't need to guard against division by zero here: Area is
    validated as `> 0` both in Phase 3's cleaning (implicitly, since these
    are real farm records) and explicitly in the backend's Pydantic schema
    (`gt=0`) -- Area=0 should never reach this function.
    """
    df = df.copy()
    df["Fertilizer_per_Area"] = df["Fertilizer"] / df["Area"]
    df["Pesticide_per_Area"] = df["Pesticide"] / df["Area"]
    df["Rainfall_per_Area"] = df["Annual_Rainfall"] / df["Area"]
    return df


def separate_features_target(df: pd.DataFrame, use_ratio_features: bool = False):
    """
    Split a cleaned DataFrame into X (features) and y (target).

    Why a dedicated function: guarantees every part of the pipeline (training,
    evaluation, backend) selects features the exact same way, using the same
    column lists defined above -- rather than each script hardcoding its own
    (error-prone) list of column names.

    Why `use_ratio_features` defaults to False: preserves exact backward
    compatibility with every notebook/model from Phases 5-9 and the current
    backend (Phase 10), all of which expect exactly the original 5 numeric
    columns. Pass `use_ratio_features=True` to opt into the 3 additional
    ratio columns from `add_ratio_features()` above -- if you do this, the
    saved preprocessor/model produced afterward will expect 8 numeric
    columns, and the backend (main.py) would need corresponding updates to
    match before being used together.
    """
    if use_ratio_features:
        df = add_ratio_features(df)
        numeric_cols = NUMERIC_FEATURES + RATIO_FEATURES
    else:
        numeric_cols = NUMERIC_FEATURES

    X = df[CATEGORICAL_FEATURES + numeric_cols].copy()
    y = df[TARGET].copy()
    return X, y


def build_preprocessor(scale_numeric: bool, use_ratio_features: bool = False) -> ColumnTransformer:
    """
    Build (but do NOT fit) a ColumnTransformer that:
      - One-Hot Encodes the categorical columns (Crop, Season, State)
      - Optionally scales the numeric columns with StandardScaler

    Why One-Hot Encoding, not Label Encoding, for Crop/Season/State:
    Label Encoding assigns an arbitrary integer to each category (e.g.
    Rice=0, Wheat=1, Maize=2). This implies a false ORDER and false DISTANCE
    relationship (a model might infer "Maize is twice Wheat" or "closer to
    Rice than Wheat is"), which makes no agronomic sense -- these are nominal
    categories with no natural ordering. One-Hot Encoding creates a separate
    binary column per category, so the model treats each crop/season/state as
    an independent, equally-distant category, avoiding this false assumption.
    Label Encoding is only appropriate for ORDINAL data (e.g. Low/Medium/High)
    -- none of our categorical columns are ordinal.

    Why `handle_unknown="ignore"`: if the backend later receives a Crop/State
    value that wasn't in the training data (e.g. a new district added later),
    this prevents a hard crash -- the encoder just outputs all-zeros for that
    category instead of raising an error. This is a defensive production
    choice, directly relevant to Phase 10's "validate inputs, return
    meaningful errors" requirement.

    Why scaling is a PARAMETER (scale_numeric), not applied unconditionally:
    - Linear Regression is distance/coefficient-magnitude sensitive -- its
      coefficients are only directly comparable, and gradient-based solvers
      converge properly, when features are on similar scales. StandardScaler
      (mean=0, std=1) is appropriate here.
    - Decision Tree and Random Forest split on threshold values (e.g.
      "Area > 5000"), completely independent of the feature's scale. Scaling
      them adds computational cost with ZERO benefit, and needlessly
      complicates the "feature importance" interpretation in Phase 8 (raw
      units are more interpretable than scaled units when explaining which
      variables matter most).
    - XGBoost, like other tree ensembles, is also scale-invariant.
    This is why `build_preprocessor()` takes `scale_numeric` as an explicit
    argument -- we will call this function twice: once for the Linear
    Regression pipeline (scale_numeric=True) and once for the tree-based
    model pipelines (scale_numeric=False).

    IMPORTANT -- why this function only BUILDS, never FITS, the transformer:
    Fitting a StandardScaler on the full dataset (before train/test split)
    would leak information from the test set into training -- the scaler's
    mean/std would be computed partially from data the model should never
    have "seen." The correct order (which we follow in Phase 5/6) is:
    split first, then `.fit_transform()` this transformer on the TRAINING
    split only, then `.transform()` (not fit) on the test split using those
    same fitted parameters. Note One-Hot Encoding itself does not use the
    target variable at all, so fitting its category list on the full dataset
    carries no target-leakage risk -- but we still fit everything together,
    after the split, for consistency and simplicity.
    """
    numeric_cols = NUMERIC_FEATURES + RATIO_FEATURES if use_ratio_features else NUMERIC_FEATURES

    transformers = [
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ]

    if scale_numeric:
        transformers.append(("num", StandardScaler(), numeric_cols))
    else:
        transformers.append(("num", "passthrough", numeric_cols))

    preprocessor = ColumnTransformer(transformers=transformers)
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer):
    """
    Return human-readable feature names AFTER transformation (e.g.
    'cat__Crop_Rice', 'num__Area') -- needed in Phase 8 to label feature
    importance plots meaningfully instead of showing 'feature_23'.

    Must be called AFTER the preprocessor has been fit, since One-Hot
    Encoding's output column names depend on which categories were seen
    during fitting.
    """
    return preprocessor.get_feature_names_out()


if __name__ == "__main__":
    # Quick manual check: build both preprocessor variants and confirm they
    # construct without error. Actual fitting is demonstrated in
    # notebooks/04_feature_engineering.ipynb.
    linear_preprocessor = build_preprocessor(scale_numeric=True)
    tree_preprocessor = build_preprocessor(scale_numeric=False)
    print("Linear model preprocessor:", linear_preprocessor)
    print("Tree model preprocessor:", tree_preprocessor)

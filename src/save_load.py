"""
save_load.py

Phase 9 — Model Saving
--------------------------
Why this file exists as a standalone module: BOTH the training notebooks
(to save) and the FastAPI backend (to load, Phase 10) need to use the exact
same save/load logic. Defining it once here guarantees the backend loads
artifacts in a way that's guaranteed compatible with how they were saved --
mismatched save/load logic (e.g. saving with pickle but loading with a
different joblib version/protocol) is a common source of subtle production
bugs.

We use joblib (not Python's built-in pickle) because joblib is optimized
for objects containing large numpy arrays -- exactly what scikit-learn
models and fitted transformers (OneHotEncoder, StandardScaler) are made of.
It's also scikit-learn's own officially recommended serialization tool for
this reason.
"""

import os
import joblib


def save_artifacts(model, preprocessor, model_dir: str, model_name: str = "random_forest"):
    """
    Save a trained model and its fitted preprocessor to disk.

    Why we save the model and preprocessor as TWO separate files rather than
    one combined object: keeps each artifact independently inspectable and
    reusable (e.g. Phase 8's feature importance work only needed the model,
    not the preprocessor). It also matches how they're used downstream: the
    backend (Phase 10) needs to run the SAME preprocessor transform on
    incoming request data before feeding it to the model -- keeping them
    separate but paired by a shared naming convention makes this pairing
    explicit rather than implicit.

    Why `os.makedirs(..., exist_ok=True)`: makes this function safe to call
    even if `models/` doesn't exist yet, without crashing -- a small but
    real robustness detail for a script that might run in a fresh
    environment (e.g. right after cloning the repo).
    """
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, f"{model_name}_model.joblib")
    preprocessor_path = os.path.join(model_dir, f"{model_name}_preprocessor.joblib")

    joblib.dump(model, model_path)
    joblib.dump(preprocessor, preprocessor_path)

    print(f"Model saved to:        {model_path}")
    print(f"Preprocessor saved to: {preprocessor_path}")

    return model_path, preprocessor_path


def load_artifacts(model_dir: str, model_name: str = "random_forest"):
    """
    Load a previously saved model and its preprocessor from disk.

    Why this raises a clear, specific error rather than letting a raw
    FileNotFoundError propagate: this function will be called by the
    FastAPI backend at STARTUP (Phase 10) -- if the model files are
    missing (e.g. someone forgot to run this pipeline before starting the
    server), we want an immediately understandable error message pointing
    to the fix, not a generic stack trace that's confusing to debug in a
    deployed environment.
    """
    model_path = os.path.join(model_dir, f"{model_name}_model.joblib")
    preprocessor_path = os.path.join(model_dir, f"{model_name}_preprocessor.joblib")

    if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
        raise FileNotFoundError(
            f"Model artifacts not found in '{model_dir}'. "
            f"Expected files: '{model_name}_model.joblib' and "
            f"'{model_name}_preprocessor.joblib'. "
            f"Run the training pipeline (notebooks 01-09, or src/train.py) "
            f"before starting the backend."
        )

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)

    return model, preprocessor

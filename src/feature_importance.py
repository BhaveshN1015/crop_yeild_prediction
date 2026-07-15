"""
feature_importance.py

Phase 8 — Feature Importance
--------------------------------
Why this file exists as a standalone module: extracting and plotting feature
importance is logic we may reuse again later (e.g. after hyperparameter
tuning produces a new Random Forest in a Future Enhancement) -- keeping it
separate from train.py and evaluate.py follows the same single-responsibility
pattern used throughout this project.
"""

import pandas as pd
import matplotlib.pyplot as plt


def get_feature_importance(model, feature_names) -> pd.DataFrame:
    """
    Extract feature importances from a fitted tree-based model (Random
    Forest, Decision Tree) and pair them with human-readable feature names.

    Why this only works for tree-based models: Random Forest's
    `.feature_importances_` attribute is computed from how much each feature
    reduces prediction error (impurity) across all trees/splits in the
    forest -- this concept only exists for tree-based models. Linear
    Regression does not have this attribute; its equivalent would be
    examining coefficient magnitudes instead (a different technique, not
    implemented here since Linear Regression was not the selected model).

    Why we sort descending: makes the resulting table/plot immediately
    readable -- most important feature first, without the reader needing to
    scan for it.
    """
    importances = model.feature_importances_
    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    return df


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 15, save_path: str = None):
    """
    Plot the top N most important features as a horizontal bar chart.

    Why horizontal bars: with long feature names (e.g. one-hot encoded
    'cat__Crop_Sugarcane'), horizontal bars keep labels readable without
    rotating or truncating text, unlike vertical bars which would need
    heavily rotated x-axis labels.

    Why top_n=15 by default, not all ~95 encoded features: after One-Hot
    Encoding (Phase 4), there are dozens of individual Crop/State/Season
    columns. Plotting all of them would be visually unreadable and would
    bury the genuinely influential features among many near-zero-importance
    ones. Limiting to the top N keeps the chart focused and interpretable --
    exactly what this analysis is meant to communicate.
    """
    top_features = importance_df.head(top_n)

    plt.figure(figsize=(10, 8))
    plt.barh(top_features["Feature"][::-1], top_features["Importance"][::-1], color="darkcyan")
    plt.xlabel("Importance")
    plt.title(f"Top {top_n} Feature Importances (Random Forest)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100)
    plt.show()

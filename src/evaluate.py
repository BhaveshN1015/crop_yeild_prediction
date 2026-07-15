"""
evaluate.py

Phase 7 — Model Evaluation
-----------------------------
Why this file exists as a standalone module: comparison-table construction
and plotting logic will be reused whenever we retrain/re-evaluate models in
the future (e.g. after hyperparameter tuning, a Future Enhancement). Keeping
it separate from train.py also follows single-responsibility: train.py's job
is fitting models, this file's job is judging them.
"""

import pandas as pd
import matplotlib.pyplot as plt


def build_comparison_table(results: dict) -> pd.DataFrame:
    """
    Build a comparison DataFrame from a dict of {model_name: metrics_dict}.

    Why a dict-of-dicts input rather than hardcoding model names inline:
    keeps this function reusable regardless of how many models we train
    (e.g. if XGBoost is added later per the project's Future Enhancements,
    no code here needs to change -- just pass a bigger dict).

    Expected metrics_dict keys: 'MAE', 'RMSE', 'R2' (matches evaluate_model()
    in train.py, minus the 'dataset' key which we don't need in this table).
    """
    rows = []
    for model_name, metrics in results.items():
        rows.append({
            "Model": model_name,
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"],
        })
    return pd.DataFrame(rows).set_index("Model")


def plot_metric_comparison(comparison_df: pd.DataFrame, save_path: str = None):
    """
    Plot MAE, RMSE, and R2 as three separate bar charts side by side.

    Why three SEPARATE subplots rather than one combined chart: MAE/RMSE
    (error, in tonnes/hectare) and R2 (a 0-1 proportion) are on completely
    different scales -- plotting them together on one axis would make the
    R2 bars invisible next to MAE/RMSE bars, or vice versa. Separate panels
    let each metric be read clearly on its own natural scale.

    Why bar charts specifically: comparison across a small number of
    discrete, named models (not a continuous variable) is exactly the case
    bar charts are designed for -- easy to compare heights at a glance.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metrics = ["MAE", "RMSE", "R2"]
    colors = ["steelblue", "salmon", "seagreen"]

    for ax, metric, color in zip(axes, metrics, colors):
        comparison_df[metric].plot(kind="bar", ax=ax, color=color)
        ax.set_title(f"{metric} by Model")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100)
    plt.show()

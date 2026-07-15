"""
train.py

Phase 6 — Model Training
--------------------------
Why this file exists as a standalone module: training logic should be
callable both from a notebook (for experimentation/comparison, as we do
here) and later from a standalone script if we ever want to retrain the
model outside of Jupyter (e.g. a scheduled retraining job). Keeping it here
also means the exact training configuration (hyperparameters, random seeds)
is defined in exactly one place.

Per project decision: we train Linear Regression FIRST and treat it as the
baseline. Every subsequent model (Decision Tree, Random Forest) is judged
against whether it actually improves over this baseline -- never assumed
to be better just because it's more complex. XGBoost is intentionally
excluded from this phase per explicit instruction.
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

RANDOM_SEED = 42  # Same seed used in Phase 5's train/test split, for consistency


def train_linear_regression(X_train, y_train) -> LinearRegression:
    """
    Train a Linear Regression model -- our BASELINE model.

    Why start with Linear Regression as the baseline, before anything more
    complex:
    - It's the simplest possible regression model: it assumes yield is a
      weighted linear sum of the input features. If a much more complex
      model (Random Forest) can't beat this simple baseline, that's an
      important finding in itself -- it would suggest either the extra
      complexity isn't needed, or something is wrong with how the complex
      model was trained.
    - It's fast to train and easy to interpret (each feature gets one
      coefficient), giving us an immediate sanity check on whether the
      pipeline (Phases 1-5) produced sensible, learnable data before we
      invest time in more complex models.
    - This follows standard ML practice: always establish a simple baseline
      first, then justify added complexity by showing measurable improvement
      over it -- never assume a fancier algorithm is automatically better.

    No hyperparameters to set here -- ordinary Linear Regression (via
    Ordinary Least Squares) has none to tune, which is part of its
    simplicity.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_decision_tree(X_train, y_train, max_depth=None) -> DecisionTreeRegressor:
    """
    Train a Decision Tree Regressor.

    Why try this after the linear baseline: unlike Linear Regression, a
    Decision Tree can capture NON-LINEAR relationships and INTERACTIONS
    between features without us having to manually engineer them (e.g. "high
    rainfall matters differently for Rice than for Cotton" -- a linear model
    can't express this kind of conditional relationship without explicit
    interaction terms, but a tree can discover it automatically by splitting
    on Crop first, then Rainfall within each branch).

    Why `random_state=RANDOM_SEED`: Decision Trees have some randomness in
    how ties between equally-good splits are broken. Fixing the seed makes
    results reproducible run to run.

    Why `max_depth` is left as a parameter (default None = unlimited depth):
    a single Decision Tree with no depth limit is prone to OVERFITTING --
    it can keep splitting until every training row is perfectly
    memorized, which looks great on training data but generalizes poorly to
    the test set. We deliberately train the default (unlimited) version
    first to directly observe this overfitting behavior in Phase 7's
    train-vs-test metric comparison, rather than hiding it by pre-tuning
    depth here. Hyperparameter tuning of max_depth is explicitly scoped as a
    Future Enhancement, not done ad-hoc here.
    """
    model = DecisionTreeRegressor(max_depth=max_depth, random_state=RANDOM_SEED)
    model.fit(X_train, y_train)
    return model


def train_random_forest(
    X_train, y_train,
    n_estimators=100,
    max_depth=None,
    min_samples_leaf=1,
    min_samples_split=2,
) -> RandomForestRegressor:
    """
    Train a Random Forest Regressor.

    Why try this after the Decision Tree: Random Forest trains MANY decision
    trees (each on a random subset of rows and features) and averages their
    predictions. This directly addresses the single-tree overfitting problem
    described above -- averaging many independently-overfit trees cancels
    out much of each individual tree's noise, typically giving both better
    generalization AND more stable predictions than one tree alone.

    Why `n_estimators=100` as the DEFAULT (not necessarily what you should
    call this with): this is scikit-learn's own well-tested default, and
    was used deliberately in Phase 6 as a fair, untuned baseline. It is
    still the default here for backward compatibility with the earlier
    notebooks, but Phase 6/7 found a real train/test gap (Train R2 0.946 vs
    Test R2 0.555) -- see min_samples_leaf/min_samples_split below for the
    tuning knobs that address this directly.

    Why `min_samples_leaf` and `min_samples_split` are now exposed as
    parameters (new, post-Phase-7 addition): these two hyperparameters
    control how "small"/specific a tree's leaves are allowed to get.
    - `min_samples_leaf` (default 1): the minimum number of training rows
      that must end up in any final leaf. At the default of 1, a single
      unusual row can get its own leaf -- effectively memorizing it, which
      is exactly the overfitting behavior each individual tree exhibits.
      Raising this (e.g. to 4) forces each leaf to average over at least 4
      rows, smoothing out single-row memorization.
    - `min_samples_split` (default 2): the minimum number of rows required
      before a node is even ALLOWED to split further. Raising this (e.g. to
      8) stops the tree from creating splits based on very small, possibly
      noisy subgroups.
    Both directly target the train/test gap found in Phase 7 -- they make
    each individual tree less prone to memorizing training-set specifics,
    which should narrow the gap between Train R2 and Test R2 without
    needing a fundamentally different algorithm.

    Why `max_depth` is also still a parameter: same purpose as in
    `train_decision_tree()` -- caps how many splits deep any tree can go.
    Unlike a single Decision Tree, unlimited depth in a Random Forest is
    less catastrophic (averaging many trees already reduces overfitting),
    but still contributes to it -- and a shallower forest is also a smaller
    saved model file, directly relevant to Phase 12 deployment size limits.

    Why `random_state=RANDOM_SEED`: fixes which random row/feature subsets
    each tree sees, making results reproducible.
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        random_state=RANDOM_SEED,
        n_jobs=-1,  # use all available CPU cores -- safe here since we are NOT using GPU,
                    # and this dataset/model size trains in seconds on CPU alone
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X, y, dataset_name="Test") -> dict:
    """
    Compute MAE, RMSE, and R^2 for a fitted model on a given X/y set.

    Why these three specific metrics (matches Phase 7 requirements):
    - MAE (Mean Absolute Error): average absolute difference between
      predicted and actual yield, in the SAME units as Yield (tonnes/hectare)
      -- the most directly interpretable metric for a non-technical
      stakeholder ("on average, predictions are off by X tonnes/hectare").
    - RMSE (Root Mean Squared Error): similar to MAE but squares errors
      before averaging, which penalizes large errors more heavily. Useful
      because in agriculture, being wildly wrong for a few crop/state
      combinations is worse than being slightly-off everywhere -- RMSE
      surfaces that in a way MAE alone would understate.
    - R^2 Score: the proportion of variance in Yield that the model explains
      (1.0 = perfect, 0.0 = no better than always predicting the mean).
      This gives a normalized, dataset-independent sense of overall fit
      quality, useful for comparing models at a glance.

    Why we pass `dataset_name` and will call this on BOTH train and test
    sets in the notebook: comparing train-set metrics to test-set metrics is
    how we detect OVERFITTING -- a model with excellent train metrics but
    much worse test metrics has memorized the training data rather than
    learned generalizable patterns (this is exactly what we expect to
    observe for the unlimited-depth Decision Tree).
    """
    y_pred = model.predict(X)
    mae = mean_absolute_error(y, y_pred)
    rmse = mean_squared_error(y, y_pred) ** 0.5
    r2 = r2_score(y, y_pred)

    print(f"[{dataset_name}] MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")

    return {"dataset": dataset_name, "MAE": mae, "RMSE": rmse, "R2": r2}


def cross_validate_model(model, X, y, cv=5, scoring="r2"):
    """
    Run K-Fold cross-validation on an UNFITTED model and report the mean and
    spread of scores across folds.

    Why this matters beyond a single train/test split: our Phase 5 split is
    just ONE particular random 80/20 division of the data. It's possible
    (especially with a skewed target like Yield) that this one split
    happened to put an easier or harder mix of rows into the test set than
    average -- Phase 6's surprising "Test R2 > Train R2" result for Linear
    Regression is a hint this might be happening here. Cross-validation
    fixes this by splitting the data into `cv` folds, training on `cv-1` of
    them and testing on the remaining one, `cv` times, so every row gets
    used as test data exactly once. The MEAN score across folds is a more
    reliable estimate of true generalization performance than any single
    split, and the STANDARD DEVIATION tells us how much that estimate
    varies depending on which rows happen to be held out -- a high std
    means the single-split numbers we've been quoting could be somewhat
    lucky or unlucky.

    Why the model must be UNFITTED when passed in: cross_val_score refits
    the model from scratch on each fold internally -- passing an
    already-fitted model would still work here (sklearn refits it anyway)
    but conceptually this function's contract is "give me a fresh,
    unfitted model configuration, I'll handle fitting it repeatedly."
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    print(f"{cv}-Fold CV {scoring}: mean={scores.mean():.4f}, std={scores.std():.4f}")
    print(f"Individual fold scores: {[round(s, 4) for s in scores]}")
    return scores


def evaluate_model_log_target(model, X, y, dataset_name="Test") -> dict:
    """
    Evaluate a model that was TRAINED ON log1p(Yield), automatically
    reversing the log transform before computing metrics -- so the reported
    MAE/RMSE/R2 are in the same real-world units (tonnes/hectare) as every
    other model in this project, making them directly comparable.

    Why log-transforming the target can help THIS specific dataset: Yield
    is heavily right-skewed (Phase 2), with common crops around 0.5-5
    tonnes/hectare but Sugarcane/Banana up in the 50-100+ range. RMSE and R2
    are both computed from SQUARED errors, so one bad prediction on a
    Sugarcane row (where being off by 10 tonnes is a small relative error
    but a huge absolute one) can dominate the whole metric. Training on
    log1p(Yield) compresses that scale -- the model optimizes for relative
    (percentage-like) error rather than absolute error, which better
    matches how "being off by 10%" feels similarly bad whether the crop's
    typical yield is 2 or 90 tonnes/hectare.

    Why `np.expm1` specifically (not just `np.exp`): it's the exact inverse
    of `np.log1p` (log(1+x)), which was used originally specifically because
    it safely handles Yield=0 rows (log(0) is undefined, but log1p(0)=0) --
    using a mismatched inverse would silently produce wrong predictions.
    """
    y_pred_log = model.predict(X)
    y_pred = np.expm1(y_pred_log)
    # Guard against any tiny negative predictions after inverse-transform
    # (can happen right at the boundary for near-zero true Yield values) --
    # yield cannot physically be negative.
    y_pred = np.clip(y_pred, a_min=0, a_max=None)

    mae = mean_absolute_error(y, y_pred)
    rmse = mean_squared_error(y, y_pred) ** 0.5
    r2 = r2_score(y, y_pred)

    print(f"[{dataset_name}, log-target reversed] MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")

    return {"dataset": dataset_name, "MAE": mae, "RMSE": rmse, "R2": r2}

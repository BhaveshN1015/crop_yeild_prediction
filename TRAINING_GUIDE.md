# Step-by-Step Guide — Running Phase 10 (Model Improvement) Yourself

## Before you start

1. Place the updated files (overwrite your existing copies):
   - `src/train.py` (updated — added tuning params, cross-validation, log-transform support)
   - `src/feature_engineering.py` (updated — added optional ratio features)
2. Place the new file:
   - `notebooks/10_model_improvement.ipynb`
3. Activate your `ml` virtual environment and confirm you're in the project root.

## Step 1 — Sanity check the updated src files import cleanly

```bash
cd crop_yeild_prediction
python src/train.py
python src/feature_engineering.py
```
Both should run without errors (same as every previous phase's src file).

## Step 2 — Open and run the notebook

```bash
jupyter notebook
```
Open `notebooks/10_model_improvement.ipynb` and run cells **top to bottom, in order**. Each step builds on the previous one's variables (X_train, tree_preprocessor, etc.) — don't skip cells.

## Step 3 — What to actually watch for as you run it

| Cell/Step | What you're looking for |
|---|---|
| Step 1 (Baseline) | Should reproduce the exact Phase 6/7 numbers: Test MAE 1.02, RMSE 8.38, R² 0.555. If these don't match, something upstream (data, split) has changed — stop and investigate before continuing. |
| Step 2 (Cross-validation) | Look at the **std** across folds. A large std (>0.15) means our single train/test split has real variance — worth noting honestly in your README. |
| Step 3 (Tuned RF) | Compare **Train R² − Test R²** gap to baseline's gap (0.946 − 0.555 = 0.391). A smaller gap here means tuning is working. |
| Step 4 (Log-target) | Watch RMSE and R² specifically — these should improve the most, since log-transform directly targets the Sugarcane/Banana skew problem. MAE may not improve as much (it wasn't as affected to begin with). |
| Step 5 (Ratio features) | Compare against Step 4's numbers. If this doesn't meaningfully beat Step 4 alone, it's fine to skip ratio features in your final choice — simpler is better if it's not clearly worth the complexity. |
| Step 6 (Comparison table) | This is your final decision-making table — all versions side by side. |

## Step 4 — Decide which version to keep

Look at the Step 6 comparison table and choose based on **your actual numbers**, not a predetermined answer. Reasonable decision criteria:
- If log-transform alone gives most of the improvement, and ratio features add little — keep it simple, skip ratio features.
- Prioritize the version with the **smallest Train/Test gap** relative to its Test performance — that's the more trustworthy, generalizable model.

## Step 5 — Save your chosen model

In the notebook's Step 7 cell, uncomment the `sl.save_artifacts(...)` call, pointing `model=` at whichever variable you decided on (`rf_tuned`, `rf_log`, or `rf_full`), and adjust `preprocessor=` to match (`tree_preprocessor` for the non-ratio versions, `tree_preprocessor_ratio` if you kept ratio features). Run it. This creates:
- `models/random_forest_v2_model.joblib`
- `models/random_forest_v2_preprocessor.joblib`

**This does NOT touch or overwrite your existing `random_forest_model.joblib`** — your current backend keeps working exactly as before until you decide to switch it over.

## Step 6 — If you switch the backend to the new model

Only do this once you're satisfied with the new model's numbers. Required changes to `backend/main.py`:

1. Change the model name loaded at startup:
   ```python
   model, preprocessor = sl.load_artifacts(MODEL_DIR, model_name="random_forest_v2")
   ```
2. **If you kept the log-transform version:** predictions need to be reversed before returning:
   ```python
   import numpy as np
   # ... inside predict_yield(), after preprocessor.transform + model.predict:
   prediction = np.expm1(model.predict(transformed)[0])
   prediction = max(prediction, 0)  # yield can't be negative
   ```
3. **If you kept the ratio-features version:** the input-building step needs the three extra columns computed before calling `.transform()`:
   ```python
   input_row["Fertilizer_per_Area"] = input_row["Fertilizer"] / input_row["Area"]
   input_row["Pesticide_per_Area"] = input_row["Pesticide"] / input_row["Area"]
   input_row["Rainfall_per_Area"] = input_row["Annual_Rainfall"] / input_row["Area"]
   ```
   And `fe.CATEGORICAL_FEATURES + fe.NUMERIC_FEATURES` becomes `fe.CATEGORICAL_FEATURES + fe.NUMERIC_FEATURES + fe.RATIO_FEATURES` when selecting/ordering columns.

## Step 7 — Re-test the backend after switching

Same tests as Phase 10 originally — restart uvicorn, hit `/predict` with a known input, and sanity-check the returned yield looks reasonable (not negative, not absurdly large) compared to what the old model returned for the same input.

## One more thing worth checking while you're in there

The main motivation for this whole round was also the ~140MB model file size (GitHub's 100MB limit). After training with `max_depth=15` and fewer/shallower trees, check the new file size:
```bash
ls -lh models/random_forest_v2_model.joblib
```
If it's still over 100MB, try reducing `n_estimators` (e.g. 150 instead of 300) or `max_depth` (e.g. 10) further — there's a direct tradeoff between model size and how much of the tuning benefit you keep, worth checking empirically rather than guessing.

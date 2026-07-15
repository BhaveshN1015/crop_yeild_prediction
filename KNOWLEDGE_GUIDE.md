# Complete Knowledge Guide — Crop Yield Prediction Project

A full study reference: every concept, tool, and decision in this project, organized
in the order you'd actually explain it. Use this to check what you know cold vs.
what needs another pass.

---

## PART 1 — Foundational ML Concepts You Need to Know

These aren't project-specific — they're the underlying ideas everything else builds on.

### Supervised Learning & Regression
- **Supervised learning**: learning from labeled examples (input → known correct output)
- **Regression vs. Classification**: regression predicts a continuous number (our Yield,
  in tonnes/hectare); classification predicts a category. Know why Yield is regression,
  not classification.

### Overfitting vs. Underfitting
- **Overfitting**: model memorizes training data specifics (including noise), performs
  great on training data, poorly on new data. Our Decision Tree is a textbook example
  (Train R²=1.000, Test R²=-0.749).
- **Underfitting**: model is too simple to capture real patterns, performs poorly on
  both training and test data. Linear Regression is closer to this — simple, stable,
  but limited (Train R²=0.390).
- **The bias-variance tradeoff**: simple models (Linear Regression) have high bias, low
  variance. Complex models (unlimited Decision Tree) have low bias, high variance.
  Random Forest tries to get the best of both by averaging many high-variance trees.

### Train/Test Split
- Why you never evaluate on the same data you trained on
- 80/20 split, `random_state` for reproducibility
- What "generalization" means and why it's the actual goal

### Data Leakage
- Any information in your features that (directly or indirectly) reveals the target
- Our example: `Production ≈ Area × Yield` — including it as a feature would let the
  model "cheat" by nearly reverse-engineering the answer instead of learning genuine
  patterns
- Be able to explain leakage with a fresh example, not just recite ours

---

## PART 2 — The Dataset

### What it is
- `crop_yield.csv` — real Indian government agricultural data
- 19,689 rows to 19,517 after cleaning
- 55 crops to 54 after excluding Coconut
- 30 states, years 1997-2020
- Columns: Crop, Crop_Year, Season, State, Area, Production, Annual_Rainfall,
  Fertilizer, Pesticide, Yield

### Why this dataset over the original project-provided one
- The original had fabricated weather columns -- Temperature/Humidity/Rainfall
  were fixed constants per crop, not real varying measurements
- This dataset's Annual_Rainfall genuinely varies row to row -- real signal
- This dataset matches far more of the instructions' feature wishlist (Season,
  Fertilizer, Pesticide, Production all present; the original had none of these)

### Known, deliberate limitations (know these cold -- good interview material)
- No Temperature/Humidity -- evaluated several external weather datasets, all had
  granularity mismatches (national-only, redundant with existing rainfall, or required
  heavy geospatial engineering) -- deferred to Future Enhancements, not built
- Coconut excluded -- its Yield is measured in nuts/hectare, everything else in
  tonnes/hectare -- a ~2,700x scale difference from Maize. Verified Arecanut/Cashewnut
  did NOT have this issue before excluding only Coconut.
- 116 zero-Yield rows kept -- investigated: spread across 37 crops, 15 states, 23
  years, no dominant cluster -> genuine crop-failure signal, not a data error

---

## PART 3 — EDA (Exploratory Data Analysis) Concepts

### What you did and why
- Shape/info/describe: basic sanity check on size and types
- Missing values check: confirmed zero (rare, worth noting as genuinely clean)
- Duplicate check: two kinds -- exact row duplicates AND logical duplicates
  (same Crop+Year+Season+State combination appearing twice with different values)
- Distribution analysis: histograms, raw scale vs. log scale. Why log: reveals
  the "hidden" shape when a few extreme values compress everything else visually
- Outlier detection: IQR method (values beyond 1.5x IQR from the quartiles).
  Know that high outlier % doesn't automatically mean "bad data" -- for Area/Production,
  it reflects genuine variance across very differently-sized farms/states
- Correlation heatmap: Pearson correlation between numeric features. Key finding:
  no single numeric feature correlates strongly with Yield alone -- it depends heavily
  on Crop/Season (categorical), which a correlation heatmap can't capture
- Feature relationship plots: State-wise/Crop-wise yield (using MEDIAN, not mean,
  because of skew), Rainfall vs Yield, Area vs Yield (log-scaled x-axis)

### Median vs Mean -- know why this choice mattered
With skewed data, mean gets dragged by extreme values; median better represents a
"typical" value. We used median for state/crop yield comparisons specifically because
of the skew found earlier in the same notebook.

---

## PART 4 — Data Cleaning

### The specific fixes applied, and why each was necessary
- Whitespace stripping: 'Kharif     ' vs 'Kharif' would be treated as two
  different categories by One-Hot Encoding if not fixed -- silent, hard-to-spot bug
- Duplicate removal: safeguard, zero found in this dataset
- Group-wise median imputation (by Crop+Season): defensive code for missing
  values, even though none exist currently -- explain why group-wise beats a single
  global median (different crops have very different typical yields)
- Coconut exclusion: the unit-mismatch fix

### Why cleaning logic lives in src/data_cleaning.py, not notebook cells
So the EXACT same cleaning is applied whether called from a notebook, a training
script, or (implicitly, via already-cleaned data) the backend -- prevents
train/serve inconsistency.

---

## PART 5 — Feature Engineering

### One-Hot Encoding vs. Label Encoding -- know this cold
- Label Encoding: assigns arbitrary integers (Rice=0, Wheat=1, Maize=2) -- implies
  false order/distance ("Maize is between Rice and Wheat," which is meaningless)
- One-Hot Encoding: one binary column per category, no false ordering implied
- Used for: Crop, Season, State (all nominal, no natural order)
- handle_unknown="ignore": prevents backend crashes on an unseen category

### Scaling -- know why it's conditional
- StandardScaler (mean=0, std=1): needed for Linear Regression, since it's
  sensitive to features being on wildly different numeric scales
- Tree-based models (Decision Tree, Random Forest) don't need scaling: they split
  on thresholds ("Area > 5000"), which is completely scale-invariant

### Why fitting happens AFTER train/test split, not before
Fitting a scaler/encoder on the full dataset before splitting leaks test-set
statistics into what the model effectively "knows" during training -- even though
One-Hot Encoding itself doesn't touch the target, we still fit everything post-split
for consistency and to avoid scaler leakage specifically.

### The Production leakage exclusion
Already covered in Part 1 -- know this example specifically, it's your best leakage
explanation.

---

## PART 6 — The Three Models — Know Each One's Mechanics

### Linear Regression
- Assumes Yield is a weighted linear sum of features
- No hyperparameters to tune (Ordinary Least Squares has a closed-form solution)
- Simple, interpretable, but CANNOT capture non-linear or interaction effects
  (e.g. "rainfall matters differently for Rice vs Cotton")

### Decision Tree Regressor
- Learns a series of yes/no threshold splits (e.g. "Is Crop=Sugarcane? -> Is
  Fertilizer > 8,000,000?") by picking splits that best separate high/low yield
- Can capture non-linear relationships and interactions automatically
- With unlimited depth, can memorize every training row -> severe overfitting

### Random Forest Regressor
- An ENSEMBLE of many Decision Trees (we used 100, later tuned to fewer/shallower)
- Each tree trains on a random subset of rows (bootstrap) and features
- Final prediction = average of all trees' predictions
- Averaging many overfit trees cancels out much of each one's individual noise
- Key hyperparameters: n_estimators (# trees), max_depth (how deep each tree can
  split), min_samples_leaf/min_samples_split (force each split/leaf to represent
  enough rows, reducing memorization)

### Why models were trained in this specific order
Linear Regression FIRST as a baseline -- establishes a bar every more complex model
must justify beating. Never assume a fancier algorithm is automatically better.

---

## PART 7 — Evaluation Metrics — Know What Each One Actually Means

### MAE (Mean Absolute Error)
- Average absolute difference between predicted and actual, same units as Yield
- Most intuitive: "predictions are typically off by X tonnes/hectare"
- Less sensitive to a few extreme outlier errors

### RMSE (Root Mean Squared Error)
- Like MAE but squares errors before averaging (then square-roots the result)
- Punishes large individual errors much more heavily than MAE does
- Sensitive to rare, large misses (like Sugarcane/Banana in our dataset)

### R² Score
- Proportion of variance in Yield explained by the model, 0 to 1 (can go negative)
- R²=0 means "no better than always predicting the average"
- R²<0 (our Decision Tree, -0.749) means WORSE than always predicting the average
- Note: R² is also sensitive to outliers, same reason as RMSE (both use squared errors)

### Why all three are required, not just one
This project's actual results are the best proof: Random Forest wins on MAE,
Linear Regression wins on RMSE/R² -- you need all three to see the full picture and
make a reasoned choice instead of a one-metric snap judgment.

### The actual numbers — know these roughly, not to 4 decimals

| Model | Test MAE | Test RMSE | Test R2 |
|---|---|---|---|
| Linear Regression | 3.00 | 6.44 | 0.737 |
| Decision Tree | 1.19 | 16.62 | -0.749 |
| Random Forest (original) | 1.02 | 8.38 | 0.555 |
| Random Forest v2 (tuned+log) | 1.15 | 3.61 | 0.918 |

### Why Random Forest was selected despite lower R² than Linear Regression
MAE matters most for this application (typical-case accuracy for a farmer), and
Random Forest captures the non-linear Crop/Season effects that dominate real yield
variation (per Phase 8's feature importance) -- something Linear Regression is
structurally incapable of, regardless of its competitive R².

### Why Linear Regression's Test R² was HIGHER than its Train R² (unusual!)
Investigated via cross-validation -- confirmed real variance across different
train/test splits (5-fold CV std ~ 0.21), meaning any single split's exact numbers
have real uncertainty. Not a bug, a genuine property of this skewed dataset.

---

## PART 8 — Feature Importance

- Random Forest's feature_importances_: measures how much each feature, across
  every split in every tree, reduced prediction error on average
- NOT the same as correlation -- captures non-linear/interaction effects too
- One-Hot Encoding fragments a categorical column's importance across many small
  individual columns (e.g. 54 separate Crop_* bars) -- must be AGGREGATED back to
  the original column to get an honest picture
- Result: Crop dominates (~0.39 aggregated), then Fertilizer/State (~0.16 each),
  then other numeric features more evenly

---

## PART 9 — Model Improvement (Tuning Round)

### What was tried and why
- Cross-validation: confirmed real variance across different data splits
- Hyperparameter tuning (max_depth=15, min_samples_leaf=4,
  min_samples_split=8): directly reduces each tree's ability to memorize --
  smaller Train/Test gap
- Log-transforming the target (log1p(Yield) during training, expm1() to
  reverse for evaluation): compresses Yield's scale so Sugarcane/Banana's large
  values don't disproportionately dominate RMSE/R² -- this is what drove the biggest
  RMSE/R² improvement
- Ratio features (Fertilizer/Area, etc.): tested, smaller marginal benefit than
  tuning+log-transform alone

### What was deliberately NOT tried, and why
- XGBoost/Gradient Boosting: explicitly excluded by project decision
- Target Encoding: real leakage risk if not done carefully with cross-validation;
  One-Hot already works and is interpretable -- not worth the added complexity
- Separate models per crop: real added complexity (multiple models to maintain);
  scoped as Future Enhancement instead

---

## PART 10 — Model Persistence (joblib)

- Why joblib over pickle: optimized for objects containing large numpy arrays
  (exactly what fitted sklearn models/transformers are)
- Model and preprocessor saved as TWO separate files, explicitly paired by naming
  convention ({name}_model.joblib, {name}_preprocessor.joblib)
- Why: guarantees the exact same preprocessing is used at inference time as was
  used during training -- this is the actual mechanism that prevents train/serve skew

---

## PART 11 — Backend (FastAPI)

### Core concepts
- REST API: POST /predict -- sends data in, gets a prediction back, stateless
  (no memory between requests)
- Pydantic schemas: automatic request validation -- wrong types get rejected
  before your code even runs
- Why FastAPI loads the model ONCE at startup, not per-request: loading a
  multi-MB file on every request would be extremely slow

### What our API does NOT have, and why that's fine
- No database (nothing needs to persist between requests -- pure prediction service)
- No authentication (small, single-purpose project, not a multi-user product)
- No extra endpoints beyond /predict and a health check

### Input validation — two layers, know the difference
1. Pydantic (schemas.py): checks TYPES are correct (string, positive number)
2. Manual checks (main.py): checks the VALUES are ones the model actually knows
   (e.g. is this a real crop name the model was trained on?)

### Why Crop_Year isn't a user input
Empirically tested: feeding the model 2020 vs 2025 vs 2030 produced IDENTICAL
predictions, because tree-based models cannot extrapolate beyond the range of
values they were trained on (1997-2020). Fixed internally to 2020 rather than
exposing a field that has no real effect.

---

## PART 12 — Frontend (HTML/CSS/JS)

- Single self-contained file, no build step, no framework -- deliberate simplicity
- fetch() API: how the browser calls the backend's /predict endpoint
  asynchronously (async/await)
- Form validation happens twice: browser-level (required, min) AND
  backend-level (never trust client-side validation alone)
- CORS (CORSMiddleware in the backend): why it's needed -- frontend and backend
  run on different origins (ports), browsers block cross-origin requests by default
  unless explicitly allowed

---

## PART 13 — Tools & Libraries — Know What Each One Is For

| Tool | Role in this project |
|---|---|
| pandas | Loading, cleaning, transforming tabular data (DataFrames) |
| numpy | Numeric operations, log-transform (log1p/expm1) |
| matplotlib / seaborn | All EDA and evaluation visualizations |
| scikit-learn | Models (LinearRegression, DecisionTreeRegressor, RandomForestRegressor), preprocessing (OneHotEncoder, StandardScaler, ColumnTransformer), metrics, train_test_split, cross_val_score |
| joblib | Saving/loading trained models and preprocessors to/from disk |
| FastAPI | Backend web framework, request/response handling |
| Pydantic | Data validation (used internally by FastAPI) |
| uvicorn | ASGI server that actually runs the FastAPI app |
| Jupyter | Notebook environment for the phase-by-phase pipeline |

---

## PART 14 — The Meta-Story (why the project is structured this way)

Be ready to explain the overall architecture philosophy, not just individual pieces:

- Notebooks vs. src/: notebooks are for exploration/explanation (EDA, evaluation,
  visualization); src/ holds reusable logic imported by both notebooks AND the
  backend -- this guarantees training-time and inference-time processing stay
  identical, never silently drifting apart
- Why a simple baseline model (Linear Regression) was trained first: never
  assume added complexity is automatically better -- make it prove itself
- Why decisions are documented even when "wrong" or limited (Coconut exclusion,
  missing weather data, Crop_Year hardcoding): a project that shows reasoning
  through constraints is more credible than one that pretends there were none

---

## Self-Check: Can You Explain These Without Looking Anything Up?

- [ ] What data leakage is, using the Production example
- [ ] Why One-Hot beats Label Encoding here
- [ ] Why tree models don't need scaling but Linear Regression does
- [ ] What R²=0 and R²<0 actually mean
- [ ] Why Decision Tree overfit and how Random Forest reduces that
- [ ] The MAE vs R²/RMSE tradeoff between Linear Regression and Random Forest,
      using Sugarcane as the concrete example
- [ ] Why Crop_Year was fixed instead of exposed as an input (the extrapolation test)
- [ ] Why log-transforming the target improved RMSE/R² much more than MAE
- [ ] Why the model/preprocessor are saved as two separate paired files
- [ ] Why there's no database in this project

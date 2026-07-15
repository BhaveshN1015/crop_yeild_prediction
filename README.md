# 🌾 AI-Powered Indian Crop Yield Prediction System

An end-to-end machine learning application that predicts crop yield (tonnes/hectare) for Indian agricultural data, using a Random Forest model trained on real government crop production data (1997–2020, 54 crops, 30 states).

Built as a complete ML pipeline: raw data → cleaning → feature engineering → model training/evaluation → a simple Streamlit app for predictions.

---

## 📋 Overview

| | |
|---|---|
| **Problem Type** | Supervised Regression |
| **Target Variable** | Yield (tonnes/hectare) |
| **Dataset** | Indian government crop data — 19,689 rows → 19,517 after cleaning, 55→54 crops, 30 states, 1997–2020 |
| **Final Model** | Random Forest Regressor (tuned, log-target trained) |
| **Evaluation Split** | Temporal: train 1997–2015, test 2016–2020 |
| **App** | Streamlit (single file, model loaded directly — no separate backend needed) |

---

## ✨ Features

- Predicts crop yield from Crop, Season, State, Area, Annual Rainfall, Fertilizer, and Pesticide usage
- Trained and compared 3 baseline models (Linear Regression, Decision Tree, Random Forest), then 3 further improvement variants of Random Forest (tuned, tuned+log-target, tuned+log-target+ratio features), with full MAE/RMSE/R² evaluation at each stage
- Documented, reasoned model selection — not just "highest score wins"
- Displays Total Production (Yield × Area), model info, evaluation metrics, and a live feature importance chart directly in the app
- Clean, minimal Streamlit UI with input validation

---

## 🗂️ Project Structure

```
crop_yeild_prediction/
│
├── data/
│   ├── raw/                    # Original, untouched source dataset
│   └── processed/              # Cleaned dataset (output of Phase 3)
│
├── notebooks/                  # Phase-by-phase ML pipeline (01-10), fully documented
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_data_cleaning.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_train_test_split.ipynb
│   ├── 06_model_training.ipynb
│   ├── 07_model_evaluation.ipynb
│   ├── 08_feature_importance.ipynb
│   ├── 09_model_saving.ipynb
│   └── 10_model_improvement.ipynb   # Tuning, CV, log-target, ratio features -- produced the model actually in use
│
├── src/                        # Reusable pipeline logic, imported by notebooks AND the app
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── feature_importance.py
│   ├── save_load.py
│   └── database.py             # Prediction logging (SQLite)
│
├── predictions.db              # Local SQLite log of predictions made through the app
│                                # (git-ignored -- runtime-generated, not source code)
│
├── models/                     # Saved model + preprocessor artifacts (joblib)
│   ├── random_forest_v2_model.joblib          # Current production model (Tuned + Log-Target RF)
│   ├── random_forest_v2_preprocessor.joblib
│   ├── linear_regression_model.joblib         # Baseline, kept for comparison only
│   └── linear_regression_preprocessor.joblib
│
├── .streamlit/
│   └── config.toml             # Light theme configuration
├── streamlit_app.py            # Main app -- run this
│
├── images/                     # Saved EDA/evaluation plots
│
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note:** A FastAPI backend (`backend/`) and standalone HTML frontend (`frontend/`) also exist in this project's history as an alternate way to run predictions over a REST API. They still work, but the Streamlit app above is the primary, actively used interface -- simpler, with no separate server needed. See "Alternate: FastAPI + HTML" near the bottom if you want to use that path instead.

---

## 📊 Dataset

Real Indian government agricultural data covering:
- **54 crops** (Rice, Wheat, Maize, Sugarcane, pulses, oilseeds, and more)
- **30 states**
- **1997–2020**
- Features: Crop, Season, State, Area, Production, Annual Rainfall, Fertilizer, Pesticide, Yield

**Known, documented limitations** (see `notebooks/01_dataset_understanding.ipynb` for full reasoning):
- Temperature and Humidity are not present in this dataset -- deferred to Future Enhancements (weather API integration). Rainfall IS included, but is user-entered (annual total), not fetched from a live weather service.
- Coconut was excluded during cleaning due to a yield unit mismatch (measured in nuts/hectare vs. tonnes/hectare for every other crop)
- The model does not extrapolate beyond its training years (1997-2020) -- verified empirically -- so `Crop_Year` is fixed internally rather than exposed as an input
- **`Yield` does not always equal `Production ÷ Area`.** Checked directly against the cleaned data: the median ratio of `Yield` to `Production/Area` is 0.996 (near-perfect agreement in the typical case), but ~31% of rows deviate by more than 10%, consistent with known noise in government-reported agricultural statistics rather than an error introduced by this project's cleaning pipeline.
- **A small number of rows had implausible yield values** relative to real-world agronomic ranges, found in 5 crops: Maize, Onion, Potato, Cashewnut, and Cotton(lint) (e.g. a recorded Maize yield of 990 t/ha against a realistic India average of 3-4 t/ha). **16 rows total (~0.08% of the dataset) were identified and dropped** as part of data cleaning (`remove_implausible_yield_rows()` in `src/data_cleaning.py`), using generous, crop-specific reference thresholds rather than a single global outlier rule -- necessary because legitimate yield scale varies by up to ~2 orders of magnitude across crops (see below).
- By contrast, **Sugarcane (max 165 t/ha, mean 51.7) and Banana (max 126 t/ha, mean 26.9) were checked against real-world reference data and are realistic**, not outliers -- India's average sugarcane yield is commonly cited at 80-100 t/ha with a theoretical maximum near 280 t/ha, and banana yields of 35-40+ t/ha are unremarkable for intensively managed plots.

---

## 🤖 Model Performance

### Baseline comparison (notebooks/06–07, random 80/20 split)

| Model | Test MAE | Test RMSE | Test R² |
|---|---|---|---|
| Linear Regression (baseline) | 3.00 | 6.44 | 0.737 |
| Decision Tree | 1.19 | 16.62 | -0.749 (severely overfit) |
| Random Forest (original) | 1.02 | 8.38 | 0.555 |

### Improvement round (notebooks/10, temporal split: train 1997–2015, test 2016–2020)

Phase 10 re-evaluated Random Forest on a **temporal split** instead of a random one -- a deliberately harder, more realistic test, since it asks the model to predict *future* years from *past* ones rather than interpolate within years it's already seen elsewhere in training. This is why the baseline number below differs from the Phase 6/7 baseline above: same model, harder split.

| Model | Test MAE | Test RMSE | Test R² |
|---|---|---|---|
| Baseline RF (temporal split, for fair comparison) | 1.46 | 9.64 | 0.504 |
| Tuned RF (max_depth=15, min_samples_leaf=4, min_samples_split=8) | 1.68 | 8.49 | 0.615 |
| **Tuned + Log-Target RF** ✅ (saved as `random_forest_v2`) | **1.58** | **8.03** | **0.656** |
| Tuned + Log-Target + Ratio Features RF | 1.62 | 8.15 | 0.646 |

**Selected model: Tuned + Log-Target Random Forest**, saved as `random_forest_v2`. Chosen because it gave the best RMSE/R² of the tuned variants while keeping the same 8 input features as every other version (no ratio features) -- log-transforming the target specifically reduces RMSE/R² sensitivity to extreme-yield crops (Sugarcane, Banana), which are heavily penalized by squared-error metrics. Ratio features (Fertilizer/Area, Pesticide/Area, Rainfall/Area) were tested but didn't improve results enough to justify the added feature-engineering complexity, so they were not kept.

**Honest tradeoff:** tuning and log-transforming improved R² substantially (0.504 → 0.656) and RMSE (9.64 → 8.03), but MAE got slightly *worse* (1.46 → 1.58) versus the temporal-split baseline. This is an explicit, accepted tradeoff, not an oversight: R²/RMSE improvements reflect the model handling high-yield crops far more sensibly, at a small cost to typical-case (MAE) accuracy. Cross-validation (5-fold, r2 scoring) on the baseline also showed high variance across folds (mean=0.588, std=0.233), confirming that any single train/test split -- including this one -- should be read with some caution rather than as a precise, noise-free number.

**Most important features** (see `notebooks/08_feature_importance.ipynb`, also shown live in the app itself): Crop is by far the dominant driver of predicted yield, followed by Fertilizer and State, with the remaining numeric features contributing smaller, more even amounts.

---

## ⚙️ Setup

### Prerequisites
- Python 3.10+
- pip

### Installation

```bash
git clone <your-repo-url>
cd crop_yeild_prediction

python -m venv ml
# Windows:
ml\Scripts\activate
# Mac/Linux:
source ml/bin/activate

pip install -r requirements.txt
```

---

## 🚀 Running the App

```bash
streamlit run streamlit_app.py
```
It opens automatically in your browser (usually `http://localhost:8501`). Select a crop, season, state, and enter your farming inputs, then click **Predict Yield**.

The app loads `models/random_forest_v2_model.joblib` and its matching preprocessor directly -- no separate server, no network calls. Alongside the prediction, it also shows:
- **Total Production** (Yield × Area), computed from the prediction
- **Model info** -- which algorithm and how it was trained, shown as a caption
- **Model performance** -- MAE / RMSE / R² in a collapsible section
- **Feature importance** -- a live chart computed directly from the loaded model, showing which inputs drive the prediction most
- **Prediction history** -- every prediction made through the app is logged to a local SQLite database (`predictions.db`) and viewable in a collapsible table at the bottom of the app

---

## 🔁 Re-running the ML Pipeline (optional)

The notebooks in `notebooks/` are already executed and documented end-to-end. To re-run them yourself:
```bash
jupyter notebook
```
Run in order, `01` through `10`. Note that `10_model_improvement.ipynb` is the notebook that actually produces the model currently used by the app (`random_forest_v2`) -- `09_model_saving.ipynb` documents the saving process using the earlier, untuned model, which is no longer the production model.

---

## 🗃️ Prediction Logging

Every prediction made through the app is logged to a local SQLite database (`predictions.db`), created automatically the first time the app runs. See `src/database.py`.

**Why SQLite:** it's a serverless, file-based database built into Python's standard library -- no separate server to install or run, matching the same "no unnecessary layer" reasoning used for choosing Streamlit over a FastAPI+frontend split. The entire database is one file sitting in the project root.

**Schema** (`predictions` table):

| Column | Type | Description |
|---|---|---|
| `id` | INTEGER | Auto-incrementing row ID |
| `timestamp` | TEXT | When the prediction was made |
| `crop`, `season`, `state` | TEXT | Input selections |
| `area`, `annual_rainfall`, `fertilizer`, `pesticide` | REAL | Numeric inputs |
| `predicted_yield` | REAL | Model output (tonnes/hectare) |
| `predicted_production` | REAL | Predicted Yield × Area |
| `model_version` | TEXT | Which saved model produced this prediction (e.g. `random_forest_v2`) -- useful for telling old and new predictions apart if the model is ever retrained |

**Viewing the log:**
- In the app itself, under the "🗂️ Prediction history" expander
- From Python: `import database as db; db.fetch_all_predictions()` (returns a pandas DataFrame)
- With a GUI tool like [DB Browser for SQLite](https://sqlitebrowser.org/), by opening `predictions.db` directly

`predictions.db` is excluded from version control (`.gitignore`) since it's runtime-generated data that grows with usage, not source code -- each clone of the repo starts with an empty log, created fresh on first run.

---



- Weather API integration for real Temperature/Humidity features
- Scheduled retraining as new agricultural years of data become available
- Per-crop-family normalized yield modeling (e.g. separate handling for count-based crops like Coconut)
- Further hyperparameter search (GridSearchCV / cross-validated search) beyond the manual tuning done in Phase 10
- SHAP-based explainability for individual predictions
- District-level prediction granularity
- Revenue estimation and farmer recommendation dashboard

---

## 🛠️ Tech Stack

- **Language:** Python
- **ML:** scikit-learn, pandas, numpy, joblib
- **Visualization:** matplotlib, seaborn
- **App:** Streamlit

---

## 🔀 Alternate: FastAPI + HTML

An earlier version of this project exposed predictions via a REST API instead of Streamlit. Still functional, kept for reference:

```bash
# Terminal 1 -- backend
cd backend
uvicorn main:app --reload
# API: http://127.0.0.1:8000, docs: http://127.0.0.1:8000/docs

# Terminal 2 -- frontend
cd frontend
python -m http.server 5500
# Visit http://127.0.0.1:5500
```

**`POST /predict`** request/response example:
```json
// Request
{
  "Crop": "Rice", "Season": "Kharif", "State": "Punjab",
  "Area": 5000, "Annual_Rainfall": 1100, "Fertilizer": 250000, "Pesticide": 800
}
// Response
{
  "predicted_yield_tonnes_per_hectare": 2.7857,
  "crop": "Rice", "state": "Punjab", "season": "Kharif"
}
```

---

## 📄 License

This project uses publicly available Indian government agricultural data for educational/portfolio purposes.

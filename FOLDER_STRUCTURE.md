# Project Folder Structure — Reference

crop_yeild_prediction/
│
├── data/
│   ├── raw/
│   │   └── crop_yield.csv                       # Original, untouched source data
│   └── processed/
│       └── crop_yield_cleaned.csv                # Output of Phase 3 (Coconut excluded, whitespace stripped)
│
├── notebooks/
│   ├── 01_dataset_understanding.ipynb            # Phase 1
│   ├── 02_eda.ipynb                              # Phase 2
│   ├── 03_data_cleaning.ipynb                    # Phase 3
│   ├── 04_feature_engineering.ipynb              # Phase 4
│   ├── 05_train_test_split.ipynb                 # Phase 5
│   ├── 06_model_training.ipynb                   # Phase 6 (original 3-model baseline comparison)
│   ├── 07_model_evaluation.ipynb                 # Phase 7
│   ├── 08_feature_importance.ipynb               # Phase 8
│   ├── 09_model_saving.ipynb                     # Phase 9 (RF + Linear Regression both saved)
│   └── 10_model_improvement.ipynb                # NEW — tuning, cross-validation, log-transform (YOU will run this)
│
├── src/
│   ├── data_cleaning.py                          # Phase 3 reusable functions
│   ├── feature_engineering.py                    # Phase 4 reusable functions (UPDATED — ratio features added)
│   ├── train.py                                  # Phase 6 reusable functions (UPDATED — tuning/CV/log-transform added)
│   ├── evaluate.py                                # Phase 7 reusable functions
│   ├── feature_importance.py                     # Phase 8 reusable functions
│   └── save_load.py                               # Phase 9 reusable functions
│
├── models/
│   ├── random_forest_model.joblib                 # Current production model (Phase 9, ~140MB)
│   ├── random_forest_preprocessor.joblib
│   ├── linear_regression_model.joblib             # Saved baseline, for reference/comparison
│   ├── linear_regression_preprocessor.joblib
│   ├── random_forest_v2_model.joblib              # NEW — output of your Phase 10 retraining (smaller, tuned)
│   └── random_forest_v2_preprocessor.joblib
│
├── backend/
│   ├── main.py                                    # FastAPI app, POST /predict
│   └── schemas.py                                 # Request/response validation
│
├── frontend/
│   └── index.html                                 # Single-file HTML/CSS/JS UI
│
├── images/                                        # Saved plots from EDA/evaluation/feature importance
│   ├── 02_*.png
│   ├── 07_model_comparison.png
│   └── 08_*.png
│
├── requirements.txt
└── README.md                                      # (to be written in a later phase)


## What changed from before

- Added `notebooks/10_model_improvement.ipynb` — new, for the tuning/CV/log-transform
  work discussed. This is the ONE notebook you will actually run yourself this time.
- Updated `src/train.py` and `src/feature_engineering.py` — both are backward
  compatible (old notebooks 05-09 still work unchanged), with new OPTIONAL
  parameters for the improvement work.
- New model files will be named `random_forest_v2_*` (not overwriting the
  original `random_forest_*` files) — keeps your current working backend
  untouched until you've verified the new model is actually better and
  decide to switch.

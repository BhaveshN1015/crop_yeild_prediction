# What Goes to GitHub — and What Doesn't

## ✅ COMMIT these (your actual project deliverables)

```
data/raw/crop_yield.csv
data/processed/crop_yield_cleaned.csv
notebooks/                              (all 10 .ipynb files)
src/                                    (all 6 .py files)
backend/main.py
backend/schemas.py
frontend/index.html
images/                                 (all EDA/evaluation PNGs)
models/random_forest_v2_model.joblib    (~4.5MB — safe, well under GitHub's limit)
models/random_forest_v2_preprocessor.joblib
models/linear_regression_model.joblib   (~1KB — tiny)
models/linear_regression_preprocessor.joblib
requirements.txt
.gitignore
README.md
TRAINING_GUIDE.md
FOLDER_STRUCTURE.md
```

## ❌ DO NOT COMMIT these

| What | Why |
|---|---|
| `ml/` (your virtual environment folder) | Machine-specific, often hundreds of MB, fully rebuildable from `requirements.txt` in seconds. Already in `.gitignore`. |
| `models/random_forest_model.joblib` (the ORIGINAL, ~140MB) | **Exceeds GitHub's hard 100MB-per-file limit** — a normal `git push` will be REJECTED if you try. Already excluded in `.gitignore`. Use the v2 model instead as your committed production model. |
| `models/random_forest_preprocessor.joblib` (the original's matching preprocessor) | Only useful paired with the oversized original model above — no reason to keep it if that model isn't committed either. |
| `__pycache__/`, `.ipynb_checkpoints/` | Auto-generated cache junk, not real project files. Already in `.gitignore`. |
| `.env`, `*.key`, `*.pem` | Secrets/credentials — this project doesn't currently have any, but keep this rule for any future API keys (e.g. if you add the weather API integration from Future Enhancements). |
| `.DS_Store`, `Thumbs.db` | OS-generated junk files. Already in `.gitignore`. |
| `.vscode/`, `.idea/` | Personal editor settings, not shared project config. Already in `.gitignore`. |

## ⚠️ Important — about the original (non-v2) Random Forest model

Since your **currently working backend** (`backend/main.py`) still points to `random_forest_model.joblib` (the original, oversized one) unless you've already switched it to `random_forest_v2`, you have two options:

**Option A (recommended): Switch the backend to use `random_forest_v2` before committing.**
This is the smaller, tuned, better-performing model anyway (see the model performance comparison in `README.md`). Update `backend/main.py`'s `load_artifacts()` call to use `model_name="random_forest_v2"`, and add the `np.expm1()` reversal since v2 was trained on a log-transformed target (see `TRAINING_GUIDE.md` Step 6 for the exact change). Then everything in the checklist above is committable as-is, and your GitHub repo will actually run end-to-end for anyone who clones it.

**Option B: Keep using the original model, but don't commit it.**
This means your backend will work locally (since the file still exists on your machine) but **will NOT work for anyone who clones your GitHub repo**, since the model file it depends on isn't there. Only reasonable if you're not expecting others to run the backend from the repo — not recommended for a portfolio project where a reviewer might want to actually run it.

**My recommendation: go with Option A** — it's a better model anyway, it's already fully trained and saved, and it makes your repo genuinely runnable by anyone who clones it.

## Quick verification before your first push

```bash
# Confirm nothing oversized is about to be committed
git add .
git status
du -sh $(git diff --cached --name-only) 2>/dev/null | sort -rh | head -10
```
If anything shows up over ~50MB in that list, double check it's meant to be there before committing.

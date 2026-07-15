import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import joblib
import streamlit as st

import feature_engineering as fe
import database as db

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "processed", "crop_yield_cleaned.csv")

# Fixed internally, same reasoning as the FastAPI backend: the model does
# not extrapolate meaningfully beyond its training range (1997-2020) --
# empirically verified predictions for 2023/2025/2030 were identical to
# 2020 -- so it's never exposed as a user input.
FIXED_CROP_YEAR = 2020

# Evaluation metrics from notebooks/10_model_improvement.ipynb, "Tuned +
# Log-Target RF" row of the final comparison table -- this is the exact
# model saved as random_forest_v2 (rf_log). Evaluated on a TEMPORAL split
# (train 1997-2015, test 2016-2020), not the random 80/20 split used in
# earlier phases -- a harder, more realistic test since it mimics predicting
# future years from past ones rather than interpolating within known years.
# Kept as constants here rather than recomputed at app runtime -- recomputing
# would require the test split and true labels to be shipped with the app,
# which is unnecessary weight for a number that doesn't change between runs
# of the same saved model. If the model is retrained, update these to match.
MODEL_METRICS = {
    "MAE": 1.5827,
    "RMSE": 8.0308,
    "R2": 0.6556,
}
MODEL_DESCRIPTION = (
    "Random Forest Regressor (tuned: max_depth=15, min_samples_leaf=4, "
    "min_samples_split=8, log1p-transformed target)"
)


# -----------------------------------------------------------------------
# Model loading -- cached so it only loads ONCE per app session, not on
# every interaction/re-run (Streamlit re-runs the whole script on every
# widget interaction by default -- without caching, the ~4.5MB model file
# would reload every time the user touches a dropdown).
# -----------------------------------------------------------------------
@st.cache_resource
def load_model_and_preprocessor():
    model_path = os.path.join(MODEL_DIR, "random_forest_v2_model.joblib")
    preprocessor_path = os.path.join(MODEL_DIR, "random_forest_v2_preprocessor.joblib")

    if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
        st.error(
            f"Model files not found in '{MODEL_DIR}'. "
            f"Expected 'random_forest_v2_model.joblib' and "
            f"'random_forest_v2_preprocessor.joblib'. "
            f"Run the training pipeline (notebooks 01-10) first."
        )
        st.stop()

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    return model, preprocessor


@st.cache_data
def load_valid_categories():
    df = pd.read_csv(DATA_PATH)
    crops = sorted(df["Crop"].unique().tolist())
    seasons = sorted(df["Season"].unique().tolist())
    states = sorted(df["State"].unique().tolist())
    return crops, seasons, states


@st.cache_data
def load_full_dataset():
    """
    Load the full cleaned dataset once, cached for the app session -- needed
    for the Historical Trend tab, which looks at Yield across ALL years for
    a given Crop+State, not just the category lists load_valid_categories()
    returns. Kept as a separate cached function (rather than extending
    load_valid_categories) so callers that only need the category lists
    aren't forced to also load the full ~19.5k-row frame into memory.
    """
    return pd.read_csv(DATA_PATH)


MIN_YEARS_FOR_RELIABLE_TREND = 5  # below this, the trend line is too thin to trust


def get_yield_trend(df: pd.DataFrame, crop: str, state: str) -> pd.DataFrame:
    """
    Return average Yield per Crop_Year for a given Crop+State combination.

    Why mean, not sum or first-value: a single Crop_Year can have multiple
    rows for the same Crop+State if it was grown in more than one Season
    that year (e.g. both Kharif and Rabi Rice in the same state) -- taking
    the mean gives one representative Yield value per year rather than an
    arbitrary pick or a double-counted sum.

    Why this returns an empty/short DataFrame silently rather than raising:
    some Crop+State combinations genuinely have very little history (see
    MIN_YEARS_FOR_RELIABLE_TREND) -- the caller decides how to communicate
    that to the user rather than this function deciding it's an error.
    """
    subset = df[(df["Crop"] == crop) & (df["State"] == state)]
    trend = subset.groupby("Crop_Year")["Yield"].mean().sort_index()
    return trend


MIN_ROWS_FOR_RELIABLE_SEASON = 5  # below this, "best season" is too thin to trust


def get_best_season(df: pd.DataFrame, crop: str, state: str) -> pd.Series:
    """
    Return average Yield per Season for a given Crop+State combination,
    sorted highest first -- used to surface which season has historically
    produced the best yield for that crop/state.

    Why average, not max: a single unusually good year in a season with
    otherwise poor yields shouldn't make that season look "best" -- the
    average reflects what's TYPICAL for that season, not its best-ever
    outlier year.

    Why this is a SEPARATE function from get_yield_trend(), even though
    both group the same filtered subset: they answer different questions
    (Yield over TIME vs. Yield by SEASON) and are displayed independently
    -- keeping them separate keeps each one simple and single-purpose,
    consistent with the rest of this project's function design.
    """
    subset = df[(df["Crop"] == crop) & (df["State"] == state)]
    by_season = subset.groupby("Season")["Yield"].mean().sort_values(ascending=False)
    return by_season


@st.cache_data
def get_feature_importance(_model, _preprocessor):
    """
    Pulls feature_importances_ directly from the trained Random Forest and
    maps them back to human-readable feature names via the preprocessor's
    get_feature_names_out(). Computed live from the model that's already
    loaded -- not hardcoded -- so it always matches whatever model file is
    actually sitting in models/, even if it gets retrained later.

    One-hot encoded columns (e.g. Crop_Rice, Crop_Wheat, ...) are grouped
    back to their parent feature (Crop) and summed, since "Crop" as a whole
    being important is the interview-relevant story -- not that one specific
    crop's dummy column edges out another by a hair.
    """
    raw_names = _preprocessor.get_feature_names_out()
    importances = _model.feature_importances_

    grouped = {}
    for name, importance in zip(raw_names, importances):
        # get_feature_names_out() typically prefixes with the transformer
        # name, e.g. "cat__Crop_Rice" or "num__Area". Strip the prefix,
        # then collapse one-hot columns back to their original feature.
        clean_name = name.split("__")[-1]
        parent_feature = clean_name.split("_")[0] if clean_name.split("_")[0] in fe.CATEGORICAL_FEATURES else clean_name
        grouped[parent_feature] = grouped.get(parent_feature, 0.0) + importance

    result = pd.Series(grouped).sort_values(ascending=False)
    return result


def predict_yield(model, preprocessor, crop, season, state, area, rainfall, fertilizer, pesticide):
    """
    Run one prediction. Kept as a standalone function (not inline in the UI
    code) so it's easy to test independently of Streamlit's UI rendering --
    same separation-of-concerns reasoning used throughout src/.
    """
    input_row = pd.DataFrame([{
        "Crop": crop,
        "Season": season,
        "State": state,
        "Crop_Year": FIXED_CROP_YEAR,
        "Area": area,
        "Annual_Rainfall": rainfall,
        "Fertilizer": fertilizer,
        "Pesticide": pesticide,
    }])[fe.CATEGORICAL_FEATURES + fe.NUMERIC_FEATURES]

    transformed = preprocessor.transform(input_row)
    # random_forest_v2 was trained on log1p(Yield) (Phase 10) -- reverse
    # with expm1() (its exact inverse) to get back real tonnes/hectare.
    prediction_log = model.predict(transformed)[0]
    prediction = np.expm1(prediction_log)
    prediction = max(prediction, 0.0)  # yield cannot physically be negative
    return prediction


# -----------------------------------------------------------------------
# Page setup -- light theme colors via Streamlit's config, kept minimal
# -----------------------------------------------------------------------
st.set_page_config(page_title="Crop Yield Predictor", page_icon="🌾", layout="centered")

# Note: light theme colors (background, text, primary color) are set via
# .streamlit/config.toml, NOT via injected CSS. An earlier version of this
# file tried to override just the background color with ad-hoc CSS, which
# broke readability -- it never set text color, so labels/titles stayed
# white (the dark-theme default) against the new light background, making
# them nearly invisible. Streamlit's theme config is the correct tool for
# this: it consistently sets background, text, AND widget colors together.

st.title("🌾 Crop Yield Predictor")
st.caption("Estimate expected yield (tonnes/hectare) for a given crop, location, and farming inputs.")
st.caption(f"Model: {MODEL_DESCRIPTION}")

model, preprocessor = load_model_and_preprocessor()
crops, seasons, states = load_valid_categories()
full_df = load_full_dataset()
db.init_db()

# Remembers the most recently predicted Crop+State across reruns/tab
# switches, so the Historical Trend tab can default to "the crop/state you
# just predicted" instead of asking the user to re-select it from scratch.
if "last_crop_state" not in st.session_state:
    st.session_state.last_crop_state = None

predict_tab, trend_tab = st.tabs(["🔮 Predict", "📈 Historical Trend"])

# -----------------------------------------------------------------------
# Predict tab -- same 7 inputs as the FastAPI/HTML version, no Crop_Year
# field, plus the result display and model performance expander.
# -----------------------------------------------------------------------
with predict_tab:
    with st.form("predict_form"):
        col1, col2 = st.columns(2)
        with col1:
            crop = st.selectbox("Crop", crops)
            season = st.selectbox("Season", seasons)
            state = st.selectbox("State", states)
        with col2:
            area = st.number_input("Area (hectares)", min_value=0.01, value=5000.0, step=100.0)
            rainfall = st.number_input("Annual Rainfall (mm)", min_value=0.01, value=1100.0, step=10.0)
            fertilizer = st.number_input("Fertilizer Used (kg)", min_value=0.01, value=250000.0, step=1000.0)
            pesticide = st.number_input("Pesticide Used (kg)", min_value=0.01, value=800.0, step=10.0)

        submitted = st.form_submit_button("Predict Yield")

    if submitted:
        try:
            result = predict_yield(model, preprocessor, crop, season, state, area, rainfall, fertilizer, pesticide)
            total_production = result * area  # Improvement #1: tonnes, not just tonnes/hectare

            st.success(f"Predicted Yield for **{crop}** in **{state}** ({season}):")

            pred_col, prod_col = st.columns(2)
            with pred_col:
                st.metric(label="Predicted Yield", value=f"{result:.2f} t/ha")
            with prod_col:
                st.metric(label="Estimated Total Production", value=f"{total_production:,.2f} tonnes")
            st.caption("Total Production = Predicted Yield × Area")

            historical = get_yield_trend(full_df, crop, state)
            if len(historical) >= MIN_YEARS_FOR_RELIABLE_TREND:
                historical_avg = historical.mean()
                pct_diff = ((result - historical_avg) / historical_avg) * 100
                direction = "above" if pct_diff >= 0 else "below"
                st.caption(
                    f"This is **{abs(pct_diff):.1f}% {direction}** the historical average yield "
                    f"for {crop} in {state} ({historical_avg:.2f} t/ha, across {len(historical)} years)."
                )

            st.caption("See the **📈 Historical Trend** tab to view how this crop/state has trended over the years.")

            db.log_prediction(
                crop=crop, season=season, state=state, area=area,
                annual_rainfall=rainfall, fertilizer=fertilizer, pesticide=pesticide,
                predicted_yield=result, predicted_production=total_production,
            )

            # Remembers this prediction's crop/state so the Historical Trend
            # tab can default to it on the next rerun (e.g. when the user
            # clicks over to that tab).
            st.session_state.last_crop_state = (crop, state)

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    # -------------------------------------------------------------------
    # Model performance -- collapsed by default so it doesn't compete with
    # the prediction flow, but available for anyone (interviewer, recruiter,
    # curious user) who wants to see how the model was evaluated.
    # -------------------------------------------------------------------
    with st.expander("📊 Model performance"):
        st.caption(
            "Evaluated on a temporal split: trained on 1997-2015, tested on 2016-2020 "
            "(predicting future years from past ones, not just interpolating). "
            "See notebooks/10_model_improvement.ipynb for the full comparison."
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{MODEL_METRICS['MAE']:.2f}")
        m2.metric("RMSE", f"{MODEL_METRICS['RMSE']:.2f}")
        m3.metric("R²", f"{MODEL_METRICS['R2']:.3f}")
        st.caption(
            "Tuning + log-transforming the target reduced RMSE/R² sensitivity to extreme-yield "
            "crops (Sugarcane, Banana) compared to the untuned baseline, at a real MAE cost -- "
            "MAE rose from 1.46 (baseline) to 1.58, while R² improved from 0.50 to 0.66."
        )

# -----------------------------------------------------------------------
# Historical Trend tab -- shows average Yield per year for a Crop+State
# combination, computed directly from the training dataset (not from
# predictions.db, which only logs what THIS app has predicted -- the
# trend needs real historical outcomes, going back to 1997).
# Defaults to whatever was just predicted in the Predict tab, but lets the
# user pick a different Crop+State to explore independently.
# -----------------------------------------------------------------------
with trend_tab:
    st.caption("Explore how a crop's yield has historically trended over the years in a given state.")

    default_crop, default_state = st.session_state.last_crop_state or (crops[0], states[0])

    tcol1, tcol2 = st.columns(2)
    with tcol1:
        trend_crop = st.selectbox("Crop", crops, index=crops.index(default_crop), key="trend_crop")
    with tcol2:
        trend_state = st.selectbox("State", states, index=states.index(default_state), key="trend_state")

    trend = get_yield_trend(full_df, trend_crop, trend_state)

    if trend.empty:
        st.warning(f"No historical data found for **{trend_crop}** in **{trend_state}**.")
    elif len(trend) < MIN_YEARS_FOR_RELIABLE_TREND:
        st.caption(
            f"⚠️ Limited historical data for **{trend_crop}** in **{trend_state}** "
            f"({len(trend)} year(s) available) -- trend may not be reliable."
        )
        st.line_chart(trend)
    else:
        st.line_chart(trend)
        st.caption(f"Average Yield per year across {len(trend)} years of historical data (1997-2020).")

    best_season = get_best_season(full_df, trend_crop, trend_state)
    if len(best_season) >= 2:
        # Only worth surfacing "best" when there's more than one season to
        # compare -- if a crop/state combo only ever appears in one season,
        # there's nothing to rank against, and "best" would be a meaningless
        # label for the only option available.
        top_season = best_season.index[0]
        top_value = best_season.iloc[0]
        st.caption(
            f"🌱 Historically, **{top_season}** has been the best-performing season for "
            f"{trend_crop} in {trend_state}, averaging {top_value:.2f} t/ha."
        )

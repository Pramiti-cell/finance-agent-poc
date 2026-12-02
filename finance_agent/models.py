"""The three ML models - one per use case. Feature functions are shared by training (step 3) and the agents.

  attrition  (use case 3): XGBoost CLASSIFIER -> P(employee leaves within 12 months | hike %)
  sourcing   (use case 1): XGBoost REGRESSOR  -> delivery quality score (0-100) | outsourcing share
  training   (use case 2): XGBoost REGRESSOR  -> margin uplift over next 4 quarters | training spend, demand
"""
import json
from functools import lru_cache

import pandas as pd
import xgboost as xgb

from finance_agent.config import MODEL_DIR, ROLE_FAMILIES, SKILL_AREAS


def _one_hot(series, values, prefix):
    return pd.DataFrame({f"{prefix}_{v.split()[0].replace('/', '').replace('&', '')}": (series == v).astype(int).to_numpy()
                         for v in values}, index=series.index)


# ------------------------------------------------------------------ use case 3: attrition
ATTRITION_NUMERIC = ["band", "compa_ratio", "performance_rating", "tenure_years", "months_since_promotion",
                     "market_movement_pct", "last_hike_pct"]


def featurize_attrition(df):
    X = df[ATTRITION_NUMERIC].copy()
    X["pay_gap_vs_market"] = df["market_movement_pct"] - df["last_hike_pct"]
    return pd.concat([X, _one_hot(df["role_family"], ROLE_FAMILIES, "fam")], axis=1)


# ------------------------------------------------------------------ use case 1: sourcing quality
def featurize_sourcing(df):
    X = pd.DataFrame({"outsource_share": df["outsource_share"],
                      "abs_change_in_share_pp": df["change_in_share_pp"].abs()}, index=df.index)
    return pd.concat([X, _one_hot(df["role_family"], ROLE_FAMILIES, "fam")], axis=1)


# ------------------------------------------------------------------ use case 2: training return
def featurize_training(df):
    X = df[["spend_lakhs", "demand_growth_pct"]].copy()
    return pd.concat([X, _one_hot(df["skill_area"], SKILL_AREAS, "skill")], axis=1)


SPECS = {   # name -> (featurizer, model class, monotone directions for named features)
    "attrition": (featurize_attrition, xgb.XGBClassifier, {"last_hike_pct": -1, "pay_gap_vs_market": 1}),
    "sourcing": (featurize_sourcing, xgb.XGBRegressor, {"outsource_share": -1, "abs_change_in_share_pp": -1}),
    "training": (featurize_training, xgb.XGBRegressor, {"spend_lakhs": 1, "demand_growth_pct": 1}),
}


@lru_cache(maxsize=None)
def load(name):
    featurizer, cls, _ = SPECS[name]
    model = cls()
    model.load_model(MODEL_DIR / f"{name}_xgb.json")
    cols = json.loads((MODEL_DIR / f"{name}_features.json").read_text())
    return model, cols, featurizer


def predict(name, df):
    model, cols, featurizer = load(name)
    X = featurizer(df)[cols]
    return model.predict_proba(X)[:, 1] if name == "attrition" else model.predict(X)

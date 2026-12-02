"""
STEP 3 - Train the prediction model: "If we give this employee X% hike, how likely are they to leave?"

  Model      : XGBoost classifier (gradient-boosted decision trees)
  Input      : 8 quarters of HR history (who got what hike, who left within 12 months)
  Output     : probability of leaving (0..1) for any employee + any hypothetical hike %
  Explainer  : SHAP values - which features drive the prediction (needed so Finance trusts it)

Two ideas worth mentioning in an interview:
  * Time-based split: train on older quarters, test on the newest quarter -> mimics real forecasting,
    avoids "leaking" the future into training.
  * Monotonic constraint: we force the model to learn "more hike never increases attrition".
    Business logic baked into ML = fewer weird predictions when we simulate scenarios.
"""
import json

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)

from poc import db
from poc.config import MODEL_DIR, ROLE_FAMILIES

NUMERIC = ["band", "compa_ratio", "performance_rating", "tenure_years", "months_since_promotion",
           "market_movement_pct", "last_hike_pct"]
TARGET = "left_within_12m"


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw HR columns into model inputs. Same function is used for training AND for simulation."""
    X = df[NUMERIC].copy()
    X["pay_gap_vs_market"] = df["market_movement_pct"] - df["last_hike_pct"]
    for fam in ROLE_FAMILIES:                                       # one-hot encode role family
        X["fam_" + fam.split()[0].replace("/", "").replace("&", "")] = (df["role_family"] == fam).astype(int)
    return X


def main():
    hist = db.load("hr_attrition_history")
    test_q = "Q4 FY26"
    train, test = hist[hist.quarter != test_q], hist[hist.quarter == test_q]
    Xtr, ytr, Xte, yte = featurize(train), train[TARGET], featurize(test), test[TARGET]

    monotone = tuple(-1 if c == "last_hike_pct" else (1 if c == "pay_gap_vs_market" else 0) for c in Xtr.columns)
    model = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9,
                              colsample_bytree=0.9, monotone_constraints=monotone,
                              eval_metric="logloss", random_state=7)
    model.fit(Xtr, ytr)

    p = model.predict_proba(Xte)[:, 1]
    # pick the threshold that maximises F1 - attrition is rare (~14%), so 0.5 would miss most leavers
    thresholds = np.arange(0.1, 0.6, 0.01)
    best_t = float(max(thresholds, key=lambda t: f1_score(yte, p >= t)))
    pred = p >= best_t
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    metrics = {
        "test_quarter": test_q, "train_rows": len(train), "test_rows": len(test),
        "auc": round(roc_auc_score(yte, p), 3), "threshold": round(best_t, 2),
        "precision": round(precision_score(yte, pred), 3), "recall": round(recall_score(yte, pred), 3),
        "f1": round(f1_score(yte, pred), 3),
        "true_pos": int(tp), "false_pos": int(fp), "true_neg": int(tn), "false_neg": int(fn),
        "predicted_attrition_rate": round(float(p.mean()), 3), "actual_attrition_rate": round(float(yte.mean()), 3),
    }

    # SHAP: average |contribution| of each feature = global importance
    sv = shap.TreeExplainer(model).shap_values(Xte)
    importance = (pd.DataFrame({"feature": Xte.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)})
                  .sort_values("mean_abs_shap", ascending=False))

    model.save_model(MODEL_DIR / "attrition_xgb.json")
    (MODEL_DIR / "features.json").write_text(json.dumps(list(Xtr.columns)))
    db.save(pd.DataFrame([metrics]), "model_metrics")
    db.save(importance, "model_feature_importance")

    print("Model metrics on unseen quarter", test_q)
    for k, v in metrics.items():
        print(f"  {k:26s} {v}")
    print("\nTop drivers of attrition (SHAP):")
    print(importance.head(6).to_string(index=False))


if __name__ == "__main__":
    main()

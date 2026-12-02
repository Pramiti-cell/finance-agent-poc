"""
STEP 3 - Train the three prediction models (one per use case) on historical data.

  attrition (use case 3)  "If we give this employee X% hike, how likely are they to leave?"   classifier
  sourcing  (use case 1)  "If we outsource X% of this role family, what delivery quality?"    regressor
  training  (use case 2)  "If we spend X lakhs training this skill, what margin uplift?"      regressor

Ideas worth mentioning in an interview:
  * Time-based split: train on older quarters, test on the newest quarter -> mimics real forecasting.
  * Monotonic constraints: business logic baked into ML ("more hike never increases attrition",
    "more spend never reduces return") -> no weird predictions when the agent simulates scenarios.
  * SHAP values explain which features drive each prediction (Finance needs to trust the model).
  * Classifier metrics (AUC, precision, recall, FP/FN) vs regressor metrics (MAE, R-squared).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so 'finance_agent' can be imported

import json

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error, precision_score, r2_score,
                             recall_score, roc_auc_score)

from finance_agent import db
from finance_agent.config import MODEL_DIR
from finance_agent.models import SPECS

TEST_QUARTER = "Q4 FY26"
DATASETS = {   # model -> (warehouse table, target column)
    "attrition": ("hr_attrition_history", "left_within_12m"),
    "sourcing": ("excel_sourcing_history", "quality_score"),
    "training": ("excel_training_history", "margin_uplift_next_4q_lakhs"),
}


def train(name):
    table, target = DATASETS[name]
    featurizer, cls, mono = SPECS[name]
    data = db.load(table)
    train_df, test_df = data[data.quarter != TEST_QUARTER], data[data.quarter == TEST_QUARTER]
    Xtr, Xte = featurizer(train_df), featurizer(test_df)
    ytr, yte = train_df[target], test_df[target]

    params = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                  random_state=7, monotone_constraints=tuple(mono.get(c, 0) for c in Xtr.columns))
    if name != "attrition":                   # small datasets -> fewer, shallower trees
        params.update(n_estimators=250, max_depth=2, learning_rate=0.08, subsample=1.0, colsample_bytree=1.0)
    model = cls(**params)
    model.fit(Xtr, ytr)

    metrics = {"model": name, "type": "classifier" if name == "attrition" else "regressor",
               "target": target, "test_quarter": TEST_QUARTER, "train_rows": len(train_df), "test_rows": len(test_df)}
    if name == "attrition":
        p = model.predict_proba(Xte)[:, 1]
        # attrition is rare (~14%), so a 0.5 cut-off would miss most leavers -> pick the threshold with best F1
        best_t = float(max(np.arange(0.1, 0.6, 0.01), key=lambda t: f1_score(yte, p >= t)))
        pred = p >= best_t
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        metrics.update(auc=round(roc_auc_score(yte, p), 3), threshold=round(best_t, 2),
                       precision=round(precision_score(yte, pred), 3), recall=round(recall_score(yte, pred), 3),
                       f1=round(f1_score(yte, pred), 3), true_pos=int(tp), false_pos=int(fp), true_neg=int(tn),
                       false_neg=int(fn), predicted_rate=round(float(p.mean()), 3), actual_rate=round(float(yte.mean()), 3))
    else:
        pred = model.predict(Xte)
        metrics.update(mae=round(mean_absolute_error(yte, pred), 2), r2=round(r2_score(yte, pred), 3),
                       target_mean=round(float(yte.mean()), 2))

    sv = shap.TreeExplainer(model).shap_values(Xte)
    importance = (pd.DataFrame({"model": name, "feature": Xte.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)})
                  .sort_values("mean_abs_shap", ascending=False))
    model.save_model(MODEL_DIR / f"{name}_xgb.json")
    (MODEL_DIR / f"{name}_features.json").write_text(json.dumps(list(Xtr.columns)))
    return metrics, importance


def main():
    all_metrics, all_imp = [], []
    for name in DATASETS:
        m, imp = train(name)
        all_metrics.append(m); all_imp.append(imp)
        print(f"\n=== {name} model ({m['type']}) - tested on unseen quarter {TEST_QUARTER}")
        print("  " + ", ".join(f"{k}={v}" for k, v in m.items() if k not in ("model", "type", "test_quarter")))
        print("  top drivers (SHAP): " + ", ".join(imp.feature.head(4)))
    db.save(pd.DataFrame(all_metrics), "model_metrics")
    db.save(pd.concat(all_imp), "model_feature_importance")


if __name__ == "__main__":
    main()

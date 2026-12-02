"""What-if engine: uses the trained XGBoost model to price every hike option for every role family.

For each role family and each hike option (0%, 0.5% ... 15%):
    hike cost       = sum(salary x hike%)
    attrition cost  = sum(P(leave) x salary) x replacement_cost_factor x backfill_rate
    total cost      = hike cost + attrition cost          <- we want the hike % that minimises this
Monte Carlo (500 random "futures") turns the probabilities into a P10-P90 range, i.e. a confidence band.
"""
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from poc.config import HIKE_OPTIONS, MODEL_DIR
from step3_train_model import featurize

N_SIMULATIONS = 500


def load_model():
    model = xgb.XGBClassifier()
    model.load_model(MODEL_DIR / "attrition_xgb.json")
    return model, json.loads((MODEL_DIR / "features.json").read_text())


def simulate(workforce: pd.DataFrame, params: dict, hike_options=HIKE_OPTIONS, seed=0):
    model, cols = load_model()
    rng = np.random.default_rng(seed)
    rows = []
    for fam, emp in workforce.groupby("role_family"):
        emp = emp.copy()
        emp["market_movement_pct"] = params["market_movement_pct"][fam]     # value the agent extracted
        salary = emp["annual_salary_lakhs"].to_numpy()
        leaver_cost = salary * params["replacement_cost_factor"] * params["backfill_rate"][fam]
        for h in hike_options:
            emp["last_hike_pct"] = h
            p = model.predict_proba(featurize(emp)[cols])[:, 1]
            draws = rng.random((N_SIMULATIONS, len(p))) < p                  # who leaves, in each future
            sim_attr_cost = draws @ leaver_cost
            hike_cost = float(salary.sum() * h / 100)
            rows.append({
                "role_family": fam, "hike_pct": h, "headcount": len(emp),
                "hike_cost_lakhs": hike_cost,
                "expected_leavers": float(p.sum()), "predicted_attrition_rate": float(p.mean()),
                "attrition_cost_lakhs": float(p @ leaver_cost),
                "total_cost_lakhs": hike_cost + float(p @ leaver_cost),
                "total_cost_p10": hike_cost + float(np.percentile(sim_attr_cost, 10)),
                "total_cost_p90": hike_cost + float(np.percentile(sim_attr_cost, 90)),
            })
    return pd.DataFrame(rows)


def optimise(scen: pd.DataFrame, min_hike: float, max_hike: float, budget: float):
    """Pick one hike % per family that minimises total cost, inside policy limits and the budget.

    If the cheapest-overall choice busts the budget, we add a growing 'penalty' (lam) on every rupee of
    hike spend until the plan fits. That is a Lagrangian relaxation - fancy name, simple idea.
    """
    allowed = scen[(scen.hike_pct >= min_hike) & (scen.hike_pct <= max_hike)]
    for lam in np.arange(0, 5.01, 0.02):
        score = allowed.total_cost_lakhs + lam * allowed.hike_cost_lakhs
        pick = allowed.loc[score.groupby(allowed.role_family).idxmin()]
        if pick.hike_cost_lakhs.sum() <= budget:
            return pick.reset_index(drop=True), float(lam)
    pick = allowed[allowed.hike_pct == min_hike]                           # fallback: floor everywhere
    return pick.reset_index(drop=True), None
